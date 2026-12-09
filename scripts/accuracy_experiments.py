"""Improve the UNSEEN-MERCHANT results with validation-only choices.

Split: src/moneydata.py split_by_merchant (unchanged, seed 42), so the results
stay comparable with experiments A-E. Two phases, run in this order:

  python scripts/accuracy_experiments.py --phase select
      Never loads a test set (the MoneyData test lines are dropped before
      anything else; Surge AI US and Ryan Ward AU are not read).
      Fits every candidate on MoneyData TRAIN (+ the synthetic training set for
      the "combined" candidates), scores it on MoneyData VALIDATION, picks the
      best by validation macro F1 (ties: accuracy, then fewer parts), saves the
      chosen models and freezes the choice in
      results/accuracy_experiments/selection.json.

  python scripts/accuracy_experiments.py --phase test
      Loads the frozen choice and scores the finalists ONCE on MoneyData test,
      Surge AI US and Ryan Ward AU. Changes nothing that was selected.

Candidates (all recorded in results/accuracy_experiments.json, worse ones too):
  T1  TF-IDF + LogReg on MoneyData train: n-gram ranges, C, class_weight,
      cleaning v1 / v2 (src/text.py clean_v2)
  T2  TF-IDF + LogReg on synthetic train + MoneyData train (experiment C, which
      was skipped before because the synthetic data was not in this repo),
      MoneyData lines weighted w
  N2  BiLSTM + attention (settings of src/train_moneydata.py) on synthetic train
      + MoneyData train, MoneyData lines repeated r times
  W   weighted ensembles of A (synthetic ensemble), B TF-IDF, B BiLSTM, best T1,
      best T2, best N2; weights on a 0.25 grid, chosen on validation
  L   W + a keyword lexicon built only from training lines, blend weight chosen
      on validation
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import CATEGORIES, MODELS_DIR, SEED  # noqa: E402
from exp_common import ROOT, TFIDF_DEFAULT, Lexicon, fit_bilstm, fit_tfidf, record  # noqa: E402
from moneydata import distinct_lines, load_raw, merchant_key, split_by_merchant  # noqa: E402
from numpy_bilstm import NumpyBiLSTM  # noqa: E402
from text import clean, clean_v2  # noqa: E402
from train_moneydata import score, test_sets  # noqa: E402

OUT = ROOT / "results" / "accuracy_experiments"
SELECTION = OUT / "selection.json"
SYNTHETIC = ROOT / "data" / "synthetic_train.csv"
SAVED_SPLITS = ROOT / "results" / "moneydata_experiments" / "splits.csv"
COMPONENTS = ["A", "B_tfidf", "B_bilstm", "T1", "T2", "N2"]


# ------------------------------------------------------------------ data
def moneydata_lines():
    lines = distinct_lines(load_raw())
    lines["split"] = split_by_merchant(lines, seed=SEED)
    saved = pd.read_csv(SAVED_SPLITS, keep_default_na=False)
    assert (lines[["text", "label", "split"]].values == saved[["text", "label", "split"]].values).all(), \
        "split differs from results/moneydata_experiments/splits.csv"
    return lines


def synthetic():
    s = pd.read_csv(SYNTHETIC)
    return s.description.map(clean).tolist(), s.category.tolist()


# ------------------------------------------------------------------ components
def load_component(name, models):
    """Probability function of one saved component."""
    if name == "A":
        base = joblib.load(MODELS_DIR / "baseline.joblib")
        nn = NumpyBiLSTM(MODELS_DIR / "bilstm_attention.npz")
        return lambda x: (base.predict_proba(x) + np.stack([nn.predict(t)[0] for t in x])) / 2
    if name == "B_tfidf":
        return joblib.load(MODELS_DIR / "moneydata" / "baseline.joblib").predict_proba
    if name == "B_bilstm":
        nn = NumpyBiLSTM(MODELS_DIR / "moneydata" / "bilstm_attention.npz")
        return lambda x: np.stack([nn.predict(t)[0] for t in x])
    if name in ("T1", "T2"):
        return joblib.load(models / f"{name}.joblib").predict_proba
    if name == "N2":
        nn = NumpyBiLSTM(models / "N2.npz")
        return lambda x: np.stack([nn.predict(t)[0] for t in x])
    if name == "LEX":
        return joblib.load(models / "lexicon.joblib").predict_proba
    raise KeyError(name)


def combine(probs, weights, lex=None, lam=0.0):
    p = sum(w * probs[c] for c, w in weights.items() if w)
    return (1 - lam) * p + lam * lex if lam else p


def val_score(yval, p):
    s = score(yval, [CATEGORIES[i] for i in p.argmax(1)])
    return {"val_macro_f1": s["macro_f1"], "val_accuracy": s["accuracy"]}


def rank(r):
    return (r["val_macro_f1"], r["val_accuracy"])


# ------------------------------------------------------------------ select
def select():
    OUT.mkdir(parents=True, exist_ok=True)
    models = OUT / "models"
    models.mkdir(exist_ok=True)
    lines = moneydata_lines()
    lines = lines[lines.split.isin(["train", "val"])]      # TEST LINES DROPPED HERE
    tr, va = lines[lines.split == "train"], lines[lines.split == "val"]
    xtr, ytr, xval, yval = tr.text.tolist(), tr.label.tolist(), va.text.tolist(), va.label.tolist()
    xs, ys = synthetic()
    log = {"protocol": "fit on MoneyData train (+ synthetic train for T2/N2); every choice "
                       "by macro F1 on MoneyData validation (73 lines); no test set loaded",
           "val_lines": len(xval), "train_lines": len(xtr), "synthetic_train_lines": len(xs)}

    probs = {}
    for c in ("A", "B_tfidf", "B_bilstm"):
        probs[c] = load_component(c, models)(xval)
    d_val = val_score(yval, combine(probs, {"A": 0.5, "B_tfidf": 0.25, "B_bilstm": 0.25}))
    log["reference_D"] = {"weights": "A 0.5, B_tfidf 0.25, B_bilstm 0.25 (= mean of A and B "
                                     "ensembles)", **d_val}
    log["reference_parts"] = {c: val_score(yval, probs[c]) for c in ("A", "B_tfidf", "B_bilstm")}
    print("D on validation:", d_val)

    # --- T1: TF-IDF on MoneyData train
    grid1 = []
    for clean_name, wng, (an, cng), C, cw in itertools.product(
            ("v1", "v2"), ([1, 1], [1, 2]),
            (("char_wb", [2, 5]), ("char_wb", [1, 4]), ("char_wb", [3, 6]), ("char", [2, 5])),
            (0.5, 1, 2, 5, 10, 20, 50), (None, "balanced")):
        cfg = {"word_ngrams": wng, "char_ngrams": cng, "char_analyzer": an, "char_min_df": 2,
               "C": C, "class_weight": cw}
        m = fit_tfidf(xtr, ytr, preprocessor=clean_v2 if clean_name == "v2" else None, **cfg)
        grid1.append({"cleaning": clean_name, **cfg, **val_score(yval, m.predict_proba(xval))})
    best1 = max(grid1, key=rank)    # first maximum wins (grid order: v1, defaults first)
    print("T1 best:", best1)
    t1 = fit_tfidf(xtr, ytr, preprocessor=clean_v2 if best1["cleaning"] == "v2" else None,
                   **{k: best1[k] for k in TFIDF_DEFAULT})
    joblib.dump(t1, models / "T1.joblib")
    probs["T1"] = t1.predict_proba(xval)
    log["T1_tfidf_moneydata"] = {"tried": grid1, "chosen": best1,
                                 "default_settings_v1": next(
                                     g for g in grid1 if g["cleaning"] == "v1" and all(
                                         g[k] == v for k, v in TFIDF_DEFAULT.items()))}

    # --- T2: TF-IDF on synthetic + MoneyData train, MoneyData weighted w
    grid2 = []
    for clean_name, (an, cng), C, cw, w in itertools.product(
            ("v1", "v2"), (("char_wb", [2, 5]), ("char_wb", [3, 6])),
            (1, 5, 20), (None, "balanced"), (1, 5, 20)):
        cfg = {"word_ngrams": [1, 2], "char_ngrams": cng, "char_analyzer": an,
               "char_min_df": 2, "C": C, "class_weight": cw}
        sw = np.r_[np.ones(len(xs)), np.full(len(xtr), float(w))]
        m = fit_tfidf(xs + xtr, ys + ytr, sample_weight=sw,
                      preprocessor=clean_v2 if clean_name == "v2" else None, **cfg)
        grid2.append({"cleaning": clean_name, "moneydata_weight": w, **cfg,
                      **val_score(yval, m.predict_proba(xval))})
        print("T2", grid2[-1])
    best2 = max(grid2, key=rank)
    print("T2 best:", best2)
    t2 = fit_tfidf(xs + xtr, ys + ytr,
                   sample_weight=np.r_[np.ones(len(xs)), np.full(len(xtr), float(best2["moneydata_weight"]))],
                   preprocessor=clean_v2 if best2["cleaning"] == "v2" else None,
                   **{k: best2[k] for k in TFIDF_DEFAULT})
    joblib.dump(t2, models / "T2.joblib")
    probs["T2"] = t2.predict_proba(xval)
    log["T2_tfidf_synthetic_plus_moneydata"] = {"tried": grid2, "chosen": best2}

    # --- N2: BiLSTM on synthetic + MoneyData train (MoneyData repeated r times)
    runs = []
    for r in (1, 10):
        path = models / f"N2_r{r}.npz"
        p, info = fit_bilstm(xs + xtr * r, ys + ytr * r, xval, yval, export_path=path)
        runs.append({"moneydata_repeats": r, **info, **val_score(yval, p(xval)), "_p": p(xval),
                     "_path": path})
        print("N2", {k: v for k, v in runs[-1].items() if not k.startswith("_")})
    bestn = max(runs, key=rank)
    (models / "N2.npz").write_bytes(bestn["_path"].read_bytes())
    probs["N2"] = bestn["_p"]
    log["N2_bilstm_synthetic_plus_moneydata"] = {
        "tried": [{k: v for k, v in r.items() if not k.startswith("_")} for r in runs],
        "chosen_repeats": bestn["moneydata_repeats"]}

    # --- W: weighted ensembles (0.25 grid over the six components)
    steps = [0, 0.25, 0.5, 0.75, 1.0]
    grid_w = []
    for ws in itertools.product(steps, repeat=len(COMPONENTS)):
        if abs(sum(ws) - 1) > 1e-9:
            continue
        weights = dict(zip(COMPONENTS, ws))
        grid_w.append({"weights": weights, "parts": sum(1 for w in ws if w),
                       **val_score(yval, combine(probs, weights))})
    best_w = max(grid_w, key=lambda r: (*rank(r), -r["parts"]))
    print("W best:", best_w)
    log["W_weighted_ensembles"] = {"grid": "weights in {0,0.25,0.5,0.75,1} summing to 1",
                                   "tried": grid_w, "chosen": best_w}

    # --- L: lexicon from training lines (synthetic + MoneyData train)
    lex = Lexicon(xs + xtr, ys + ytr)
    joblib.dump(lex, models / "lexicon.joblib")
    p_lex = lex.predict_proba(xval)
    grid_l = [{"lambda": lam, **val_score(yval, combine(probs, best_w["weights"], p_lex, lam))}
              for lam in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)]
    best_l = max(grid_l, key=lambda r: (*rank(r), -r["lambda"]))
    log["L_lexicon_blend"] = {"lexicon": f"words in >= {lex.min_count} training lines "
                                         f"(synthetic + MoneyData train), {len(lex.p)} words",
                              "on_top_of": best_w["weights"], "tried": grid_l, "chosen": best_l}
    print("L best:", best_l)

    final = {"weights": best_w["weights"], "lexicon_lambda": best_l["lambda"],
             "val_macro_f1": best_l["val_macro_f1"], "val_accuracy": best_l["val_accuracy"]}
    switch = rank(final) > rank(d_val)
    log["final"] = {**final, "beats_D_on_validation": bool(switch),
                    "rule": "switch the live model only if validation macro F1 (then "
                            "accuracy) beats D's"}
    log["caveat"] = (f"{len(grid1) + len(grid2) + len(runs) + len(grid_w) + len(grid_l)} "
                     "configurations were compared on the same 73 validation lines, so the "
                     "best validation scores are optimistic; the test scores are the honest "
                     "estimate")
    print("FINAL:", log["final"])

    frozen = {"final": final, "beats_D_on_validation": bool(switch),
              "finalists": {
                  "D (reference)": {"weights": {"A": 0.5, "B_tfidf": 0.25, "B_bilstm": 0.25},
                                    "lexicon_lambda": 0.0},
                  "T1 best TF-IDF (MoneyData)": {"weights": {"T1": 1.0}, "lexicon_lambda": 0.0},
                  "T2 best TF-IDF (synthetic + MoneyData)": {"weights": {"T2": 1.0},
                                                             "lexicon_lambda": 0.0},
                  "N2 BiLSTM (synthetic + MoneyData)": {"weights": {"N2": 1.0},
                                                       "lexicon_lambda": 0.0},
                  "W best weighted ensemble": {"weights": best_w["weights"],
                                               "lexicon_lambda": 0.0},
                  "Selected (W + lexicon)": {"weights": best_w["weights"],
                                             "lexicon_lambda": best_l["lambda"]}}}
    SELECTION.write_text(json.dumps(frozen, indent=2))
    record("unseen_merchants_selection", log)


# ------------------------------------------------------------------ test
def test():
    frozen = json.loads(SELECTION.read_text())
    models = OUT / "models"
    lines = moneydata_lines()
    te = lines[lines.split == "test"]
    evals = {"moneydata_test": (te.text.tolist(), te.label.tolist())}
    evals.update(test_sets())
    needed = {c for f in frozen["finalists"].values() for c, w in f["weights"].items() if w}
    fns = {c: load_component(c, models) for c in needed | {"LEX"}}
    results = {}
    for name, f in frozen["finalists"].items():
        results[name] = {"weights": f["weights"], "lexicon_lambda": f["lexicon_lambda"]}
        for k, (x, y) in evals.items():
            probs = {c: fns[c](x) for c, w in f["weights"].items() if w}
            lex = fns["LEX"](x) if f["lexicon_lambda"] else None
            p = combine(probs, f["weights"], lex, f["lexicon_lambda"])
            results[name][k] = score(y, [CATEGORIES[i] for i in p.argmax(1)])
        print(f"{name:42s} " + "  ".join(
            f"{k}: acc {results[name][k]['accuracy']:.4f} F1 {results[name][k]['macro_f1']:.4f}"
            for k in evals))
    syn_merchants = {merchant_key(clean(t)) for t in pd.read_csv(SYNTHETIC).description}
    te_m = sorted(set(te.merchant))
    record("unseen_merchants_test", {
        "protocol": "finalists frozen in results/accuracy_experiments/selection.json "
                    "before this run; each scored once",
        "split": "src/moneydata.py split_by_merchant, seed 42 (unchanged); MoneyData test = "
                 f"{len(te)} distinct lines from {len(te_m)} merchants never in MoneyData train",
        "note_synthetic_overlap": f"{sum(m in syn_merchants for m in te_m)} of {len(te_m)} "
                                  "MoneyData test merchants also appear (by merchant key) in the "
                                  "synthetic training set used by A, D, T2 and N2",
        "beats_D_on_validation": frozen["beats_D_on_validation"],
        "results": results})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["select", "test"], required=True)
    {"select": select, "test": test}[ap.parse_args().phase]()
