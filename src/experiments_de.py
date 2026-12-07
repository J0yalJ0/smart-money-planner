"""Experiments D, E and E2 (run after src/train_moneydata.py).

  D.  average of the A ensemble (synthetic-trained TF-IDF + BiLSTM, results_synthetic/)
      and the B ensemble (MoneyData-trained, <out>/models/) class probabilities
  E.  all-MiniLM-L6-v2 sentence embeddings of the cleaned lines + logistic
      regression trained on MoneyData train; C tuned on MoneyData validation
  E2. as E, trained on MoneyData train + Surge AI US (so scored on MoneyData
      test and Ryan Ward AU only)

Adds D, E, E2 to <out>/metrics.json and writes <out>/summary_macro_f1.csv
(A, B, D, E, E2 on every test set). Seed 42; macro F1 over the categories
present in each test set's true labels.

    python src/experiments_de.py [--out results/moneydata_experiments]
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "backend"))

from config import CATEGORIES, SEED  # noqa: E402
from numpy_bilstm import NumpyBiLSTM  # noqa: E402
from train_moneydata import OLD, score, test_sets  # noqa: E402

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
C_GRID = [0.01, 0.1, 1, 10, 100, 1000]


def ensemble(models_dir):
    base = joblib.load(models_dir / "baseline.joblib")
    nn = NumpyBiLSTM(models_dir / "bilstm_attention.npz")
    return lambda x: (base.predict_proba(x) + np.stack([nn.predict(t)[0] for t in x])) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/moneydata_experiments")
    out = ROOT / ap.parse_args().out
    metrics = json.loads((out / "metrics.json").read_text())

    lines = pd.read_csv(out / "splits.csv", keep_default_na=False)
    part = {s: lines[lines.split == s] for s in ("train", "val", "test")}
    evals = {"moneydata_test": (part["test"].text.tolist(), part["test"].label.tolist())}
    evals.update(test_sets())

    def run(prob_fn, keys):
        res = {}
        for k in keys:
            x, y = evals[k]
            res[k] = score(y, [CATEGORIES[i] for i in prob_fn(x).argmax(1)])
        return res

    # --- D: average of the two ensembles
    a, b = ensemble(OLD / "models"), ensemble(out / "models")
    metrics["D_ensemble_A_plus_B"] = {
        "Ensemble A + B": {"how": "mean of A ensemble and B ensemble class probabilities",
                           **run(lambda x: (a(x) + b(x)) / 2, evals)}}

    # --- E / E2: sentence embeddings + logistic regression
    import torch
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(SEED)
    enc = SentenceTransformer(ENCODER, device="cpu")
    cache = {}

    def emb(x):
        todo = [t for t in dict.fromkeys(x) if t not in cache]
        if todo:
            for t, v in zip(todo, enc.encode(todo, batch_size=64, normalize_embeddings=True)):
                cache[t] = v
        return np.stack([cache[t] for t in x])

    xval, yval = part["val"].text.tolist(), part["val"].label.tolist()

    def fit(x, y):
        """Logistic regression, C chosen by macro F1 on MoneyData validation."""
        tried = {}
        for c in C_GRID:
            m = LogisticRegression(C=c, max_iter=5000, random_state=SEED)
            m.fit(emb(x), [CATEGORIES.index(t) for t in y])
            pred = [CATEGORIES[i] for i in m.predict(emb(xval))]
            tried[c] = (score(yval, pred)["macro_f1"], m)
        best = max(C_GRID, key=lambda c: (tried[c][0], -c))   # ties: smaller C
        model = tried[best][1]
        assert list(model.classes_) == list(range(len(CATEGORIES)))
        info = {"C": best, "val_macro_f1_by_C": {str(c): tried[c][0] for c in C_GRID},
                "train_lines": len(x)}
        return (lambda z: model.predict_proba(emb(z))), info

    xtr, ytr = part["train"].text.tolist(), part["train"].label.tolist()
    e_prob, e_info = fit(xtr, ytr)
    xus, yus = evals["surge_ai_us"]
    e2_prob, e2_info = fit(xtr + xus, ytr + yus)

    desc = f"{ENCODER} (normalised, cleaned lines) + LogisticRegression, C tuned on MoneyData val"
    metrics["E_sentence_embeddings"] = {
        "MiniLM + LogReg": {"how": desc, **e_info, **run(e_prob, evals)}}
    metrics["E2_sentence_embeddings_plus_us"] = {
        "MiniLM + LogReg (MoneyData + Surge US)": {
            "how": desc + "; trained on MoneyData train + Surge AI US (all 353 mapped rows), "
                          "so Surge AI US is not a test set here",
            **e2_info, **run(e2_prob, ["moneydata_test", "ryanward_au"])}}

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # --- one table: every model on every test set
    rows = []
    for exp in ("A_synthetic_models", "B_moneydata_only", "D_ensemble_A_plus_B",
                "E_sentence_embeddings", "E2_sentence_embeddings_plus_us"):
        for model, r in metrics[exp].items():
            rows.append({"experiment": exp.split("_")[0], "model": model,
                         **{k: r[k]["macro_f1"] if k in r else None for k in evals}})
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary_macro_f1.csv", index=False)
    print(table.to_string(index=False))
    print("E:", e_info, "\nE2:", e2_info)

    best = table.loc[table.moneydata_test.idxmax()]
    exp = next(k for k in metrics if k.startswith(best.experiment + "_"))
    r = metrics[exp][best.model]["moneydata_test"]
    print(f"\nBest on MoneyData test: {best.experiment} {best.model} "
          f"(macro F1 {r['macro_f1']}, accuracy {r['accuracy']})")
    for c, v in r["per_category"].items():
        print(f"  {c:14s} F1 {v['f1']:.3f}  support {v['support']}")


if __name__ == "__main__":
    main()
