"""Time-based evaluation: the "same user over time" setting.

Train on the MoneyData account's transactions dated before 2022-01-01, test on
EVERY labelled 2022 transaction of the same account. This is a different
question from the merchant-grouped split in src/moneydata.py ("shops never
seen in training"): here most 2022 payments go to shops the user already paid
before, as in real use of a budgeting app.

- Labels: src/moneydata.py map_rows (unchanged).
- Training period (before 2022): sorted by date; the last 15% of its labelled
  rows (cut on a date boundary) is validation, the rest is training. Both are
  deduplicated to distinct cleaned lines with the majority label
  (src/moneydata.py distinct_lines). Models are fitted on the training part
  only; validation is used for BiLSTM early stopping only.
- Test: every labelled 2022 row (not deduplicated), scored once.
- Models: TF-IDF + LogReg and BiLSTM + attention with the same settings as
  src/train_moneydata.py, their ensemble (the recipe of ensemble D's MoneyData
  half, retrained on the time split), and D-style (mean of that ensemble and
  the synthetic-trained A ensemble, which never saw MoneyData).
- The SAVED MoneyData models (models/moneydata/) are NOT scored here: they were
  trained on merchant-split lines from every year, including 2022.

Run from the repo root:  python scripts/time_split_eval.py
Writes the "time_split" section of results/accuracy_experiments.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import CATEGORIES, MODELS_DIR, SEED  # noqa: E402
from exp_common import TFIDF_DEFAULT, fit_bilstm, fit_tfidf, record  # noqa: E402
from experiments_de import ensemble  # noqa: E402
from moneydata import distinct_lines, load_raw, map_rows, merchant_key  # noqa: E402
from train_moneydata import score  # noqa: E402

TEST_FROM = pd.Timestamp("2022-01-01")
VAL_SHARE = 0.15


def main():
    d = load_raw()
    d["date"] = pd.to_datetime(d["Transaction Date"], format="%d/%m/%Y")
    assert d["date"].notna().all()
    d["label"] = map_rows(d)
    lab = d.dropna(subset=["label"]).sort_values(["date", "Transaction Number"])

    pre, test = lab[lab.date < TEST_FROM], lab[lab.date >= TEST_FROM]
    cut = pre.date.iloc[int(round(len(pre) * (1 - VAL_SHARE)))]   # first val date
    tr_rows, val_rows = pre[pre.date < cut], pre[pre.date >= cut]
    train, val = distinct_lines(tr_rows), distinct_lines(val_rows)
    xtr, ytr = train.text.tolist(), train.label.tolist()
    xval, yval = val.text.tolist(), val.label.tolist()
    xte, yte = test.text.tolist(), test.label.tolist()

    train_merchants, train_lines = set(train.merchant), set(train.text)
    seen_m = np.array([merchant_key(t) in train_merchants for t in xte])
    seen_l = np.array([t in train_lines for t in xte])
    split_info = {
        "train": f"labelled rows dated {tr_rows.date.min().date()} to {tr_rows.date.max().date()}"
                 f" ({len(tr_rows)} rows -> {len(train)} distinct lines)",
        "val": f"last {int(VAL_SHARE * 100)}% of the pre-2022 rows, dated {cut.date()} to "
               f"{val_rows.date.max().date()} ({len(val_rows)} rows -> {len(val)} distinct lines)",
        "test": f"every labelled 2022 row, {test.date.min().date()} to {test.date.max().date()}"
                f" ({len(test)} rows, not deduplicated)",
        "test_rows_repeat_merchant": int(seen_m.sum()),
        "test_rows_new_merchant": int((~seen_m).sum()),
        "test_rows_exact_line_seen_in_training": int(seen_l.sum()),
        "repeat_merchant_definition": "merchant_key (src/moneydata.py) of the 2022 line "
                                      "appears among the training lines' merchant keys",
        "seed": SEED,
        "labels": "src/moneydata.py map_rows",
    }
    print(split_info)

    def report(pred):
        pred = [CATEGORIES[i] for i in pred.argmax(1)]
        yt, pr = np.array(yte, object), np.array(pred, object)
        s = score(yte, pred)
        s["accuracy_repeat_merchants"] = round(float((yt[seen_m] == pr[seen_m]).mean()), 4)
        s["accuracy_new_merchants"] = round(float((yt[~seen_m] == pr[~seen_m]).mean()), 4)
        return s

    base = fit_tfidf(xtr, ytr, **TFIDF_DEFAULT)
    nn, nn_info = fit_bilstm(xtr, ytr, xval, yval)
    a = ensemble(MODELS_DIR)                 # synthetic-trained, never saw MoneyData

    p_base, p_nn, p_a = base.predict_proba(xte), nn(xte), a(xte)
    p_ens = (p_base + p_nn) / 2
    results = {
        "TF-IDF + LogReg": {"settings": TFIDF_DEFAULT, **report(p_base)},
        "BiLSTM + attention": {**nn_info, **report(p_nn)},
        "Ensemble (TF-IDF + BiLSTM), time-split retrain of D's MoneyData half":
            report(p_ens),
        "D-style: mean of that ensemble and the synthetic A ensemble":
            report((p_ens + p_a) / 2),
        "Reference: synthetic A ensemble alone (no MoneyData training)": report(p_a),
    }

    # Refit on the WHOLE pre-2022 period (train + val), with nothing re-chosen:
    # TF-IDF has no tuned settings; the BiLSTM trains for the best epoch count
    # found on validation above. Validation is then no longer held out.
    full = distinct_lines(pre)
    xall, yall = full.text.tolist(), full.label.tolist()
    base_f = fit_tfidf(xall, yall, **TFIDF_DEFAULT)
    nn_f, nn_f_info = fit_bilstm(xall, yall, [], [], fixed_epochs=nn_info["best_epoch"])
    pb_f, pn_f = base_f.predict_proba(xte), nn_f(xte)
    full_merchants = set(full.merchant)
    seen_full = np.array([merchant_key(t) in full_merchants for t in xte])

    def report_full(prob):
        pred = [CATEGORIES[i] for i in prob.argmax(1)]
        yt, pr = np.array(yte, object), np.array(pred, object)
        s = score(yte, pred)
        s["accuracy_repeat_merchants"] = round(float((yt[seen_full] == pr[seen_full]).mean()), 4)
        s["accuracy_new_merchants"] = round(float((yt[~seen_full] == pr[~seen_full]).mean()), 4)
        return s

    refit = {
        "TF-IDF + LogReg": {"settings": TFIDF_DEFAULT, **report_full(pb_f)},
        "BiLSTM + attention": {**nn_f_info, **report_full(pn_f)},
        "Ensemble (TF-IDF + BiLSTM)": report_full((pb_f + pn_f) / 2),
        "D-style: mean of that ensemble and the synthetic A ensemble":
            report_full(((pb_f + pn_f) / 2 + p_a) / 2),
    }
    split_info["refit_train"] = (f"all labelled pre-2022 rows ({len(pre)} rows -> "
                                 f"{len(full)} distinct lines); test unchanged")
    split_info["refit_test_rows_repeat_merchant"] = int(seen_full.sum())
    split_info["refit_test_rows_new_merchant"] = int((~seen_full).sum())
    for name, r in refit.items():
        print(f"REFIT {name:69s} acc {r['accuracy']:.4f}  F1 {r['macro_f1']:.4f}  "
              f"repeat {r['accuracy_repeat_merchants']:.4f}  new {r['accuracy_new_merchants']:.4f}")
    for name, r in results.items():
        print(f"{name:75s} acc {r['accuracy']:.4f}  F1 {r['macro_f1']:.4f}  "
              f"repeat {r['accuracy_repeat_merchants']:.4f}  new {r['accuracy_new_merchants']:.4f}")
    record("time_split", {
        "question": "same user over time: train on one account's past, test on its next "
                    "year. NOT comparable with the unseen-merchant results.",
        "split": split_info,
        "excluded": {"saved models/moneydata/ (D's MoneyData half as deployed)":
                     "trained on merchant-split lines from all years including 2022, so "
                     "scoring it on 2022 would be contaminated; its recipe is retrained "
                     "on the time split instead"},
        "results_fit_on_train_part": results,
        "results_refit_on_all_pre_2022": refit,
        "script": "python scripts/time_split_eval.py",
    })


if __name__ == "__main__":
    main()
