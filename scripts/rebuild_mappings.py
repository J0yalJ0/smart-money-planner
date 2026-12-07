"""Rebuild the Surge AI US and Ryan Ward AU label mappings used in the report.

The original mappings were lost. The report gives the per-category row counts
after mapping, so this script:
  1. lists, for each source label, the app categories it could plausibly map to
     (or "drop"),
  2. finds every assignment that reproduces the report's counts exactly,
  3. scores the old (synthetic-trained) models in results_synthetic/ under each
     candidate, and keeps the one that reproduces the old metrics.json.

Run from the project root:  python scripts/rebuild_mappings.py
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "backend"))

from config import CATEGORIES  # noqa: E402
from numpy_bilstm import NumpyBiLSTM  # noqa: E402
from text import clean  # noqa: E402

DATA = ROOT / "data"
OLD = ROOT / "results_synthetic"

US_TARGET = {"Eating out": 91, "Shopping": 48, "Bills": 46, "Groceries": 45,
             "Subscriptions": 41, "Income": 32, "Health": 27, "Transport": 23}
AU_TARGET = {"Eating out": 145, "Transport": 54, "Groceries": 13, "Bills": 7,
             "Income": 6, "Subscriptions": 1}

# Ryan Ward AU: the counts allow exactly one mapping (checked below).
AU_MAP = {
    "Food": "Eating out", "Supermarket": "Groceries",
    "Myki": "Transport", "Car": "Transport", "Taxi": "Transport", "Petrol": "Transport",
    "Bills": "Bills", "Income": "Income", "Interest": "Income", "Spotify": "Subscriptions",
    "Entertainment": None, "International Fee": None, "Internal transfer": None,
    "Swimming": None,
}

# Surge AI US: plausible targets for each source label (None = drop).
# Labels not listed can only be dropped.
G, E, T, S, B, SH, H, I = ("Groceries", "Eating out", "Transport", "Subscriptions",
                           "Bills", "Shopping", "Health", "Income")
US_OPTIONS = {
    "Food & Drink / Groceries": [G],
    "Food & Drink / Restaurants": [E],
    "Food & Drink / Food delivery": [E],
    "Food & Drink / Coffee and tea": [E],
    "Food & Drink / Fast food": [E],
    "Food & Drink / Alcohol & Bars": [E, None],
    "Food & Drink / Bakeries, ice cream shops and dessert shops": [E, None],
    "Food & Drink / Other": [E, None],
    "Food & Drink / Vending machines": [E, None],
    "Entertainment / TV and movies": [S, None],
    "Entertainment / Music": [S, None],
    "Entertainment / Video games": [S, SH, None],
    "General Services / Other non-entertainment online subscriptions": [S, None],
    "General Services / Cloud storage": [S, None],
    "General Services / Health & Fitness": [H, S, None],
    "General Services / Education": [B, None],
    "Rent & Utilities / Electricity, natural gas and propane energy": [B],
    "Rent & Utilities / Mobile Phone": [B, S],
    "Rent & Utilities / Internet": [B, S],
    "Rent & Utilities / Water": [B],
    "Rent & Utilities / Rent": [B, None],
    "Loans / Mortgage payments": [B, None],
    "Loans / Credit card payment": [B, None],
    "Loans / Personal loans": [B, None],
    "Loans / Car loan payments": [B, T, None],
    "General Services / Auto insurance": [B, T, None],
    "General Services / Other insurance": [B, None],
    "General Services / Health insurance": [B, H, None],
    "General Services / Childcare": [B, None],
    "General Services / Home Repair/Maintenance": [B, None],
    "Government/Non-Profit / Taxes": [B, None],
    "General Merchandise / Other": [SH],
    "General Merchandise / Clothing": [SH],
    "General Merchandise / Books": [SH],
    "General Merchandise / Electronics": [SH],
    "General Merchandise / Sporting goods": [SH],
    "General Merchandise / Pet supplies": [SH],
    "General Merchandise / Houseware": [SH],
    "General Merchandise / Online marketplaces": [SH],
    "General Merchandise / Product refunds": [SH, I, None],
    "General Merchandise / Beauty, cosmetics, personal care items and toiletries": [SH, H],
    "Medical / Pharmacies and supplements": [H],
    "Medical / Primary, dental, eye, and nursing care": [H],
    "Medical / Veterinary services": [H, None],
    "Transportation / Gas": [T],
    "Transportation / Automobile maintenance and fees": [T, B, None],
    "Transportation / Taxis and ride shares": [T],
    "Transportation / Parking": [T, None],
    "Transportation / Public Transport": [T],
    "Transportation / Tolls": [T, None],
    "Travel / Rental cars": [T, None],
    "Travel / Flights": [T, None],
    "Income / Wages, gig economy, tips": [I],
    "Income / Interest, investment returns, and dividends": [I],
    "Income / Other": [I],
    "Income / Tax refund": [I, None],
    "Income / Child support, alimony": [I, None],
    "Bank Transfers / Banking rewards": [I, None],
    "Bank Transfers / Bank refunds": [I, None],
    "General Services / Service refunds": [I, None],
}


def solve(counts: dict, options: dict, target: dict):
    """All assignments label -> category (or None) whose totals equal target."""
    labels = sorted(counts, key=lambda k: -counts[k])
    opts = {k: options.get(k, [None]) for k in labels}
    sols, cur = [], {}
    left = {c: v for c, v in target.items()}

    # remaining capacity each category could still receive from later labels
    def feasible(i):
        cap = {c: 0 for c in target}
        for k in labels[i:]:
            for o in opts[k]:
                if o is not None:
                    cap[o] += counts[k]
        return all(0 <= left[c] <= cap[c] for c in target)

    def rec(i):
        if not feasible(i):
            return
        if i == len(labels):
            sols.append(dict(cur))
            return
        k = labels[i]
        for o in opts[k]:
            if o is not None:
                if counts[k] > left[o]:
                    continue
                left[o] -= counts[k]
            cur[k] = o
            rec(i + 1)
            if o is not None:
                left[o] += counts[k]
        cur.pop(k, None)

    rec(0)
    return sols


class OldModels:
    def __init__(self):
        self.bilstm = NumpyBiLSTM(OLD / "models" / "bilstm_attention.npz")
        self.base = joblib.load(OLD / "models" / "baseline.joblib")

    def probs(self, texts):
        cleaned = [clean(t) for t in texts]
        p_base = self.base.predict_proba(cleaned)
        p_nn = np.stack([self.bilstm.predict(t)[0] for t in cleaned])
        return {"TF-IDF + LogReg": p_base, "BiLSTM + attention": p_nn,
                "Ensemble (BiLSTM + TF-IDF)": (p_base + p_nn) / 2}


def score(y_true, prob):
    """Macro F1 over the categories present in y_true (the old metrics.json
    convention: AU has no Shopping or Health rows, so it averages over 6)."""
    y_pred = [CATEGORIES[i] for i in prob.argmax(1)]
    labels = [c for c in CATEGORIES if c in set(y_true)]
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, labels=labels, average="macro",
                                       zero_division=0), 4)}


def main():
    old = json.loads((OLD / "metrics.json").read_text())
    models = OldModels()

    us = pd.read_csv(DATA / "surgeai_us.csv")
    au = pd.read_csv(DATA / "ryanward_au.csv")

    # --- AU: check uniqueness of the mapping against the counts
    au_counts = au.category.value_counts().to_dict()
    au_opts = {k: sorted({AU_MAP[k], None}, key=lambda x: x is None) for k in au_counts}
    au_sols = solve(au_counts, au_opts, AU_TARGET)
    print(f"AU: {len(au_sols)} mapping(s) reproduce the counts")

    # --- US: all mappings reproducing the counts
    us_counts = us.transaction_category.value_counts().to_dict()
    us_sols = solve(us_counts, US_OPTIONS, US_TARGET)
    print(f"US: {len(us_sols)} mapping(s) reproduce the counts")

    p_us = models.probs(us.transaction_text.tolist())
    p_au = models.probs(au.description.tolist())

    def check(name, df, label_col, probs, mapping, key):
        y = df[label_col].map(mapping)
        keep = y.notna().to_numpy()
        res, ok = {}, True
        for m, p in probs.items():
            s = score(y[keep].tolist(), p[keep])
            want = old[m][key]
            match = all(abs(s[k] - want[k]) < 6e-4 for k in ("accuracy", "macro_f1"))
            ok &= match
            res[m] = (s, want, match)
        return ok, res

    au_ok, au_res = check("AU", au, "category", p_au, au_sols[0], "real_ryanward_au")
    us_matches = []
    for sol in us_sols:
        ok, res = check("US", us, "transaction_category", p_us, sol, "real_surge_us")
        if ok:
            us_matches.append((sol, res))
    print(f"US: {len(us_matches)} of those reproduce all old metrics")

    def show(res):
        for m, (s, want, match) in res.items():
            print(f"  {m:28s} acc {s['accuracy']:.4f} (old {want['accuracy']:.4f})  "
                  f"F1 {s['macro_f1']:.4f} (old {want['macro_f1']:.4f})  "
                  f"{'match' if match else 'DIFFERENT'}")

    print("AU scores:")
    show(au_res)
    if us_matches:
        print("US scores (matching mapping):")
        show(us_matches[0][1])
    else:  # report the closest so the user can see the gap
        best = None
        for sol in us_sols:
            _, res = check("US", us, "transaction_category", p_us, sol, "real_surge_us")
            gap = sum(abs(s["macro_f1"] - w["macro_f1"]) for s, w, _ in res.values())
            if best is None or gap < best[0]:
                best = (gap, sol, res)
        print("US scores (closest mapping, no exact match):")
        show(best[2])
        us_matches = [(best[1], best[2])]

    if len(us_matches) > 1:
        diff = sorted({k for s, _ in us_matches for k in s
                       if len({m[0][k] for m in us_matches}) > 1})
        print("Matching US mappings disagree on:")
        for i, (sol, _) in enumerate(us_matches):
            print(f"  option {i}: " + ", ".join(f"{k} -> {sol[k]}" for k in diff))
        # Equally good on every metric; keep the one that sends Tolls (a
        # "Transportation" label in the source) to Transport.
        us_matches.sort(key=lambda m: m[0].get("Transportation / Tolls") != T)

    out = {
        "_note": "Rebuilt from report counts and checked against results_synthetic/metrics.json. "
                 "null = row dropped.",
        "surge_ai_us": {"text_column": "transaction_text",
                        "label_column": "transaction_category",
                        "mapping": dict(sorted(us_matches[0][0].items()))},
        "ryanward_au": {"text_column": "description", "label_column": "category",
                        "dedupe": "description",
                        "mapping": dict(sorted(au_sols[0].items()))},
    }
    (DATA / "label_mappings.json").write_text(json.dumps(out, indent=2))
    print("wrote data/label_mappings.json")


if __name__ == "__main__":
    main()
