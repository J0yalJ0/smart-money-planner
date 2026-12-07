"""MoneyData (Firat et al., EuroVis 2023; Laramee, Mendeley Data,
doi 10.17632/dnxtg6n4rv.1, CC BY 4.0) mapped onto the app's 8 categories.

Mapping = category map, then merchant overrides, then a direction rule:
spending categories keep debits only, Income keeps credits only (this drops
refunds and reversals that would teach e.g. 'amazon' -> Income).
"""
import re

import numpy as np
import pandas as pd

from config import ROOT
from text import clean

XLSX = ROOT / "data" / "moneydata.xlsx"
SHA256 = "716eaf9ad4a3cf60dc9c9c8a20ed9a917c545a1b5f139f40ed91d2104faa3ff7"

# MoneyData category -> app category (None = drop). Keys are stripped of spaces.
CATEGORY_MAP = {
    "Groceries": "Groceries",
    "Dine Out": "Eating out",
    "Travel": "Transport",
    "Bills": "Bills",
    "Insurance": "Bills",          # as in the Surge AI US mapping
    "Mortgage": "Bills",
    "Rent": "Bills",
    "Amazon": "Shopping",
    "Clothes": "Shopping",
    "Other Shopping": "Shopping",
    "Home Improvement": "Shopping",
    "Health": "Health",
    "Fitness": "Health",           # as in the Surge AI US mapping (Health & Fitness)
    "Paycheck": "Income",
    "Interest": "Income",
    "Supplementary Income": "Income",
    "Travel Reimbursement": "Income",
    # dropped: not spending categories the app tracks, or too mixed to label
    "Savings": None, "Investment": None, "Cash": None, "Others": None,
    "Services": None, "Services/Home Improvement": None, "Entertainment": None,
    "Hotels": None, "Safety Deposit Return": None, "Account transfer": None,
    "Food Shopping": None, "Purchase of uk.eg.org": None,
}

# Merchant overrides (regex on the cleaned description), applied after the
# category map and only to rows the category map kept or to the listed sources.
# (pattern, new category, source categories it applies to)
OVERRIDES = [
    # MoneyData has no Subscriptions category: take the subscription merchants
    (r"^audible", "Subscriptions", {"Entertainment"}),
    (r"^hpi instant ink", "Subscriptions", {"Other Shopping"}),
    (r"^skype", "Subscriptions", {"Bills"}),
    (r"^itunes", "Subscriptions", {"Bills"}),
    (r"^google youtube", "Subscriptions", {None}),        # uncategorised in the source
    (r"^paypal vimeo", "Subscriptions", {"Services"}),
    (r"^amazon (?:uk )?prime", "Subscriptions", {"Amazon"}),  # Prime (incl. Prime Video)
    # Entertainment was checked merchant by merchant: Audible (above) is its
    # only streaming/media subscription; cinemas, events and venues are dropped.
    # phone, broadband and energy are Bills (Surge AI US: Mobile Phone, Internet -> Bills)
    (r"^o 0$", "Bills", {"Other Shopping"}),               # 'O2' cleans to 'o 0'
    (r"^plusnet", "Bills", {"Entertainment"}),
    (r"^ecotricity|^british gas", "Bills", {"Home Improvement"}),
    (r"^corgi homeplan", "Bills", {"Home Improvement"}),   # boiler cover
    (r"^tristrams", "Bills", {"Home Improvement"}),        # letting agent
    # not what the category says
    (r"^foreign cash fee", None, {"Travel"}),
    (r"^trading0?uk|^trading 0 uk", None, {"Bills"}),
    (r"^save the change|^club lloyds waived|^dezrez", None, {"Insurance"}),
]

_AMAZON = re.compile(r"^(?:amazon|amzn|amz)")


# Merchant key for the grouped split: payment-processor prefixes and titles are
# skipped, Amazon's many spellings are one merchant, then the first word is used
# ('uber trip' -> uber, 'sumup todo latin' -> todo, 'amznmktplace' -> amazon).
_SKIP = {"sumup", "sq", "iz", "paypal", "eb", "www", "sp", "ms", "bls", "nbx",
         "wpy", "the", "mr", "mrs", "miss", "lnk", "0", "co", "uk"}


def merchant_key(text: str) -> str:
    words = [w for w in text.split() if w not in _SKIP] or text.split() or [""]
    w = words[0]
    if _AMAZON.match(w) or w.startswith("amzn"):
        return "amazon"
    return w


def load_raw() -> pd.DataFrame:
    d = pd.read_excel(XLSX, sheet_name=0)
    d["source_category"] = d["Category"].str.strip()
    d["description"] = d["Transaction Description"].astype(str)
    d["text"] = d["description"].map(clean)
    d["is_debit"] = d["Debit Amount"].notna()
    return d


def map_rows(d: pd.DataFrame) -> pd.Series:
    """App category per row (None = dropped)."""
    src = d["source_category"].where(d["source_category"].notna(), None)
    out = src.map(lambda c: CATEGORY_MAP.get(c) if c is not None else None)
    for pat, new, sources in OVERRIDES:
        hit = d["text"].str.contains(pat, regex=True) & src.isin(
            [s for s in sources if s is not None])
        if None in sources:
            hit |= d["text"].str.contains(pat, regex=True) & src.isna()
        out = out.where(~hit, new)
    out = out.astype(object).where(out.notna(), None)
    # direction rule
    spend = out.notna() & (out != "Income") & ~d["is_debit"]
    income = (out == "Income") & d["is_debit"]
    refund = (out == "Income") & d["text"].str.contains(_AMAZON)
    return out.where(~(spend | income | refund), None)


def distinct_lines(d: pd.DataFrame) -> pd.DataFrame:
    """One row per distinct cleaned line: majority label, and how many source
    rows it stands for. Lines whose rows disagree are counted in 'conflict'."""
    k = d.assign(label=map_rows(d)).dropna(subset=["label"])
    g = k.groupby("text")
    out = pd.DataFrame({
        "label": g["label"].agg(lambda s: s.value_counts().sort_index()
                                .sort_values(ascending=False, kind="stable").index[0]),
        "rows": g.size(),
        "conflict": g["label"].nunique() > 1,
        "example": g["description"].first(),
    }).reset_index()
    out["merchant"] = out["text"].map(merchant_key)
    return out


def split_by_merchant(lines: pd.DataFrame, seed: int = 42,
                      shares=(("train", 0.70), ("val", 0.15), ("test", 0.15))) -> pd.Series:
    """Train/val/test per line, grouped by merchant key.

    - Amazon (every spelling) goes to train only.
    - Each merchant gets the category most of its lines have; within each
      category the merchants are shuffled (seed), the first goes to test, the
      second to val, and the rest fill whichever split is furthest below its
      share of that category's lines. So every category has >= 1 merchant in
      val and in test.
    """
    rng = np.random.default_rng(seed)
    m = lines.groupby("merchant").agg(
        n=("text", "size"),
        cat=("label", lambda s: s.value_counts().sort_index()
             .sort_values(ascending=False, kind="stable").index[0]))
    where = {"amazon": "train"}
    for cat in sorted(m.cat.unique()):
        merchants = sorted(i for i in m.index[m.cat == cat] if i != "amazon")
        merchants = [merchants[i] for i in rng.permutation(len(merchants))]
        total = m.loc[merchants, "n"].sum()
        have = {s: 0 for s, _ in shares}
        for j, name in enumerate(merchants):
            if j == 0:
                s = "test"
            elif j == 1:
                s = "val"
            else:
                s = max(shares, key=lambda sf: sf[1] * total - have[sf[0]])[0]
            where[name] = s
            have[s] += m.loc[name, "n"]
    return lines["merchant"].map(where)
