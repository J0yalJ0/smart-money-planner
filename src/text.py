"""Text cleaning shared by training and the backend API (must stay identical)."""
import re

_SEP = re.compile(r"[*/\\.,:;_\-+()#'\"|]+")
_NUM = re.compile(r"\d+")
_SPACE = re.compile(r"\s+")


def clean(text: str) -> str:
    """'TESCO STORES 2234 BELFAST' -> 'tesco stores 0 belfast'.

    - lowercase (banks mix upper, lower and title case)
    - punctuation such as * / . - becomes a space ('UBER *TRIP' -> 'uber trip')
    - every run of digits becomes '0' (store numbers and refs carry no category)
    """
    t = str(text).lower()
    t = _SEP.sub(" ", t)
    t = _NUM.sub(" 0 ", t)
    return _SPACE.sub(" ", t).strip()


# Card-payment processor prefixes (SumUp, Square, iZettle, PayPal, ...), as
# skipped by src/moneydata.py merchant_key. Removed only at the START of a line.
PROCESSOR_PREFIXES = {"sumup", "sq", "iz", "paypal", "eb", "www", "sp", "ms", "bls", "nbx",
                      "wpy", "lnk", "crv", "zettle"}


def clean_v2(cleaned: str) -> str:
    """Extra cleaning on top of clean() (input is already cleaned), used as a
    TF-IDF preprocessor in the accuracy experiments:
    'iz secret burger' -> 'secret burger', 'amazon co uk 0 t 0 uu' -> 'amazon co uk uu'.
    - leading processor prefixes removed
    - '0' tokens (numbers) and single-letter tokens (card / reference codes) removed
    Falls back to the input if nothing is left."""
    words = cleaned.split()
    while words and words[0] in PROCESSOR_PREFIXES:
        words = words[1:]
    words = [w for w in words if w != "0" and len(w) > 1]
    return " ".join(words) or cleaned
