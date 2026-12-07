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
