"""Reads a bank statement file (CSV or plain text) into payment rows.

Banks export statements in different layouts, so this module finds the
columns itself:
- description: Description / Details / Narrative / Merchant / Payee / Memo ...
- amount: one Amount column (negative = money out), or separate
  Paid out / Debit and Paid in / Credit columns, optionally with a
  Debit/Credit type column
- date: Date / Transaction date / Posted date ... (UK day-first formats first)

Files without a header row are handled by guessing each column from its
content. Plain text lines such as "12/12/2026 TESCO STORES 31.20" also work.

Pure functions (no web or model code), like planner.py.
"""
from __future__ import annotations

import csv
import io
import re
from datetime import date, datetime

MAX_ROWS = 1000

DESC_NAMES = ["description", "transaction description", "details", "transaction details",
              "narrative", "merchant", "payee", "name", "memo", "particulars",
              "transaction text", "transaction", "reference", "counter party", "counterparty"]
AMOUNT_NAMES = ["amount", "transaction amount", "value", "transaction value", "amount gbp",
                "amount (gbp)", "amount (£)", "sum"]
OUT_NAMES = ["paid out", "money out", "debit", "debit amount", "withdrawal", "withdrawals",
             "out", "spent"]
IN_NAMES = ["paid in", "money in", "credit", "credit amount", "deposit", "deposits", "in",
            "received"]
DATE_NAMES = ["date", "transaction date", "posted date", "posting date", "value date",
              "booking date", "completed date", "started date"]
TYPE_NAMES = ["type", "transaction type", "dr/cr", "debit/credit", "cr/dr"]

DATE_FORMATS = ["%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d", "%d-%m-%Y", "%d-%m-%y", "%d.%m.%Y",
                "%d %b %Y", "%d %B %Y", "%d-%b-%Y", "%d-%b-%y", "%d %b %y", "%Y/%m/%d",
                "%m/%d/%Y"]
_DATE_START = re.compile(r"^\s*(\d{1,4}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}[ \-][A-Za-z]{3,9}[ \-]\d{2,4})\s+")
_AMOUNT_END = re.compile(r"\s+(-?[£$€]?\s?-?\(?[\d,]+\.\d{2}\)?(?:\s?(?:CR|DR))?)\s*$", re.I)


def _norm(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[_\-]+", " ", str(name).strip().lower().lstrip("﻿")))


def parse_amount(value) -> float | None:
    """'£1,234.50' -> 1234.5, '(12.00)' and '12.00 DR' -> -12.0, '' -> None."""
    s = str(value or "").strip()
    if not s:
        return None
    sign = 1
    up = s.upper()
    if up.endswith("DR"):
        sign, s = -1, s[:-2]
    elif up.endswith("CR"):
        s = s[:-2]
    s = s.strip()
    if s.startswith("(") and s.endswith(")"):
        sign, s = -1, s[1:-1]
    if re.fullmatch(r"[£$€]?\s?-?\d{1,3}(\.\d{3})*,\d{2}", s):   # European: 8,50 or 1.234,50
        s = s.replace(".", "").replace(",", ".")
    s = re.sub(r"[£$€,\s]", "", s)
    if s.startswith("-"):
        sign, s = -sign, s[1:]
    s = s.lstrip("+")
    try:
        return sign * float(s)
    except ValueError:
        return None


def parse_date(value) -> date | None:
    s = str(value or "").strip()
    if not s:
        return None
    s = s.split("T")[0].split(" 00:")[0]
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _find(headers: list[str], names: list[str]) -> int | None:
    norm = [_norm(h) for h in headers]
    for n in names:                       # exact names first, in priority order
        if n in norm:
            return norm.index(n)
    for n in names:                       # then headers that contain the name
        if len(n) > 3:
            for i, h in enumerate(norm):
                if n in h:
                    return i
    return None


def _looks_like_header(row: list[str]) -> bool:
    cells = [c for c in row if c.strip()]
    if not cells:
        return False
    no_numbers = all(parse_amount(c) is None and parse_date(c) is None for c in cells)
    return no_numbers and _find(row, DESC_NAMES + AMOUNT_NAMES + OUT_NAMES + DATE_NAMES) is not None


def _guess_columns(rows: list[list[str]]) -> dict:
    """No header row: pick columns by what their cells look like."""
    width = max(len(r) for r in rows)
    sample = rows[:50]

    def share(i, test):
        cells = [r[i] for r in sample if i < len(r) and r[i].strip()]
        return sum(1 for c in cells if test(c)) / len(cells) if cells else 0

    dates = [i for i in range(width) if share(i, lambda c: parse_date(c) is not None) > 0.6]
    amounts = [i for i in range(width) if i not in dates
               and share(i, lambda c: parse_amount(c) is not None) > 0.6]
    texts = [i for i in range(width) if i not in dates and i not in amounts]

    def letters(i):
        return sum(len(re.findall(r"[A-Za-z]", r[i])) for r in sample if i < len(r))
    desc = max(texts, key=letters) if texts else None
    return {"desc": desc, "amount": amounts[0] if amounts else None,
            "date": dates[0] if dates else None, "out": None, "in": None, "type": None}


def _rows_from_text_lines(text: str) -> list[dict]:
    """Plain lines: '[date] DESCRIPTION amount'."""
    out = []
    for line in text.splitlines():
        if not line.strip():
            continue
        d = None
        m = _DATE_START.match(line)
        if m:
            d = parse_date(m.group(1))
            if d:
                line = line[m.end():]
        a = _AMOUNT_END.search(line)
        amount = parse_amount(a.group(1)) if a else None
        desc = line[:a.start()].strip() if a else line.strip()
        suffix = a.group(1).upper().rstrip() if a else ""
        direction = "in" if suffix.endswith("CR") else "out" if suffix.endswith("DR") else None
        out.append({"description": desc, "amount": amount, "date": d, "direction": direction})
    return out


def read_statement(text: str) -> tuple[list[dict], list[str]]:
    """Returns (rows, problems).

    Each row: {description, amount (positive), date (date or None), direction}
    where direction is 'out', 'in' or None when the file doesn't say.
    """
    text = text.lstrip("﻿")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return [], ["The file is empty."]
    try:
        dialect = csv.Sniffer().sniff("\n".join(lines[:20]), delimiters=",;\t|")
        delim = dialect.delimiter
    except csv.Error:
        delim = ","
    table = [r for r in csv.reader(io.StringIO("\n".join(lines)), delimiter=delim)
             if any(c.strip() for c in r)]

    if max(len(r) for r in table) < 2:
        raw = _rows_from_text_lines(text)
    else:
        if _looks_like_header(table[0]):
            head, body = table[0], table[1:]
            cols = {"desc": _find(head, DESC_NAMES), "amount": _find(head, AMOUNT_NAMES),
                    "out": _find(head, OUT_NAMES), "in": _find(head, IN_NAMES),
                    "date": _find(head, DATE_NAMES), "type": _find(head, TYPE_NAMES)}
            if cols["desc"] is None:     # fall back to the most "texty" column
                cols["desc"] = _guess_columns(body)["desc"] if body else None
            if cols["amount"] is None and cols["out"] is None and cols["in"] is None:
                g = _guess_columns(body) if body else {}
                cols["amount"] = g.get("amount")
        else:
            body = table
            cols = _guess_columns(body)
        if cols["desc"] is None:
            return [], ["Couldn't find a description column. Use a CSV with a "
                        "'Description' and an 'Amount' column."]
        raw = []
        for r in body:
            def cell(key):
                i = cols[key]
                return r[i].strip() if i is not None and i < len(r) else ""
            direction, amount = None, None
            out_v, in_v = parse_amount(cell("out")), parse_amount(cell("in"))
            if out_v:
                amount, direction = abs(out_v), "out"
            elif in_v:
                amount, direction = abs(in_v), "in"
            else:
                amount = parse_amount(cell("amount"))
                if amount is not None and amount < 0:
                    direction = "out"
                kind = _norm(cell("type"))
                if kind in ("credit", "cr", "c", "deposit", "money in", "paid in"):
                    direction = "in"
                elif kind in ("debit", "dr", "d", "withdrawal", "money out", "paid out"):
                    direction = "out"
            raw.append({"description": cell("desc"), "amount": amount,
                        "date": parse_date(cell("date")), "direction": direction})

    # If the file uses one signed amount column, positive values are money in.
    signed = any(r["amount"] is not None and r["amount"] < 0 for r in raw)
    rows, problems = [], []
    for n, r in enumerate(raw, start=1):
        if len(rows) >= MAX_ROWS:
            problems.append(f"Only the first {MAX_ROWS} payments were read.")
            break
        desc = re.sub(r"\s+", " ", r["description"] or "").strip()[:200]
        if not desc or r["amount"] is None:
            problems.append(f"Row {n}: no description or amount, skipped.")
            continue
        if r["amount"] == 0:
            continue
        direction = r["direction"]
        if direction is None and signed:
            direction = "out" if r["amount"] < 0 else "in"
        rows.append({"description": desc, "amount": round(abs(r["amount"]), 2),
                     "date": r["date"], "direction": direction})
    if not rows:
        problems.insert(0, "Couldn't find any payments in this file. Use a CSV with a "
                           "'Description' and an 'Amount' column, or lines like "
                           "'12/12/2026 TESCO STORES 31.20'.")
    return rows, problems
