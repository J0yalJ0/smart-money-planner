"""Smart Money Planner API (FastAPI).

Run from the project folder:
    uvicorn backend.main:app --reload --port 8000

Endpoints
    GET    /api/state                 dashboard data (summary, budgets, recent payments)
    POST   /api/classify              categorise one line, without saving it
    POST   /api/payments              add a payment -> category + instant evaluation
    POST   /api/upload                import a bank statement file (CSV or text)
    PATCH  /api/payments/{id}         correct a payment's category (saved for retraining)
    DELETE /api/payments/{id}         remove a payment
    PUT    /api/budgets               set monthly budgets per category
    POST   /api/demo                  load a sample month (for the presentation)
    POST   /api/reset                 clear all payments
    GET    /api/metrics               model results from results/metrics.json
"""
from __future__ import annotations

import csv
import json
import re
import uuid
from contextvars import ContextVar
from datetime import date, datetime
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend import planner, statement
from backend.predictor import CATEGORIES, Predictor

ROOT = Path(__file__).resolve().parents[1]
STATE_FILE = ROOT / "backend" / "state.json"          # used when no visitor ID is sent
STATE_DIR = ROOT / "backend" / "states"               # one file per visitor
FEEDBACK_FILE = ROOT / "data" / "feedback_corrections.csv"
FRONTEND_DIST = ROOT / "frontend" / "dist"            # built React app (served in production)

DEFAULT_BUDGETS = {"Groceries": 200, "Eating out": 150, "Transport": 80, "Subscriptions": 40,
                   "Bills": 250, "Shopping": 80, "Health": 40}

# Each browser sends an anonymous random ID (X-Client-Id) so every visitor has
# their own private budget. Set by an async dependency so the sync routes see it.
_client_id: ContextVar[str | None] = ContextVar("client_id", default=None)
_ID_OK = re.compile(r"^[A-Za-z0-9-]{8,64}$")


async def set_client(x_client_id: str | None = Header(default=None)) -> None:
    _client_id.set(x_client_id if x_client_id and _ID_OK.match(x_client_id) else None)


app = FastAPI(title="Smart Money Planner API", dependencies=[Depends(set_client)])
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
model = Predictor()


# ---------------------------------------------------------------- storage
def state_file() -> Path:
    cid = _client_id.get()
    return STATE_DIR / f"{cid}.json" if cid else STATE_FILE


def load_state() -> dict:
    f = state_file()
    if f.exists():
        return json.loads(f.read_text())
    return {"budgets": dict(DEFAULT_BUDGETS), "payments": [], "today": None}


def save_state(state: dict) -> None:
    f = state_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(state, indent=2))


def today_of(state: dict) -> date:
    return date.fromisoformat(state["today"]) if state.get("today") else date.today()


def month_payments(state: dict) -> list[dict]:
    t = today_of(state)
    return [p for p in state["payments"]
            if date.fromisoformat(p["date"]).replace(day=1) == t.replace(day=1)]


def dashboard(state: dict) -> dict:
    t = today_of(state)
    pays = month_payments(state)
    s = planner.summary(pays, state["budgets"], CATEGORIES, t)
    s["recent"] = sorted(state["payments"], key=lambda p: (p["date"], p["created"]),
                         reverse=True)[:8]
    s["categories"] = CATEGORIES
    s["budget_settings"] = state["budgets"]
    return s


# ---------------------------------------------------------------- schemas
class Line(BaseModel):
    description: str = Field(min_length=1, max_length=200)


class NewPayment(Line):
    amount: float = Field(gt=0, lt=100000)
    date: str | None = None          # ISO date; default = the planner's today


class StatementFile(BaseModel):
    filename: str = Field(default="statement.csv", max_length=200)
    text: str = Field(min_length=1, max_length=2_000_000)


class Correction(BaseModel):
    category: str


# ---------------------------------------------------------------- routes
@app.get("/api/state")
def get_state():
    return dashboard(load_state())


@app.post("/api/classify")
def classify(line: Line):
    return model.predict(line.description)


@app.post("/api/payments")
def add_payment(new: NewPayment):
    state = load_state()
    pred = model.predict(new.description)
    payment = {
        "id": uuid.uuid4().hex[:10],
        "description": new.description.strip(),
        "amount": round(new.amount, 2),
        "date": new.date or today_of(state).isoformat(),
        "category": pred["category"],
        "confidence": pred["confidence"],
        "keywords": pred["keywords"],
        "corrected": False,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    # Keep "created" after every existing payment so the newest shows first.
    if state["payments"]:
        payment["created"] = max(payment["created"], max(p["created"] for p in state["payments"]) + "z")
    state["payments"].append(payment)
    save_state(state)
    evaluation = planner.evaluate(payment, month_payments(state), state["budgets"],
                                  CATEGORIES, today_of(state))
    return {"payment": payment, "prediction": pred, "evaluation": evaluation,
            "state": dashboard(state)}


@app.post("/api/upload")
def upload_statement(file: StatementFile):
    """Read every line of a statement, categorise it, and add it as a payment."""
    rows, problems = statement.read_statement(file.text)
    if not rows:
        raise HTTPException(400, problems[0] if problems else "No payments found in the file.")
    state = load_state()
    today = today_of(state)
    seen = {(p["date"], p["description"], p["amount"]) for p in state["payments"]}
    latest = max(p["created"] for p in state["payments"]) if state["payments"] else ""
    added, duplicates, unsure = [], 0, 0
    for i, r in enumerate(rows):
        day = (r["date"] or today).isoformat()
        if (day, r["description"], r["amount"]) in seen:
            duplicates += 1
            continue
        seen.add((day, r["description"], r["amount"]))
        pred = model.predict(r["description"])
        category = pred["category"]
        # The statement says money came in: count it as income, not as spending
        # (salary, transfers, refunds).
        if r["direction"] == "in":
            category = "Income"
        first, second = pred["top"][0]["prob"], pred["top"][1]["prob"]
        needs_check = r["direction"] != "in" and (first < 0.5 or first - second < 0.3)
        unsure += needs_check
        created = datetime.now().isoformat(timespec="seconds") + f".{i:04d}"
        added.append({
            "id": uuid.uuid4().hex[:10], "description": r["description"],
            "amount": r["amount"], "date": day, "category": category,
            "confidence": pred["confidence"], "keywords": pred["keywords"],
            "corrected": False, "needs_check": needs_check, "source": "statement",
            "created": max(created, latest + "z") if latest else created,
        })
        latest = added[-1]["created"]
    state["payments"].extend(added)
    # Show the statement's month on the dashboard if it's from another month,
    # and move "today" to its last day if the statement runs past it.
    dated = [date.fromisoformat(p["date"]) for p in added]
    if dated and (max(dated).replace(day=1) != today.replace(day=1) or max(dated) > today):
        state["today"] = max(dated).isoformat()
    save_state(state)
    counts = {}
    for p in added:
        counts[p["category"]] = counts.get(p["category"], 0) + 1
    return {
        "filename": file.filename, "imported": len(added), "duplicates": duplicates,
        "skipped": len([x for x in problems if x.startswith("Row")]),
        "problems": problems[:5], "unsure": unsure, "by_category": counts,
        "payments": added, "state": dashboard(state),
    }


@app.patch("/api/payments/{pid}")
def correct_payment(pid: str, fix: Correction):
    if fix.category not in CATEGORIES:
        raise HTTPException(400, f"Unknown category {fix.category}")
    state = load_state()
    for p in state["payments"]:
        if p["id"] == pid:
            old = p["category"]
            p["category"], p["corrected"] = fix.category, True
            p["needs_check"] = False
            save_state(state)
            # Keep corrections as new labelled data for future retraining.
            new_file = not FEEDBACK_FILE.exists()
            FEEDBACK_FILE.parent.mkdir(parents=True, exist_ok=True)
            with FEEDBACK_FILE.open("a", newline="") as f:
                w = csv.writer(f)
                if new_file:
                    w.writerow(["description", "predicted", "category"])
                w.writerow([p["description"], old, fix.category])
            # Also return the payment's evaluation under its new category, so the
            # "Instant evaluation" card can update when the user picks a category.
            evaluation = planner.evaluate(p, month_payments(state), state["budgets"],
                                          CATEGORIES, today_of(state))
            return {**dashboard(state), "payment": p, "evaluation": evaluation}
    raise HTTPException(404, "Payment not found")


@app.delete("/api/payments/{pid}")
def delete_payment(pid: str):
    state = load_state()
    state["payments"] = [p for p in state["payments"] if p["id"] != pid]
    save_state(state)
    return dashboard(state)


@app.put("/api/budgets")
def set_budgets(budgets: dict[str, float]):
    state = load_state()
    for c, v in budgets.items():
        if c in CATEGORIES and c != "Income" and v >= 0:
            state["budgets"][c] = round(float(v), 2)
    save_state(state)
    return dashboard(state)


DEMO = [  # (day, description, amount): a believable first 18 days of December
    (1, "SALARY ULSTER UNIVERSITY BGC", 1150.00), (1, "BRITISH GAS DD REF 99213", 45.00),
    (1, "VODAFONE DD", 20.00), (2, "TESCO STORES 2234 BELFAST", 31.20),
    (2, "NETFLIX.COM", 10.99), (3, "TRANSLINK METRO 0042", 2.50),
    (3, "COSTA COFFEE BELFAST", 3.95), (4, "DELIVEROO *ORDER 1183", 22.40),
    (5, "SPOTIFY P1A2B3", 10.99), (5, "NI WATER DD", 25.00),
    (6, "LIDL NI LISBURN", 18.75), (6, "UBER *TRIP", 9.80),
    (7, "NANDOS BELFAST", 26.50), (8, "AMZN MKTP UK*2X4KD", 22.00),
    (8, "POWER NI DD REF 5521", 30.00), (9, "BOOTS 1182 BELFAST", 8.40),
    (10, "JUST EAT", 19.85), (10, "MAXOL SERVICE STATION", 18.70),
    (11, "SAINSBURYS LOCAL", 14.60), (12, "MCDONALDS 4521", 7.30),
    (13, "PUREGYM MONTHLY", 21.99), (14, "PIZZA HUT BELFAST", 24.60),
    (15, "TESCO EXPRESS 1188", 12.40), (16, "STARBUCKS", 4.85),
    (17, "WAGAMAMA BELFAST", 21.00), (17, "TRANSLINK METRO 0042", 2.50),
    (18, "ASDA SUPERSTORE", 23.40),
]


@app.post("/api/demo")
def load_demo():
    state = {"budgets": dict(DEFAULT_BUDGETS), "payments": [], "today": "2026-12-18"}
    for i, (d, desc, amt) in enumerate(DEMO):
        pred = model.predict(desc)
        state["payments"].append({
            "id": uuid.uuid4().hex[:10], "description": desc, "amount": amt,
            "date": f"2026-12-{d:02d}", "category": pred["category"],
            "confidence": pred["confidence"], "keywords": pred["keywords"],
            "corrected": False, "created": f"2026-12-{d:02d}T{8 + i % 12:02d}:00:00"})
    save_state(state)
    return dashboard(state)


@app.post("/api/reset")
def reset():
    state = load_state()
    state["payments"], state["today"] = [], None
    save_state(state)
    return dashboard(state)


@app.get("/api/metrics")
def metrics():
    f = ROOT / "results" / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else {}


# In production the built React app is served from the same server, so the
# whole planner is one link. Registered last, so /api/* routes match first.
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="app")
