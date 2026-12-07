"""Planner logic: turns categorised payments into an instant budget evaluation.

Pure functions (no web or model code) so they are easy to test and explain.
"""
from __future__ import annotations

import calendar
from datetime import date

STATUS_ON_TRACK = "On track"
STATUS_WARNING = "Warning"
STATUS_OVER = "Over budget"

# A category is "on track" while the share of its budget used stays within
# this many percentage points of the share of the month that has passed.
TOLERANCE = 0.10


def month_progress(today: date) -> tuple[int, int, float]:
    days = calendar.monthrange(today.year, today.month)[1]
    return today.day, days, today.day / days


def status_for(spent: float, budget: float, month_share: float) -> str:
    if budget <= 0:
        return STATUS_OVER if spent > 0 else STATUS_ON_TRACK
    used = spent / budget
    if used > 1.0:
        return STATUS_OVER
    if used > month_share + TOLERANCE:
        return STATUS_WARNING
    return STATUS_ON_TRACK


def forecast(spent: float, day: int, days: int) -> float:
    """Straight-line month-end forecast: spending so far per day x days in month."""
    return spent / max(day, 1) * days


def category_totals(payments: list[dict], categories: list[str]) -> dict[str, float]:
    totals = {c: 0.0 for c in categories}
    for p in payments:
        if p["category"] in totals and p["category"] != "Income":
            totals[p["category"]] += p["amount"]
    return totals


def tip_for(category: str, status: str, left: float, days_left: int,
            totals: dict[str, float], budgets: dict[str, float], month_share: float) -> str:
    if status == STATUS_ON_TRACK:
        return (f"Nice. £{left:,.2f} left for {category.lower()} with {days_left} days to go. "
                "You're on track.")
    # Suggest moving money from the category with the most room left.
    spare = {c: budgets[c] - totals.get(c, 0.0) - budgets[c] * (1 - month_share) * 0.5
             for c in budgets if c not in (category, "Income", "Bills") and budgets[c] > 0}
    donor = max(spare, key=spare.get) if spare else None
    move = ""
    if donor and spare[donor] >= 5:
        amount = 5 * round(min(spare[donor], max(abs(left), 10)) / 5)
        used = 100 * totals.get(donor, 0.0) / budgets[donor]
        move = f" Moving £{amount:,.0f} from {donor} (only {used:.0f}% used) would help."
    if status == STATUS_OVER:
        return f"You're £{-left:,.2f} over your {category.lower()} budget.{move}"
    per_day = max(left, 0) / max(days_left, 1)
    return (f"Slow down: about £{per_day:,.2f} a day keeps {category.lower()} on budget "
            f"for the next {days_left} days.{move}")


def evaluate(payment: dict, payments: list[dict], budgets: dict[str, float],
             categories: list[str], today: date) -> dict:
    """Instant evaluation shown after one payment is added."""
    day, days, share = month_progress(today)
    totals = category_totals(payments, categories)
    cat = payment["category"]
    if cat == "Income":
        return {"category": cat, "status": "Income", "used_pct": None, "left": None,
                "forecast": None, "days_left": days - day,
                "tip": f"£{payment['amount']:,.2f} received. Consider saving part of it."}
    spent, budget = totals[cat], budgets.get(cat, 0.0)
    status = status_for(spent, budget, share)
    left = budget - spent
    fc = forecast(spent, day, days)
    return {
        "category": cat,
        "status": status,
        "used_pct": round(100 * spent / budget, 1) if budget else None,
        "spent": round(spent, 2),
        "budget": budget,
        "left": round(left, 2),
        "forecast": round(fc, 2),
        "forecast_over": round(fc - budget, 2),
        "days_left": days - day,
        "tip": tip_for(cat, status, left, days - day, totals, budgets, share),
    }


def summary(payments: list[dict], budgets: dict[str, float], categories: list[str],
            today: date) -> dict:
    """Everything the dashboard needs, recomputed after every payment."""
    day, days, share = month_progress(today)
    totals = category_totals(payments, categories)
    spend_cats = [c for c in categories if c != "Income"]
    total_budget = sum(budgets.get(c, 0.0) for c in spend_cats)
    spent = sum(totals.values())
    left = total_budget - spent
    days_left = days - day
    income = sum(p["amount"] for p in payments if p["category"] == "Income")
    bars = []
    for c in spend_cats:
        b = budgets.get(c, 0.0)
        bars.append({"category": c, "spent": round(totals[c], 2), "budget": b,
                     "used_pct": round(100 * totals[c] / b, 1) if b else 0.0,
                     "status": status_for(totals[c], b, share)})
    split = [{"category": c, "amount": round(totals[c], 2),
              "share": round(100 * totals[c] / spent, 1) if spent else 0.0}
             for c in spend_cats if totals[c] > 0]
    split.sort(key=lambda s: -s["amount"])
    return {
        "today": today.isoformat(),
        "day": day, "days_in_month": days, "month_pct": round(100 * share, 1),
        "days_left": days_left,
        "total_budget": round(total_budget, 2),
        "spent": round(spent, 2),
        "spent_pct": round(100 * spent / total_budget, 1) if total_budget else 0.0,
        "left": round(left, 2),
        "income": round(income, 2),
        # Today's allowance: what is left, spread over today and the remaining days.
        "safe_today": round(max(left, 0) / (days_left + 1), 2),
        "budgets": bars,
        "split": split,
    }
