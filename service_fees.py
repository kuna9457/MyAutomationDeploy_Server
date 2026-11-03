"""
service_fees.py
WelthWest's MONTHLY fixed charges — server cost + maintenance — billed per
client from the start date the admin gives them. Lives beside the weekly
profit share (commission.py) and is shown in the same Commission section, with
the same UPI QR / mark-paid / verify flow, but it is a separate ledger:

    server fee + maintenance fee  =  one invoice per monthly period

Rules, all deliberate:

  * BILLED IN ADVANCE. A period runs from the start date's day-of-month to the
    day before it next month (31 Jan -> 28 Feb -> 31 Mar: a short month clamps
    the day, and the anchor is never lost). The invoice appears ON the first
    day of its period, so a client starting on the 15th is asked on the 15th
    and again on every 15th after.
  * FIXED, NOT LEDGER-DERIVED. The two fees are frozen onto an invoice when it
    is created. Changing a client's fees affects periods not yet invoiced only;
    an issued invoice — paid or not — never changes.
  * Both fees 0 = plan off: no new invoices, existing ones untouched.
  * The START DATE is the billing anchor. It can be moved only while none of
    the client's monthly invoices has been paid; moving it drops the unpaid
    ones on the old anchor and re-issues from the new one, so two anchors can
    never produce overlapping periods.
  * Nobody's money moves here: "paid" is the client's word, "verified" the
    admin's, exactly as for commission.

READ-ONLY toward trading: no engine, strategy, broker or market-data import.
"""
from __future__ import annotations

import calendar
import json
import os
import re
import threading
from datetime import date, timedelta
from typing import Any, Optional

import commission
import config
import mongo_client
import user_manager

COLLECTION = "service_invoices"
_LOCAL_PATH = os.path.join(config.LOCAL_DB_DIR, f"{COLLECTION}.json")

DUE, PAID, VERIFIED = commission.DUE, commission.PAID, commission.VERIFIED
MAX_FEE = 10_000_000.0
#: A start date far in the past would back-bill; never create more than this
#: many periods in one sync (two years).
MAX_PERIODS = 24

_lock = threading.Lock()


def _today() -> date:
    return config.now_ist().date()


def _parse_day(value: Any) -> Optional[date]:
    try:
        return date.fromisoformat(str(value or "")[:10])
    except ValueError:
        return None


# --------------------------------------------------------------------------- #
#  Calendar
# --------------------------------------------------------------------------- #
def add_months(anchor: date, n: int) -> date:
    """`anchor` moved n months on, keeping its day-of-month where the month
    has it and clamping to the month's last day where it doesn't."""
    month0 = anchor.month - 1 + n
    year, month = anchor.year + month0 // 12, month0 % 12 + 1
    return date(year, month, min(anchor.day, calendar.monthrange(year, month)[1]))


def period(anchor: date, n: int) -> tuple[date, date]:
    """(first day, last day) of the n-th billing period (0-based)."""
    return add_months(anchor, n), add_months(anchor, n + 1) - timedelta(days=1)


# --------------------------------------------------------------------------- #
#  Plan (on the user record)
# --------------------------------------------------------------------------- #
def _fee(value: Any) -> float:
    try:
        v = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return round(max(v, 0.0), 2) if v == v else 0.0


def plan(user: dict) -> dict:
    server, maint = _fee(user.get("service_server_fee")), _fee(
        user.get("service_maintenance_fee"))
    start = _parse_day(user.get("service_from"))
    return {"server_fee": server, "maintenance_fee": maint,
            "monthly_total": round(server + maint, 2),
            "start_date": start.isoformat() if start else ""}


def set_plan(username: str, server_fee: float, maintenance_fee: float,
             start_date: str = "") -> dict:
    """Set a client's monthly fees and billing start. Blank start = keep the
    existing one, or today if the plan is being switched on."""
    user = commission._client(username)
    server_fee, maintenance_fee = float(server_fee), float(maintenance_fee)
    for name, v in (("Server fee", server_fee),
                    ("Maintenance fee", maintenance_fee)):
        if not 0.0 <= v <= MAX_FEE:
            raise ValueError(f"{name} must be between 0 and {MAX_FEE:,.0f}.")
    old = plan(user)
    # Issue any period that has already begun at the OLD fees before they
    # change, so a new price never reprices a month already under way.
    sync(username)
    if start_date:
        start = _parse_day(start_date)
        if start is None:
            raise ValueError("Start date must be a date (YYYY-MM-DD).")
        new_start = start.isoformat()
        if old["start_date"] and new_start != old["start_date"]:
            issued = _load(username)
            if any(i.get("status") != DUE for i in issued):
                raise ValueError(
                    "This client has already paid a monthly invoice from "
                    f"{old['start_date']}; the start date can't be moved now.")
            # Only unpaid invoices on the old anchor: drop them, the new
            # anchor re-issues its own below.
            _delete(username, [i["period_start"] for i in issued])
    elif server_fee + maintenance_fee > 0 and not old["start_date"]:
        new_start = _today().isoformat()
    else:
        new_start = old["start_date"]
    user_manager.set_service_plan(user["user_id"], round(server_fee, 2),
                                  round(maintenance_fee, 2), new_start)
    out = plan({"service_server_fee": server_fee,
                "service_maintenance_fee": maintenance_fee,
                "service_from": new_start})
    sync(username)            # a start of today issues month 1 immediately
    return {"username": username, **out}


# --------------------------------------------------------------------------- #
#  Storage — one document per invoice, same fallback as commission
# --------------------------------------------------------------------------- #
def _col() -> Optional[Any]:
    db = mongo_client.get_db()
    return None if db is None else db[COLLECTION]


def _read_local() -> dict:
    try:
        with open(_LOCAL_PATH, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _write_local(data: dict) -> None:
    os.makedirs(os.path.dirname(_LOCAL_PATH), exist_ok=True)
    with open(_LOCAL_PATH, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2)


def _invoice_id(username: str, start: str) -> str:
    return f"{username}:svc:{start}"


def _load(username: Optional[str] = None) -> list[dict]:
    col = _col()
    if col is not None:
        rows = list(col.find({"username": username} if username else {},
                             {"_id": 0}))
    else:
        with _lock:
            rows = [r for r in _read_local().values()
                    if username is None or r.get("username") == username]
    return sorted(rows, key=lambda r: r.get("period_start", ""), reverse=True)


def _create(doc: dict) -> None:
    col = _col()
    if col is not None:
        col.update_one({"_id": doc["invoice_id"]}, {"$setOnInsert": doc},
                       upsert=True)
        return
    with _lock:
        data = _read_local()
        if doc["invoice_id"] not in data:
            data[doc["invoice_id"]] = doc
            _write_local(data)


def _patch(username: str, start: str, patch: dict,
           only_if: tuple[str, ...]) -> Optional[dict]:
    key = _invoice_id(username, start)
    col = _col()
    if col is not None:
        res = col.update_one({"_id": key, "status": {"$in": list(only_if)}},
                             {"$set": patch})
        if not res.matched_count:
            return None
        return col.find_one({"_id": key}, {"_id": 0})
    with _lock:
        data = _read_local()
        row = data.get(key)
        if row is None or row.get("status") not in only_if:
            return None
        row.update(patch)
        _write_local(data)
        return dict(row)


# --------------------------------------------------------------------------- #
#  Invoices
# --------------------------------------------------------------------------- #
def sync(username: str) -> list[dict]:
    """Issue an invoice for every period that has BEGUN and has none. Fixed
    amounts, so nothing already issued is ever recomputed. Idempotent."""
    user = user_manager.get_user(username) or {}
    p = plan(user)
    start = _parse_day(p["start_date"])
    if start is None or p["monthly_total"] <= 0:
        return _load(username)
    today = _today()
    have = {i["period_start"] for i in _load(username)}
    n = 0
    # Only the most recent MAX_PERIODS that have begun.
    while add_months(start, n + MAX_PERIODS) <= today:
        n += 1
    while True:
        first, last = period(start, n)
        if first > today:
            break
        key = first.isoformat()
        if key not in have:
            _create({
                "invoice_id": _invoice_id(username, key),
                "kind": "service",
                "username": username,
                "period_start": key,
                "period_end": last.isoformat(),
                "server_fee": p["server_fee"],
                "maintenance_fee": p["maintenance_fee"],
                "amount": p["monthly_total"],
                "status": DUE,
                "created_at": commission._now(),
                "paid_at": "", "paid_ref": "", "verified_at": "",
            })
        n += 1
    return _load(username)


def mark_paid(username: str, period_start: str, reference: str = "") -> dict:
    ref = re.sub(r"[^A-Za-z0-9 \-_/]", "", reference or "").strip()[:40]
    row = _patch(username, period_start, {"status": PAID,
                                          "paid_at": commission._now(),
                                          "paid_ref": ref}, only_if=(DUE,))
    if row is None:
        raise ValueError("That invoice isn't awaiting payment.")
    return row


def admin_set_status(username: str, period_start: str, status: str) -> dict:
    if status == VERIFIED:
        row = _patch(username, period_start,
                     {"status": VERIFIED, "verified_at": commission._now()},
                     only_if=(DUE, PAID))
    elif status == DUE:
        row = _patch(username, period_start,
                     {"status": DUE, "paid_at": "", "paid_ref": "",
                      "verified_at": ""}, only_if=(PAID, VERIFIED))
    else:
        raise ValueError("status must be 'verified' or 'due'.")
    if row is None:
        raise ValueError("That invoice can't be moved to that status.")
    return row


def _delete(username: str, starts: list[str]) -> None:
    """Remove specific UNPAID invoices (start-date move only)."""
    keys = [_invoice_id(username, s) for s in starts]
    if not keys:
        return
    col = _col()
    if col is not None:
        col.delete_many({"_id": {"$in": keys}, "status": DUE})
        return
    with _lock:
        data = _read_local()
        for k in keys:
            if data.get(k, {}).get("status") == DUE:
                data.pop(k)
        _write_local(data)


def delete_client_invoices(username: str) -> int:
    if not username:
        return 0
    col = _col()
    if col is not None:
        return int(col.delete_many({"username": username}).deleted_count)
    with _lock:
        data = _read_local()
        keep = {k: v for k, v in data.items() if v.get("username") != username}
        _write_local(keep)
        return len(data) - len(keep)


# --------------------------------------------------------------------------- #
#  Views
# --------------------------------------------------------------------------- #
def _with_link(inv: dict, cfg: dict) -> dict:
    out = dict(inv)
    out["upi_uri"] = (commission.upi_uri(
        cfg["upi_id"], cfg["payee_name"], inv["amount"],
        f"{cfg['payee_name']} {inv['username']} svc {inv['period_start']}")
        if inv.get("status") == DUE else "")
    return out


def statement(username: str, user: dict, cfg: dict) -> dict:
    """One client's monthly-charges block: plan, next billing date, invoices."""
    p = plan(user)
    invoices = [_with_link(i, cfg) for i in sync(username)]
    start = _parse_day(p["start_date"])
    next_bill = ""
    if start is not None and p["monthly_total"] > 0:
        today, n = _today(), 0
        while add_months(start, n) <= today:
            n += 1
        next_bill = add_months(start, n).isoformat()
    return {
        **p,
        "next_bill_date": next_bill,
        "total_due": round(sum(i["amount"] for i in invoices
                               if i["status"] == DUE), 2),
        "total_paid": round(sum(i["amount"] for i in invoices
                                if i["status"] in (PAID, VERIFIED)), 2),
        "total_unverified": round(sum(i["amount"] for i in invoices
                                      if i["status"] == PAID), 2),
        "invoices": invoices,
    }
