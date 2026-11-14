"""
commission_weekly.py
The Monday close-out of WelthWest's weekly commission.

Every Monday from 06:00 IST (HUB only), for the week that just finished:

  1. every client's invoices are brought up to date (`commission.sync`), so
     last week's invoice exists without anyone having to open a tab;
  2. ONE summary email goes to the admin: per client, the week's profit,
     trades, rate and commission, plus what is still outstanding.

It runs once per week. A week is recorded as done only after the admin email
was actually delivered, so a mail outage just means it tries again on the next
check (every 30 minutes) — never twice once it has gone. If the server was
down on Monday it catches up later in the week.

Clients are NOT emailed automatically. The admin sends a client their report
with the "Email report" button (`send_client_report`), which also stamps the
invoice so the panel shows it was sent.

READ-ONLY toward trading, exactly like commission.py: no engine, strategy,
broker or market-data import. No strategy name, signal reason or parameter is
ever put in an email — only money, dates and trade counts.

COMMISSION_WEEKLY_ENABLED=false turns the scheduler off (tests do).
"""
from __future__ import annotations

import os
import threading
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Optional

import commission
import commission_notify
import config
import config_store
import mailer
import user_manager

_DONE_KEY = "commission_weekly_reports"
#: Monday, from this hour IST, the finished week is closed out.
RUN_HOUR_IST = 6
_CHECK_SECONDS = 30 * 60

_run_lock = threading.Lock()
_thread: Optional[threading.Thread] = None
_last: dict[str, Any] = {}


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _money(n: float) -> str:
    return commission_notify._money(n)


def last_finished_week(today: date) -> str:
    """Monday of the most recent COMPLETE Monday-Sunday week."""
    return (commission.week_start(today) - timedelta(days=7)).isoformat()


def is_due(now: datetime) -> bool:
    """True once this week's close-out may run: any time after Monday 06:00
    IST (so a server that was down on Monday still catches up)."""
    return now.weekday() > 0 or now.hour >= RUN_HOUR_IST


def _done() -> dict:
    data = config_store.load(_DONE_KEY) or {}
    return data if isinstance(data, dict) else {}


def _mark_done(week: str, info: dict) -> None:
    data = _done()
    data[week] = info
    # Keep the record small: the last ~year of weeks.
    for old in sorted(data)[:-60]:
        data.pop(old, None)
    config_store.save(_DONE_KEY, data)


# --------------------------------------------------------------------------- #
#  Building the week
# --------------------------------------------------------------------------- #
def collect(week: str) -> list[dict]:
    """Sync every client and return one row per client billed for `week`
    (clients with no commission rate and no invoice for it are left out)."""
    ledger = commission._Ledger()
    rows = []
    for user in user_manager.list_users(role="client"):
        name = user["username"]
        try:
            invoices = commission.sync(name, ledger)
        except Exception as exc:                 # one bad client never stops the rest
            print(f"[commission-weekly] sync failed for {name}: {exc}")
            continue
        inv = next((i for i in invoices if i.get("week_start") == week), None)
        if inv is None:
            continue
        rows.append({
            "username": name,
            "display_name": user.get("display_name") or name,
            "invoice": inv,
            "outstanding": round(sum(i["amount"] for i in invoices
                                     if i.get("status") == commission.DUE), 2),
        })
    return sorted(rows, key=lambda r: r["display_name"].lower())


def admin_summary(week: str, rows: list[dict]) -> tuple[str, str]:
    brand = commission_notify._brand()
    week_txt = commission_notify._week(
        {"week_start": week,
         "week_end": (date.fromisoformat(week) + timedelta(days=6)).isoformat()})
    total = round(sum(r["invoice"]["amount"] for r in rows), 2)
    outstanding = round(sum(r["outstanding"] for r in rows), 2)
    subject = (f"{brand} weekly commission: {_money(total)} for {week_txt}"
               f" ({len(rows)} client{'s' if len(rows) != 1 else ''})")
    lines = [
        f"Weekly commission report — {week_txt}",
        f"Book charged: {commission.settings()['environment']}",
        "",
    ]
    if not rows:
        lines.append("No client had a commission rate for this week.")
    for r in rows:
        inv = r["invoice"]
        status = _status_label(inv)
        lines += [
            f"* {r['display_name']} ({r['username']})",
            f"    Profit:      {_money(inv.get('profit', 0))} "
            f"({inv.get('trades', 0)} trades)",
            f"    Rate:        {inv.get('pct', 0):g}%",
            f"    Commission:  {_money(inv.get('amount', 0))}  [{status}]",
            f"    Outstanding (all weeks): {_money(r['outstanding'])}",
            "",
        ]
    lines += [
        f"Total commission this week:  {_money(total)}",
        f"Total outstanding:           {_money(outstanding)}",
        "",
        "Send each client their report from the admin Commission tab "
        "(Invoices -> Email report).",
    ]
    return subject, "\n".join(lines) + "\n"


def _status_label(inv: dict) -> str:
    return {commission.DUE: "due", commission.NIL: "nothing owed",
            commission.PAID: "marked paid", commission.VERIFIED: "received"
            }.get(inv.get("status", ""), inv.get("status", ""))


def run_week(week: Optional[str] = None, force: bool = False) -> dict:
    """Close out one week (default: the last finished one) and email the admin.

    Idempotent: a week already reported returns {"skipped": True} unless
    `force` (the admin's "Send now" button). Never raises."""
    with _run_lock:
        week = week or last_finished_week(config.now_ist().date())
        if not force and week in _done():
            return {"week": week, "skipped": True}
        try:
            rows = collect(week)
        except Exception as exc:
            print(f"[commission-weekly] collect failed for {week}: {exc}")
            return {"week": week, "ok": False, "error": "Could not build the report."}
        subject, body = admin_summary(week, rows)
        recipients = commission_notify.admin_recipients()
        if not mailer.is_configured():
            return {"week": week, "ok": False, "clients": len(rows),
                    "error": mailer.status_detail()}
        if not recipients:
            return {"week": week, "ok": False, "clients": len(rows),
                    "error": "No admin email address to send to."}
        sent, errors = 0, []
        for addr in recipients:
            ok, err = mailer.send(addr, subject, body)
            sent += int(ok)
            if not ok:
                errors.append(err)
        if sent:
            _mark_done(week, {"sent_at": _now_utc(), "clients": len(rows),
                              "total": round(sum(r["invoice"]["amount"]
                                                 for r in rows), 2)})
        result = {"week": week, "ok": bool(sent), "clients": len(rows),
                  "sent_to": sent, "error": "; ".join(errors) if not sent else ""}
        _last.update(result, at=_now_utc())
        return result


# --------------------------------------------------------------------------- #
#  One client's report — sent by the admin from the panel
# --------------------------------------------------------------------------- #
def client_report(inv: dict, display_name: str) -> tuple[str, str]:
    brand = commission_notify._brand()
    cfg = commission.settings()
    week_txt = commission_notify._week(inv)
    amount = float(inv.get("amount", 0))
    subject = (f"Your weekly report from {brand} — {week_txt}"
               + (f" · commission {_money(amount)}" if amount > 0 else ""))
    lines = [
        f"Hello {display_name or inv['username']},",
        "",
        f"Here is your weekly trading report from {brand}.",
        "",
        f"    Week:              {week_txt}",
        f"    Trades closed:     {inv.get('trades', 0)}",
        f"    Profit that week:  {_money(inv.get('profit', 0))}",
        f"    Commission rate:   {inv.get('pct', 0):g}%",
        f"    Commission due:    {_money(amount)}",
        "",
    ]
    status = inv.get("status")
    if status == commission.DUE:
        lines += [
            f"Please pay {_money(amount)} to {brand} by UPI:",
            f"    UPI ID:  {cfg['upi_id']}",
            f"    Payee:   {cfg['payee_name']}",
            "",
            "The Commission tab of your dashboard shows a QR code with the "
            "amount already filled in. After paying, press 'I have paid' there "
            "and add the UPI reference.",
        ]
    elif status in (commission.PAID, commission.VERIFIED):
        lines.append("This week's commission has already been paid — thank you.")
    else:
        lines.append("No commission is owed for this week. A week without "
                     "profit is not carried forward.")
    lines += ["", "Profit is the bot's own trade log for the week, before "
              "brokerage and taxes.", "", f"- {brand}"]
    return subject, "\n".join(lines) + "\n"


def send_client_report(username: str, week: str) -> dict:
    """Email one client their report for `week`. Raises ValueError with a
    message the admin can act on; returns the stamped invoice."""
    user = user_manager.get_user(username)
    if user is None or user.get("role") != "client":
        raise KeyError(username)
    inv = next((i for i in commission.sync(username)
                if i.get("week_start") == week), None)
    if inv is None:
        raise ValueError("No invoice for that week.")
    email = mailer.normalise(user.get("email", ""))
    if not email or not mailer.looks_valid(email):
        raise ValueError(f"{username} has no email address on their account.")
    if not mailer.is_configured():
        raise ValueError(mailer.status_detail())
    ok, err = mailer.send(email, *client_report(
        inv, user.get("display_name") or ""))
    if not ok:
        raise ValueError(err or "Could not send the email.")
    stamped = commission._patch(
        username, week, {"report_emailed_at": _now_utc()},
        only_if=(commission.DUE, commission.NIL, commission.PAID,
                 commission.VERIFIED))
    return stamped or inv


# --------------------------------------------------------------------------- #
#  Scheduler
# --------------------------------------------------------------------------- #
def enabled() -> bool:
    return os.getenv("COMMISSION_WEEKLY_ENABLED", "true").strip().lower() not in (
        "0", "false", "no", "off")


def status() -> dict:
    done = _done()
    latest = max(done) if done else ""
    return {"enabled": enabled(), "last_reported_week": latest,
            "last_reported": done.get(latest, {}), "last_attempt": dict(_last)}


def start_background() -> None:
    """Check every 30 minutes; close out the finished week once it's due.
    Hub only — the caller decides. Idempotent."""
    global _thread
    if not enabled() or (_thread is not None and _thread.is_alive()):
        return

    def _loop():
        while True:
            try:
                now = config.now_ist()
                if is_due(now):
                    week = last_finished_week(now.date())
                    if week not in _done():
                        res = run_week(week)
                        if not res.get("ok") and not res.get("skipped"):
                            print(f"[commission-weekly] {week}: {res.get('error')}")
            except Exception as exc:          # pragma: no cover - defensive
                print(f"[commission-weekly] check failed: {exc}")
            time.sleep(_CHECK_SECONDS)

    _thread = threading.Thread(target=_loop, daemon=True, name="commission-weekly")
    _thread.start()
