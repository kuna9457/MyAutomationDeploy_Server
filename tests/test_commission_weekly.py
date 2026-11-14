"""Monday close-out of the weekly commission, and the admin-only daily loss cap.

Pinned here:
  * the job creates last week's invoices for every client and emails the ADMIN
    one summary — once per week, and not marked done when mail failed;
  * a client's report is sent only on request, to that client, and stamps the
    invoice; no strategy wording appears in any email;
  * a client can't change their own max-loss-per-day through the API, while the
    admin can, and the client's other limits survive the admin's change.
"""
from __future__ import annotations

import json
from datetime import date, datetime

import pandas as pd
import pytest

import commission
import commission_weekly
import config
import config_store
import mailer
import mongo_client
import risk_manager
import service_fees
import user_manager
from api.auth import CurrentUser
from api.routers import risk as risk_router
from api.schemas import RiskLimitsRequest

TODAY = date(2026, 10, 12)                 # a Monday
LAST = "2026-10-05"                        # Mon 5 Oct - Sun 11 Oct


def _trade(user, day, pnl):
    return {"trade_id": f"{user}-{day}-{pnl}", "timestamp": f"{day}T05:00:00",
            "user_id": user, "status": "CLOSED", "realized_pnl": pnl,
            "strategy": "secret_edge", "entry_reason": "Hammer + Engulfing"}


@pytest.fixture
def world(monkeypatch, tmp_path):
    store: dict = {}
    monkeypatch.setattr(config_store, "load",
                        lambda name, default=None: json.loads(
                            json.dumps(store.get(name, default))))
    monkeypatch.setattr(config_store, "save",
                        lambda name, data: store.__setitem__(name, data))
    monkeypatch.setattr(mongo_client, "get_db", lambda: None)
    monkeypatch.setattr(commission, "_LOCAL_PATH", str(tmp_path / "inv.json"))
    monkeypatch.setattr(service_fees, "_LOCAL_PATH", str(tmp_path / "svc.json"))
    monkeypatch.setattr(commission, "_today", lambda: TODAY)
    monkeypatch.setattr(commission, "_ledger_is_shared", lambda: True)
    monkeypatch.setattr(config, "now_ist",
                        lambda: datetime(2026, 10, 12, 7, 0, tzinfo=config.IST))

    users = {
        "c1": {"user_id": "id-c1", "username": "c1", "role": "client",
               "display_name": "Asha", "email": "asha@example.com",
               "commission_pct": 20.0, "commission_from": "2026-09-28"},
        "c2": {"user_id": "id-c2", "username": "c2", "role": "client",
               "display_name": "Ravi", "email": "",
               "commission_pct": 10.0, "commission_from": "2026-09-28"},
        "c3": {"user_id": "id-c3", "username": "c3", "role": "client",
               "display_name": "NoRate", "email": "n@example.com"},
        "boss": {"user_id": "id-a", "username": "boss", "role": "admin",
                 "email": "boss@example.com"},
    }
    monkeypatch.setattr(user_manager, "get_user", lambda n: users.get(n))
    monkeypatch.setattr(user_manager, "list_users",
                        lambda role=None: [u for u in users.values()
                                           if role is None or u["role"] == role])
    monkeypatch.delenv("COMMISSION_ADMIN_EMAIL", raising=False)

    trades = {"Live": [_trade("c1", "2026-10-06", 700.0),
                       _trade("c1", "2026-10-09", 300.0),
                       _trade("c2", "2026-10-07", -400.0)],
              "Paper": []}
    monkeypatch.setattr(commission, "_read_trades",
                        lambda env: pd.DataFrame(trades[env]))

    sent: list[tuple[str, str, str]] = []
    state = {"ok": True}
    monkeypatch.setattr(mailer, "is_configured", lambda: True)
    monkeypatch.setattr(mailer, "send", lambda to, s, b: (
        sent.append((to, s, b)) or (state["ok"], "" if state["ok"] else "down")))
    return users, sent, state, store


def test_monday_run_creates_invoices_and_emails_admin_once(world):
    _, sent, _, _ = world
    res = commission_weekly.run_week()
    assert res["ok"] and res["week"] == LAST and res["clients"] == 2

    # Invoices exist without anyone opening the Commission tab.
    c1 = next(i for i in commission._load("c1") if i["week_start"] == LAST)
    assert (c1["profit"], c1["amount"], c1["status"]) == (1000.0, 200.0, "due")
    c2 = next(i for i in commission._load("c2") if i["week_start"] == LAST)
    assert c2["status"] == "nil"

    assert [to for to, _, _ in sent] == ["boss@example.com"]
    _, subject, body = sent[0]
    assert "Rs 200.00" in subject
    assert "Asha (c1)" in body and "Ravi (c2)" in body and "NoRate" not in body
    assert "secret_edge" not in body and "Hammer" not in body

    # Second run the same week: nothing re-sent.
    assert commission_weekly.run_week()["skipped"] is True
    assert len(sent) == 1


def test_a_failed_admin_email_is_retried_not_marked_done(world):
    _, sent, state, _ = world
    state["ok"] = False
    assert commission_weekly.run_week()["ok"] is False
    state["ok"] = True
    assert commission_weekly.run_week()["ok"] is True
    assert len(sent) == 2


def test_clients_are_not_emailed_by_the_weekly_job(world):
    _, sent, _, _ = world
    commission_weekly.run_week()
    assert all(to == "boss@example.com" for to, _, _ in sent)


def test_due_only_from_monday_six_am(world):
    assert not commission_weekly.is_due(datetime(2026, 10, 12, 5, 59))
    assert commission_weekly.is_due(datetime(2026, 10, 12, 6, 0))
    assert commission_weekly.is_due(datetime(2026, 10, 14, 1, 0))   # catch-up


def test_client_report_goes_to_that_client_and_stamps_invoice(world):
    _, sent, _, _ = world
    inv = commission_weekly.send_client_report("c1", LAST)
    assert inv["report_emailed_at"]
    to, subject, body = sent[-1]
    assert to == "asha@example.com"
    assert "Rs 200.00" in subject and "9458603249@ybl" in body
    assert "secret_edge" not in body and "Hammer" not in body
    # The stamp survives a later re-derive of the unpaid invoice.
    again = next(i for i in commission.sync("c1") if i["week_start"] == LAST)
    assert again["report_emailed_at"] == inv["report_emailed_at"]


def test_client_report_refuses_without_an_email(world):
    with pytest.raises(ValueError, match="no email"):
        commission_weekly.send_client_report("c2", LAST)
    with pytest.raises(ValueError, match="No invoice"):
        commission_weekly.send_client_report("c1", "2026-10-12")


# --------------------------------------------------------------------------- #
#  Max loss per day is the admin's
# --------------------------------------------------------------------------- #
def _client():
    return CurrentUser(user_id="id-c1", username="c1", role="client")


def _admin():
    return CurrentUser(user_id="id-a", username="boss", role="admin")


@pytest.fixture
def limits(world):
    risk_manager._limits_cache.clear()
    risk_manager._loaded_at.clear()
    yield
    risk_manager._limits_cache.clear()
    risk_manager._loaded_at.clear()


def test_client_cannot_change_their_daily_loss(limits):
    risk_router.set_client_daily_loss(
        "c1", risk_router.DailyLossRequest(max_daily_loss_cash=2000,
                                           max_daily_loss_pct=3), _admin())
    out = risk_router.set_limits(
        RiskLimitsRequest(max_daily_loss_cash=0, max_daily_loss_pct=0,
                          max_trades_per_day=5), _client())
    assert out["max_daily_loss_cash"] == 2000
    assert out["max_daily_loss_pct"] == 3
    assert out["max_trades_per_day"] == 5        # their own field still saves


def test_admin_change_keeps_clients_own_limits(limits):
    risk_router.set_limits(RiskLimitsRequest(max_trades_per_day=4,
                                             max_qty_per_trade=10), _client())
    out = risk_router.set_client_daily_loss(
        "c1", risk_router.DailyLossRequest(max_daily_loss_cash=1500), _admin())
    assert (out["max_daily_loss_cash"], out["max_trades_per_day"],
            out["max_qty_per_trade"]) == (1500, 4, 10)


def test_admin_daily_loss_reaches_another_process_with_a_stale_cache(limits):
    """The client's own server holds a cached copy; the admin writes on the
    hub. A save from the client must not put the old cap back."""
    risk_router.set_limits(RiskLimitsRequest(max_trades_per_day=4), _client())
    assert risk_manager.get_limits("c1").max_daily_loss_cash == 0   # cached
    # Hub writes straight to the shared store (a different process's cache).
    by_user = config_store.load(risk_manager._KEY)
    by_user["c1"]["max_daily_loss_cash"] = 900.0
    config_store.save(risk_manager._KEY, by_user)
    out = risk_router.set_limits(RiskLimitsRequest(max_trades_per_day=6),
                                 _client())
    assert out["max_daily_loss_cash"] == 900.0
