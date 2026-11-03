"""Monthly server + maintenance charges (service_fees.py): billed in advance
from each client's start date, fixed amounts frozen per invoice, shown and
paid inside the Commission section.

Pinned here: the calendar (anchor day kept, short months clamped), that a
period is invoiced on its first day and not before, that a fee change never
reprices an issued invoice, that the start date can't move once something is
paid, the pay/verify flow, and that one client cannot touch another's.
"""
from __future__ import annotations

import json
from datetime import date

import pandas as pd
import pytest

import commission
import commission_notify
import config_store
import mongo_client
import service_fees
import user_manager
from service_fees import add_months


class Clock:
    today = date(2026, 11, 15)


@pytest.fixture
def world(monkeypatch, tmp_path):
    store: dict = {}
    monkeypatch.setattr(config_store, "load",
                        lambda name, default=None: json.loads(
                            json.dumps(store.get(name, dict(default or {})))))
    monkeypatch.setattr(config_store, "save",
                        lambda name, data: store.__setitem__(name, data))
    monkeypatch.setattr(mongo_client, "get_db", lambda: None)
    monkeypatch.setattr(commission, "_LOCAL_PATH", str(tmp_path / "c.json"))
    monkeypatch.setattr(service_fees, "_LOCAL_PATH", str(tmp_path / "s.json"))
    clock = Clock()
    monkeypatch.setattr(service_fees, "_today", lambda: clock.today)
    monkeypatch.setattr(commission, "_today", lambda: clock.today)
    monkeypatch.setattr(commission, "_ledger_is_shared", lambda: True)
    monkeypatch.setattr(commission, "_read_trades", lambda env: pd.DataFrame())

    users = {n: {"user_id": f"id-{n}", "username": n, "role": "client",
                 "display_name": n.upper(), "status": "active"}
             for n in ("c1", "c2")}
    monkeypatch.setattr(user_manager, "get_user", lambda n: users.get(n))
    monkeypatch.setattr(user_manager, "list_users",
                        lambda role=None: list(users.values()))

    def set_plan(user_id, server, maint, start):
        user = next(u for u in users.values() if u["user_id"] == user_id)
        user.update(service_server_fee=server, service_maintenance_fee=maint,
                    service_from=start)
        return user
    monkeypatch.setattr(user_manager, "set_service_plan", set_plan)
    return clock, users


# -- calendar ----------------------------------------------------------------- #
def test_the_anchor_day_survives_a_short_month():
    jan31 = date(2026, 1, 31)
    assert add_months(jan31, 1) == date(2026, 2, 28)
    assert add_months(jan31, 2) == date(2026, 3, 31)
    assert add_months(date(2026, 11, 15), 2) == date(2027, 1, 15)
    assert service_fees.period(date(2026, 10, 15), 0) == (
        date(2026, 10, 15), date(2026, 11, 14))


# -- billing ------------------------------------------------------------------ #
def test_a_plan_starting_today_asks_for_month_one_immediately(world):
    service_fees.set_plan("c1", 1500, 500)
    view = commission.client_view("c1")["service"]
    assert view["start_date"] == "2026-11-15"
    assert view["monthly_total"] == 2000.0
    assert view["next_bill_date"] == "2026-12-15"
    [inv] = view["invoices"]
    assert (inv["period_start"], inv["period_end"]) == ("2026-11-15", "2026-12-14")
    assert (inv["server_fee"], inv["maintenance_fee"], inv["amount"]) == (
        1500.0, 500.0, 2000.0)
    assert inv["status"] == service_fees.DUE
    assert inv["upi_uri"].startswith("upi://pay?pa=9458603249@ybl&")
    assert "am=2000.00" in inv["upi_uri"]
    assert view["total_due"] == 2000.0


def test_each_month_is_invoiced_on_its_anniversary_not_before(world):
    clock, _ = world
    service_fees.set_plan("c1", 1000, 0, "2026-11-15")
    clock.today = date(2026, 12, 14)
    assert len(service_fees.sync("c1")) == 1
    clock.today = date(2026, 12, 15)
    assert [i["period_start"] for i in service_fees.sync("c1")] == [
        "2026-12-15", "2026-11-15"]
    # Idempotent.
    assert len(service_fees.sync("c1")) == 2


def test_a_past_start_date_bills_each_month_since(world):
    service_fees.set_plan("c1", 1000, 200, "2026-09-01")
    starts = [i["period_start"] for i in service_fees.sync("c1")]
    assert starts == ["2026-11-01", "2026-10-01", "2026-09-01"]


def test_a_future_start_date_bills_nothing_yet(world):
    service_fees.set_plan("c1", 1000, 200, "2026-12-01")
    view = commission.client_view("c1")["service"]
    assert view["invoices"] == []
    assert view["next_bill_date"] == "2026-12-01"


def test_a_fee_change_never_reprices_an_issued_invoice(world):
    clock, _ = world
    service_fees.set_plan("c1", 1000, 0, "2026-11-15")
    service_fees.set_plan("c1", 3000, 500)          # start kept
    clock.today = date(2026, 12, 15)
    nov, dec = sorted(service_fees.sync("c1"), key=lambda i: i["period_start"])
    assert nov["amount"] == 1000.0
    assert dec["amount"] == 3500.0


def test_zero_fees_switch_the_plan_off_without_touching_history(world):
    clock, _ = world
    service_fees.set_plan("c1", 1000, 0, "2026-11-15")
    service_fees.set_plan("c1", 0, 0)
    clock.today = date(2027, 1, 20)
    [inv] = service_fees.sync("c1")
    assert inv["period_start"] == "2026-11-15" and inv["amount"] == 1000.0
    assert commission.client_view("c1")["service"]["next_bill_date"] == ""


def test_no_plan_no_invoices(world):
    view = commission.client_view("c2")["service"]
    assert view["invoices"] == [] and view["monthly_total"] == 0.0


# -- start date ----------------------------------------------------------------- #
def test_moving_the_start_reissues_unpaid_invoices_on_the_new_anchor(world):
    service_fees.set_plan("c1", 1000, 0, "2026-11-01")
    service_fees.set_plan("c1", 1000, 0, "2026-11-10")
    assert [i["period_start"] for i in service_fees.sync("c1")] == ["2026-11-10"]


def test_the_start_cannot_move_once_something_is_paid(world):
    service_fees.set_plan("c1", 1000, 0, "2026-11-01")
    service_fees.mark_paid("c1", "2026-11-01")
    with pytest.raises(ValueError, match="can't be moved"):
        service_fees.set_plan("c1", 1000, 0, "2026-11-10")


def test_validation(world):
    with pytest.raises(ValueError):
        service_fees.set_plan("c1", -1, 0)
    with pytest.raises(ValueError):
        service_fees.set_plan("c1", 100, 0, "not-a-date")
    with pytest.raises(KeyError):
        service_fees.set_plan("nobody", 100, 0)


# -- payment flow ----------------------------------------------------------------- #
def test_paid_then_verified_then_reopened(world):
    service_fees.set_plan("c1", 1000, 0)
    row = service_fees.mark_paid("c1", "2026-11-15", "UTR 123!")
    assert row["status"] == service_fees.PAID and row["paid_ref"] == "UTR 123"
    with pytest.raises(ValueError):
        service_fees.mark_paid("c1", "2026-11-15")         # not twice
    view = commission.client_view("c1")["service"]
    assert view["total_due"] == 0.0 and view["total_unverified"] == 1000.0
    assert view["invoices"][0]["upi_uri"] == ""

    assert service_fees.admin_set_status("c1", "2026-11-15", "verified")[
        "status"] == service_fees.VERIFIED
    assert service_fees.admin_set_status("c1", "2026-11-15", "due")[
        "status"] == service_fees.DUE


def test_one_client_cannot_mark_another_clients_invoice(world):
    service_fees.set_plan("c1", 1000, 0)
    with pytest.raises(ValueError):
        service_fees.mark_paid("c2", "2026-11-15")
    assert service_fees.sync("c1")[0]["status"] == service_fees.DUE


def test_admin_overview_keeps_service_apart_from_commission(world):
    service_fees.set_plan("c1", 1000, 500)
    service_fees.set_plan("c2", 800, 0)
    service_fees.mark_paid("c2", "2026-11-15")
    out = commission.admin_overview()
    assert out["service_totals"] == {"total_due": 1500.0, "total_paid": 800.0,
                                     "total_unverified": 800.0}
    assert out["totals"]["total_due"] == 0.0          # commission untouched
    assert [p["username"] for p in out["service_payments"]] == ["c2"]
    assert out["payments"] == []


def test_delete_client_removes_their_service_invoices(world):
    service_fees.set_plan("c1", 1000, 0)
    service_fees.set_plan("c2", 1000, 0)
    assert service_fees.delete_client_invoices("c1") == 1
    assert service_fees.sync("c1") and service_fees._load("c2")


def test_payment_emails_describe_the_monthly_charge(world):
    service_fees.set_plan("c1", 1500, 500)
    inv = service_fees.mark_paid("c1", "2026-11-15", "UTR9")
    subject, body = commission_notify.client_message(inv, "Client One")
    assert "server & maintenance" in subject and "Rs 2,000.00" in subject
    assert "Server fee:        Rs 1,500.00" in body
    assert "Maintenance fee:   Rs 500.00" in body
    subject, body = commission_notify.admin_message(inv, "Client One")
    assert "Monthly charges paid" in subject and "UTR9" in body
