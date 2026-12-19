"""Weekly / monthly performance workbooks (performance_reports.py)."""
import io
from datetime import date, datetime

import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import config
import config_store
import performance_reports as pr
from config import Environment, Segment


def trade(day, pnl, **kw):
    return {"timestamp": f"{day}T05:00:00", "status": "CLOSED", "realized_pnl": pnl,
            "ticker": "SBIN", "segment": Segment.EQUITY.value, "user_id": "admin",
            "strategy": "secret_edge", **kw}


class FakeDB:
    backend = "Local JSON"

    def __init__(self, rows):
        self.rows = list(rows)

    def get_trades(self, env, user_id=None, category=None):
        assert env == Environment.LIVE
        return pd.DataFrame([
            r for r in self.rows if r["user_id"] == user_id
            and config.category_for_segment(r["segment"]) == category])


@pytest.fixture(autouse=True)
def store(monkeypatch):
    docs = {}
    monkeypatch.setattr(config_store, "load", lambda n, d=None: docs.get(n, d or {}))
    monkeypatch.setattr(config_store, "save", lambda n, d: docs.__setitem__(n, d))
    monkeypatch.setattr(config_store, "backend", lambda: "Local JSON")
    monkeypatch.setattr(config, "now_ist", lambda: datetime(2026, 12, 19, 0, 1))
    return docs


NOV = [trade("2026-11-26", -240.0), trade("2026-11-25", 200.0),
       trade("2026-11-25", -31.0)]


def test_period_boundaries():
    assert pr.last_finished("weekly", date(2026, 12, 18)) == date(2026, 12, 5)   # Friday
    assert pr.last_finished("weekly", date(2026, 12, 19)) == date(2026, 12, 12)  # midnight
    assert pr.last_finished("monthly", date(2026, 12, 31)) == date(2026, 11, 1)
    assert pr.last_finished("monthly", date(2027, 1, 1)) == date(2026, 12, 1)
    assert pr.period_end("monthly", date(2028, 2, 1)) == date(2028, 2, 29)
    assert pr.label("weekly", date(2026, 12, 12)) == "14-18 Dec 2026"
    assert pr.label("weekly", date(2026, 11, 28)) == "30 Nov - 4 Dec 2026"
    assert pr.label("weekly", date(2026, 12, 26)) == "28 Dec 2026 - 1 Jan 2027"


def test_only_admin_closed_indian_equity_counts():
    db = FakeDB(NOV + [
        trade("2026-11-26", 999.0, user_id="client1"),
        trade("2026-11-26", 999.0, segment=Segment.MCX.value),
        trade("2026-11-26", 999.0, segment=Segment.US_EQUITY.value),
        trade("2026-11-26", None, status="OPEN")])
    assert pr.daily_rows("admin", db) == [
        {"date": "2026-11-26", "trades": 1, "wins": 0, "pnl": -240.0},
        {"date": "2026-11-25", "trades": 2, "wins": 1, "pnl": 169.0}]


def test_generates_finished_periods_once_and_freezes_them():
    db = FakeDB(NOV + [trade("2026-12-18", 50.0)])
    made = pr.generate_due("admin", date(2026, 12, 18), db)
    assert made == ["weekly:2026-11-21", "monthly:2026-11-01"]
    assert pr.generate_due("admin", date(2026, 12, 18), db) == []
    assert pr.generate_due("admin", date(2026, 12, 19), db) == ["weekly:2026-12-12"]
    assert pr.generate_due("admin", date(2027, 1, 1), db) == ["monthly:2026-12-01"]

    db.rows.append(trade("2026-11-24", 10.0))
    assert len(pr.get_report("admin", "monthly", "2026-11-01", db)["rows"]) == 2
    nov = next(r for r in pr.overview("admin", db)["reports"]
               if r["start"] == "2026-11-01")
    assert nov["outdated"]
    pr.rebuild("admin", "monthly", "2026-11-01", db)
    assert len(pr.get_report("admin", "monthly", "2026-11-01", db)["rows"]) == 3


def test_nothing_is_frozen_while_the_trade_database_is_down(store):
    db = FakeDB(NOV)
    db.backend = "MongoDB"          # differs from the config store's backend
    with pytest.raises(RuntimeError):
        pr.generate_due("admin", date(2026, 12, 19), db)
    assert store == {}


def test_capital_applies_to_new_reports_only():
    db = FakeDB(NOV)
    pr.generate_due("admin", date(2026, 12, 19), db)
    pr.set_capital("admin", 50_000)
    assert pr.get_report("admin", "monthly", "2026-11-01", db)["capital"] == 30_000
    assert pr.rebuild("admin", "monthly", "2026-11-01", db)["capital"] == 50_000
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            pr.set_capital("admin", bad)


def test_workbook_matches_the_sheet_layout():
    report = pr.get_report("admin", "monthly", "2026-11-01", FakeDB(NOV))
    assert pr.filename(report) == "Nov 2026 Month WelthWest PnL.xlsx"
    data = pr.render(report)
    ws = openpyxl.load_workbook(io.BytesIO(data)).active
    assert ws["A5"].value == "Nov 2026 WelthWest"
    assert ws["A6"].value == "Monthly Trading Performance Report"
    assert ws["A9"].value == "=SUM(D12:D13)"
    assert ws["C9"].value == "=SUMPRODUCT(B12:B13,C12:C13)/SUM(B12:B13)"
    assert [c.value for c in ws[11]] == [
        "Date", "Trades", "Win Rate %", "Percent Gain/Loss"]
    assert "PnL" not in str([c.value for row in ws.iter_rows() for c in row])
    assert ws["A15"].value.startswith("Disclaimer")
    assert len(ws._charts) == 1 and len(ws._images) == 1
    # Results are there for viewers that do not calculate.
    vals = openpyxl.load_workbook(io.BytesIO(data), data_only=True).active
    assert vals["A9"].value == pytest.approx(-71 / 30000)
    assert (vals["B9"].value, vals["D9"].value) == (3, 2)
    assert vals["C9"].value == pytest.approx(1 / 3)
    assert vals["D13"].value == pytest.approx(169 / 30000)
    assert "secret_edge" not in str([c.value for row in ws.iter_rows() for c in row])


def test_bad_requests_are_refused():
    db = FakeDB(NOV)
    for kind, start in (("yearly", "2026-11-01"), ("monthly", "2026-11-02"),
                        ("weekly", "nope"), ("monthly", "2026-10-01")):
        with pytest.raises(ValueError):
            pr.get_report("admin", kind, start, db)
    with pytest.raises(ValueError):
        pr.rebuild("admin", "monthly", "2026-12-01", db)


def test_endpoints_are_admin_only(monkeypatch):
    from api.auth import CurrentUser, get_current_user
    from api.main import app
    from api.routers import trades
    monkeypatch.setattr(trades, "_db", FakeDB(NOV))
    who = {"role": "client"}
    app.dependency_overrides[get_current_user] = lambda: CurrentUser(
        user_id="1", username="admin", role=who["role"])
    try:
        client = TestClient(app)          # no `with`: startup threads stay off
        url = "/trades/reports/monthly/2026-11-01/download"
        assert client.get("/trades/reports").status_code == 403
        assert client.get(url).status_code == 403
        who["role"] = "admin"
        assert len(client.get("/trades/reports").json()["reports"]) == 2
        res = client.get(url)
        assert res.status_code == 200 and res.content[:2] == b"PK"
        assert "Nov 2026 Month WelthWest PnL.xlsx" in res.headers["content-disposition"]
        assert client.get("/trades/reports/monthly/2026-11-02/download").status_code == 400
    finally:
        app.dependency_overrides.clear()
