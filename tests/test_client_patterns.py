"""A client's own candlestick-pattern choice (client_patterns.py)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import client_patterns as cp
import config_store
import engine
from api.auth import CurrentUser, get_current_user
from pattern_config import PatternRules

V1 = "candlestick_engine"
V2 = "candlestick_engine_v2"


@pytest.fixture(autouse=True)
def store(monkeypatch):
    """In-memory config store — no Mongo, no files."""
    docs: dict = {}
    monkeypatch.setattr(config_store, "load",
                        lambda name, default=None: docs.get(name, default or {}))
    monkeypatch.setattr(config_store, "save",
                        lambda name, data: docs.__setitem__(name, data))
    cp._invalidate()
    yield docs
    cp._invalidate()


def test_unconfigured_account_takes_every_signal():
    assert cp.allows("tester", V1, "Hammer (evidence 3.0)")


def test_takes_signal_when_any_of_its_patterns_is_ticked():
    cp.set_rules("tester", PatternRules(enabled=True, allowed=["Hammer"]))
    assert cp.allows("tester", V1, "Hammer, Bullish Engulfing (evidence 6.8)")
    assert not cp.allows("tester", V1, "Bullish Engulfing (evidence 3.8)")


def test_parses_phase1_new_reason():
    reason = "Bearish Engulfing, Tweezer Top (evidence 6.3/6.0, down-trend, vol x1.20)"
    assert cp.signal_patterns(reason) == ["Bearish Engulfing", "Tweezer Top"]
    cp.set_rules("tester", PatternRules(enabled=True, allowed=["Tweezer Top"]))
    assert cp.allows("tester", V2, reason)


def test_switched_off_or_empty_list_filters_nothing():
    cp.set_rules("tester", PatternRules(enabled=False, allowed=["Hammer"]))
    assert cp.allows("tester", V1, "Doji Star (evidence 3.0)")
    cp.set_rules("tester", PatternRules(enabled=True, allowed=[]))
    assert cp.allows("tester", V1, "Shooting Star (evidence 3.0)")


def test_other_strategies_are_never_filtered():
    cp.set_rules("tester", PatternRules(enabled=True, allowed=["Hammer"]))
    assert cp.allows("tester", "chart_pattern_engine", "Double Bottom breakout")
    assert cp.allows("tester", "vwap_macd", "VWAP cross")


def test_choice_is_per_account():
    cp.set_rules("tester", PatternRules(enabled=True, allowed=["Hammer"]))
    assert not cp.allows("tester", V1, "Shooting Star (evidence 3.0)")
    assert cp.allows("someone_else", V1, "Shooting Star (evidence 3.0)")


def test_unknown_names_dropped_and_reset_deletes_entry(store):
    saved = cp.set_rules("tester", PatternRules(
        enabled=True, allowed=["Hammer", "Not A Pattern", "Hammer"]))
    assert saved.allowed == ["Hammer"]
    cp.forget("tester")
    assert "tester" not in store[cp._KEY]


def test_engine_skips_unticked_signal_before_sizing():
    cp.set_rules("tester", PatternRules(enabled=True, allowed=["Hammer"]))
    logged = []
    fake = SimpleNamespace(
        user_id="tester", strategy=SimpleNamespace(key=V1),
        _live_halt_reason=None, _live_limits=None,
        _log_skip=lambda sym, ts, msg: logged.append(msg))
    ev = SimpleNamespace(
        instrument=SimpleNamespace(symbol="RELIANCE"), quote=None, bar_ts=1,
        signal=SimpleNamespace(reason="Shooting Star (evidence 3.0)"))
    # Returns before any sizing attribute is touched — `fake` has none.
    assert engine.TradingEngine._on_signal_locked(fake, ev) is False
    assert logged and "Shooting Star" not in logged[0]   # no pattern named


def test_my_patterns_endpoints(monkeypatch):
    import client_run
    from api.routers import config_router as routes
    monkeypatch.setattr(client_run, "available_modes", lambda: ["Intraday"])
    monkeypatch.setattr(client_run, "mode_config",
                        lambda m: SimpleNamespace(strategy_key=V1))
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_current_user] = lambda: CurrentUser(
        user_id="u1", username="tester", role="client")
    http = TestClient(app)

    body = http.get("/config/my-patterns").json()
    assert body["available"] is True and body["enabled"] is False
    assert "Hammer" in body["catalogue"]
    assert "strategy_key" not in body                 # strategy never named

    body = http.put("/config/my-patterns",
                    json={"enabled": True, "allowed": ["Hammer"]}).json()
    assert body["enabled"] and body["allowed"] == ["Hammer"]
    assert not cp.allows("tester", V1, "Shooting Star (evidence 3.0)")

    monkeypatch.setattr(client_run, "mode_config",
                        lambda m: SimpleNamespace(strategy_key="vwap_macd"))
    assert http.get("/config/my-patterns").json()["available"] is False
