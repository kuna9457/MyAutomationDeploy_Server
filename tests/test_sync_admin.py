"""'Sync clients to my bot': the broadcast copies the admin's RUNNING bot."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import config
import engine as engine_mod
import fleet_broadcast
from api.auth import CurrentUser, require_admin
from api.routers import fleet as routes
from config import Environment, Mode
from fleet_protocol import BroadcastConfig


class _NoDB:
    def __init__(self, *a, **k):
        self.backend = "test"


def _engine(monkeypatch, env=Environment.PAPER, mode=Mode.INTRADAY, **kw):
    monkeypatch.setattr(engine_mod, "DBManager", _NoDB)
    monkeypatch.setattr(engine_mod.strategy_runner, "acquire",
                        lambda key, factory: None)
    insts = [config.INSTRUMENTS_BY_SYMBOL[s] for s in ("RELIANCE", "TCS")]
    return engine_mod.TradingEngine(env, mode, config.Broker.SIMULATED, insts,
                                    250_000.0, **kw)


@pytest.mark.parametrize("kw", [
    {},
    dict(strategy_key="candlestick_engine", min_score=5.0, risk_reward=1.5,
         exit_style="partial_lock", min_stop_pct=0.8),
    dict(exit_style="trail_full", trail_atr_mult=2.5, max_stop_pct=2.0),
    dict(square_off_time="14:45", square_off_enabled=True),
])
def test_broadcast_from_engine_decides_with_identical_params(monkeypatch, kw):
    eng = _engine(monkeypatch, **kw)
    cfg = fleet_broadcast.config_from_engine(eng)
    assert cfg.validate() == ""
    strategy, params, instruments, _rules, _poll = fleet_broadcast.resolve_run(cfg)
    assert params == eng.params
    assert strategy.key == eng.strategy.key
    assert [i.symbol for i in instruments] == ["RELIANCE", "TCS"]
    assert cfg.square_off_time == eng.square_off_time
    # Nothing account-specific crosses: no broker, no capital, no risk.
    assert not {"broker", "capital", "total_capital"} & set(cfg.to_dict())


# --------------------------------------------------------------------------- #
#  The endpoint
# --------------------------------------------------------------------------- #
class FakeHub:
    def __init__(self):
        self.active, self.config, self.calls = False, None, []
        self.fail_next = None

    def start(self, cfg):
        self.calls.append(("start", cfg.strategy_key))
        if self.fail_next:
            exc, self.fail_next = self.fail_next, None
            raise exc
        self.active, self.config = True, cfg

    def stop(self):
        self.calls.append(("stop",))
        self.active = False

    def status(self):
        return {"active": self.active}


@pytest.fixture
def world(monkeypatch):
    hub = FakeHub()
    monkeypatch.setattr(routes, "hub", hub)
    engines: list = []
    monkeypatch.setattr(routes.engine_registry, "get_engines", lambda u: engines)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[require_admin] = lambda: CurrentUser(
        user_id="a1", username="admin", role="admin")
    return SimpleNamespace(http=TestClient(app), hub=hub, engines=engines)


def _running(eng):
    eng.state.running = True
    return eng


def test_refuses_when_admin_bot_is_not_running(world):
    r = world.http.post("/fleet/broadcast/sync-admin", json={})
    assert r.status_code == 409 and world.hub.calls == []


def test_starts_broadcast_with_admin_settings(world, monkeypatch):
    world.engines.append(_running(_engine(monkeypatch, min_score=5.0)))
    r = world.http.post("/fleet/broadcast/sync-admin", json={}).json()
    assert r["changed"] and not r["restarted"]
    assert world.hub.config.min_score == 5.0
    assert world.hub.calls == [("start", world.engines[0].strategy.key)]


def test_already_in_sync_touches_nothing(world, monkeypatch):
    eng = _running(_engine(monkeypatch))
    world.engines.append(eng)
    world.hub.active = True
    world.hub.config = fleet_broadcast.config_from_engine(eng)
    r = world.http.post("/fleet/broadcast/sync-admin", json={}).json()
    assert r["changed"] is False and world.hub.calls == []


def test_different_broadcast_is_restarted(world, monkeypatch):
    world.engines.append(_running(_engine(monkeypatch, min_score=5.0)))
    world.hub.active = True
    world.hub.config = BroadcastConfig(symbols=["RELIANCE"], min_score=3.0)
    r = world.http.post("/fleet/broadcast/sync-admin", json={}).json()
    assert r["restarted"] and world.hub.config.min_score == 5.0
    assert [c[0] for c in world.hub.calls] == ["stop", "start"]


def test_failed_sync_restores_previous_broadcast(world, monkeypatch):
    world.engines.append(_running(_engine(monkeypatch, min_score=5.0)))
    old = BroadcastConfig(symbols=["RELIANCE"], min_score=3.0)
    world.hub.active, world.hub.config = True, old
    world.hub.fail_next = RuntimeError("feed down")
    r = world.http.post("/fleet/broadcast/sync-admin", json={})
    assert r.status_code == 409 and "restored" in r.json()["detail"]
    assert world.hub.config is old and world.hub.active


def test_live_needs_confirmation(world, monkeypatch):
    world.engines.append(_running(_engine(monkeypatch, env=Environment.LIVE)))
    r = world.http.post("/fleet/broadcast/sync-admin", json={})
    assert r.status_code == 400 and world.hub.calls == []
    r = world.http.post("/fleet/broadcast/sync-admin", json={"confirm_live": True})
    assert r.status_code == 200 and world.hub.config.environment == "Live"


def test_strategy_board_cannot_be_synced(world, monkeypatch):
    world.engines.extend([_running(_engine(monkeypatch)),
                          _running(_engine(monkeypatch))])
    r = world.http.post("/fleet/broadcast/sync-admin", json={})
    assert r.status_code == 400 and world.hub.calls == []
