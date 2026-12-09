"""Timed Start Bot: when it fires, and that it only starts."""
from datetime import datetime

import pytest

import config
import presets
import start_scheduler as ss


@pytest.fixture(autouse=True)
def store(monkeypatch):
    mem = {}
    monkeypatch.setattr(ss.config_store, "load", lambda k: mem.get(k))
    monkeypatch.setattr(ss.config_store, "save", lambda k, v: mem.__setitem__(k, v))
    monkeypatch.setattr(ss.presets, "get",
                        lambda n: presets.ControlPreset() if n == "A" else None)
    return mem


def sched(**kw):
    s = ss._defaults()
    s.update(enabled=True, preset="A")
    s.update(kw)
    return s


MON = datetime(2026, 12, 7, 9, 30)      # a Monday
SAT = datetime(2026, 12, 12, 9, 30)


def test_due_at_set_time_on_a_weekday_only():
    assert ss.due(MON, sched())
    assert not ss.due(datetime(2026, 12, 7, 9, 29), sched())
    assert not ss.due(SAT, sched())


def test_skip_dates_and_late_window():
    assert not ss.due(MON, sched(skip_dates=["2026-12-07"]))
    assert ss.due(datetime(2026, 12, 7, 10, 59), sched())
    assert not ss.due(datetime(2026, 12, 7, 11, 1), sched())


def test_disabled_or_no_preset_never_due():
    assert not ss.due(MON, sched(enabled=False))
    assert not ss.due(MON, sched(preset=""))


def test_validate_rejects_bad_input():
    with pytest.raises(ValueError):
        ss.validate({"enabled": True, "preset": "A", "time": "25:99"})
    with pytest.raises(ValueError):
        ss.validate({"enabled": True, "preset": "nope"})
    with pytest.raises(ValueError):
        ss.validate({"enabled": True, "preset": "A", "days": [0], "skip_dates": ["x"]})
    v = ss.validate({"enabled": True, "preset": "A", "days": [0]})
    assert v["time"] == "09:30" and v["square_off_time"] == "14:58"


def test_success_runs_once_per_day(monkeypatch):
    calls = []
    monkeypatch.setattr(ss, "start_now",
                        lambda s=None: calls.append(1) or {"ok": True, "message": "ok"})
    ss.save({"enabled": True, "preset": "A", "days": [0, 1, 2, 3, 4]})
    assert ss.tick(MON)["final"]
    assert ss.tick(MON.replace(minute=31)) is None
    assert len(calls) == 1


def test_failure_retries_then_gives_up(monkeypatch):
    monkeypatch.setattr(ss, "start_now",
                        lambda s=None: {"ok": False, "message": "no token"})
    ss.save({"enabled": True, "preset": "A", "days": [0, 1, 2, 3, 4]})
    r = ss.tick(MON)
    assert not r["ok"] and not r["final"]
    assert ss.tick(MON.replace(second=20)) is None          # paced
    assert not ss.tick(MON.replace(minute=40))["final"]
    assert ss.tick(MON.replace(minute=46))["final"]         # 16 min after first
    assert ss.tick(MON.replace(minute=50)) is None


def test_square_off_default_is_1458():
    from datetime import time
    assert config.default_square_off(config.Segment.EQUITY) == time(14, 58)


def test_preset_carries_square_off():
    p = presets.validate(presets.ControlPreset(
        symbols=[next(iter(config.INSTRUMENTS_BY_SYMBOL))],
        square_off_time="14:30", exit_style="fixed"))
    assert p.square_off_time == "14:30" and p.exit_style == "fixed"
    with pytest.raises(ValueError):
        presets.validate(presets.ControlPreset(square_off_time="99:99"))


def test_scheduled_start_uses_the_panels_square_off():
    s = ss._defaults()
    s.update(square_off_time="14:30")
    assert ss._request_from(presets.ControlPreset(square_off_time="15:09"), s
                            ).square_off_time == "14:30"
    assert ss._defaults()["square_off_time"] == "14:58"
