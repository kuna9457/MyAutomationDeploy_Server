"""
client_patterns.py
A CLIENT's own candlestick-pattern choice: which patterns their bot may enter on.

The admin's allow-list (pattern_config.py) filters evidence INSIDE the shared
decision, so it applies to every account on that run. A client's choice cannot
go there — one decision is shared by many wallets (Immutable Rule #4) — so it is
applied on the EXECUTING side instead, as a per-account entry gate in
`engine.TradingEngine.on_signal`.

RULE: a signal is taken only if AT LEAST ONE of the patterns behind it is on
the client's list. The patterns are read from the signal's reason, which both
candlestick engines write as "Name, Name (evidence ...)".

DESIGN CONTRACT
  * OFF BY DEFAULT AND INERT. Not configured, switched off, or an empty list ->
    `allows()` is True and the account behaves exactly as before.
  * ENTRY-SIDE ONLY. It can only SKIP a new entry. It never changes the signal,
    the stop, the target or the size, and never touches an open position.
  * CANDLESTICK ONLY. Any other strategy is never filtered here — a filter on a
    strategy that names no candlestick pattern would silently block everything.
  * NEVER RAISES on the trading path: a storage problem means "no filter".

Stored with config_store (Mongo when reachable), so a fleet node reading the
shared database applies the same choice the client saved.
"""
from __future__ import annotations

import threading
import time

import config_store
from pattern_config import PATTERN_CATALOGUE, PatternRules

_KEY = "client_pattern_config"
_lock = threading.Lock()

#: Strategies whose signals carry candlestick pattern names.
CANDLESTICK_STRATEGIES: tuple[str, ...] = ("candlestick_engine",
                                           "candlestick_engine_v2")

_CACHE_TTL_SECONDS = 5.0
_cache: tuple[float, dict] = (0.0, {})
_cache_lock = threading.Lock()


def _from_store() -> dict[str, PatternRules]:
    data = config_store.load(_KEY)
    if not isinstance(data, dict):
        return {}
    out: dict[str, PatternRules] = {}
    for user, raw in data.items():
        if isinstance(raw, dict):
            out[str(user)] = PatternRules(
                enabled=bool(raw.get("enabled", False)),
                allowed=[str(p) for p in (raw.get("allowed") or [])])
    return out


def _cached() -> dict[str, PatternRules]:
    global _cache
    now = time.monotonic()
    with _cache_lock:
        ts, data = _cache
        if now - ts < _CACHE_TTL_SECONDS:
            return data
    fresh = _from_store()
    with _cache_lock:
        _cache = (now, fresh)
    return fresh


def _invalidate() -> None:
    global _cache
    with _cache_lock:
        _cache = (0.0, {})


def get(username: str) -> PatternRules:
    """Uncached — for the settings panel, which must show what is stored."""
    return _from_store().get(str(username)) or PatternRules()


def set_rules(username: str, rules: PatternRules) -> PatternRules:
    """Save one client's choice. Unknown names are dropped (the picker only
    offers the catalogue). An all-default entry is deleted, not stored."""
    known = set(PATTERN_CATALOGUE)
    clean = PatternRules(
        enabled=bool(rules.enabled),
        allowed=[p for p in dict.fromkeys(
            str(x).strip() for x in (rules.allowed or [])) if p in known])
    with _lock:
        data = {u: {"enabled": r.enabled, "allowed": r.allowed}
                for u, r in _from_store().items()}
        if not clean.enabled and not clean.allowed:
            data.pop(str(username), None)
        else:
            data[str(username)] = {"enabled": clean.enabled,
                                   "allowed": clean.allowed}
        config_store.save(_KEY, data)
    _invalidate()
    return clean


def forget(username: str) -> None:
    """Drop a deleted client's entry."""
    set_rules(username, PatternRules())


def signal_patterns(reason: str) -> list[str]:
    """Pattern names from a candlestick signal reason."""
    head = str(reason or "").split(" (evidence", 1)[0]
    return [p.strip() for p in head.split(",") if p.strip()]


def allows(username: str, strategy_key: str, reason: str) -> bool:
    """May this account enter on this signal? True whenever nothing filters."""
    try:
        if str(strategy_key) not in CANDLESTICK_STRATEGIES:
            return True
        rules = _cached().get(str(username))
        if rules is None or not rules.is_active():
            return True
        allowed = set(rules.allowed)
        return any(p in allowed for p in signal_patterns(reason))
    except Exception:
        return True
