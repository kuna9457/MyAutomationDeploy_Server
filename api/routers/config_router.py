"""
api/routers/config_router.py
Read-only lookups the sidebar needs before Start Bot: the instrument
universe, which strategies exist per mode, and watchlists. All of it is a
thin read over config.py / strategy.py / watchlists.py — no new logic.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends
from pydantic import BaseModel

import admin_config
import config
import strategy
import watchlists
from api.auth import CurrentUser, get_current_user
from api.schemas import WatchlistSaveRequest
from config import Mode, Segment

router = APIRouter(prefix="/config", tags=["config"], dependencies=[Depends(get_current_user)])


@router.get("/instruments")
def list_instruments():
    return [
        {
            "symbol": i.symbol,
            "segment": i.segment.value,
            "lot_size": i.lot_size,
            "tick_size": i.tick_size,
            "reference_price": i.reference_price,
            "contract_multiplier": i.contract_multiplier,
        }
        for i in config.ALL_INSTRUMENTS
    ]


#: Display name per segment. A dict rather than the old inline
#: "EQUITY ? NSE Equity : MCX Commodity" ternary, which labelled EVERY
#: non-equity segment as MCX — so CRYPTO already showed up as "MCX Commodity"
#: and US_EQUITY would have too.
_SEGMENT_LABELS = {
    Segment.EQUITY: "NSE Equity",
    Segment.MCX: "MCX Commodity",
    Segment.CRYPTO: "Crypto",
    Segment.US_EQUITY: "US Equity",
}


@router.get("/segments")
def list_segments():
    return [{"key": s.value, "label": _SEGMENT_LABELS.get(s, s.value)}
            for s in Segment]


@router.get("/sessions")
def list_sessions(mode: str = "Intraday"):
    """Trading window per segment in BOTH the exchange's clock and IST.

    Exists because the operator is in India while an instrument may not be: a
    US square-off at 15:45 New York is 01:15 IST the following morning in
    summer and 02:15 in winter, and nothing else in the UI would say so.
    """
    try:
        m = Mode(mode)
    except ValueError:
        m = Mode.INTRADAY
    out = []
    for seg in Segment:
        w = config.session_windows(seg, m)
        w["summary_ist"] = config.session_summary_ist(seg, m)
        w["label"] = _SEGMENT_LABELS.get(seg, seg.value)
        w["now_local"] = config.now_for_segment(seg).strftime("%Y-%m-%d %H:%M")
        w["is_open_now"] = config.market_hours_for_segment(seg).is_open(
            config.now_for_segment(seg).time())
        out.append(w)
    return out


@router.get("/strategies")
def list_strategies(mode: str):
    try:
        mode_enum = Mode(mode)
    except ValueError:
        return []
    default_key = strategy.default_strategy(mode_enum).key
    out = []
    for s in strategy.strategies_for_mode(mode_enum):
        p = s.params
        out.append({
            "key": s.key,
            "name": s.name,
            "summary": s.summary,
            "is_default": s.key == default_key,
            # Does this strategy actually gate on the signal score? The admin
            # panel shows its control either way, but must be able to say when
            # setting it would do nothing — a silently-ignored threshold is
            # worse than no control at all.
            "uses_min_score": s.uses_min_score,
            # Segments this strategy can trade; [] = any. The UI uses it to
            # warn before a run that would silently return zero trades.
            "segments": [seg.value for seg in s.segments],
            "params": {
                "timeframe": p.timeframe,
                "risk_per_trade": p.risk_per_trade,
                "risk_reward": p.risk_reward,
                "atr_sl_mult": p.atr_sl_mult,
                "atr_period": p.atr_period,
                "allow_short": p.allow_short,
                "max_hold_minutes": p.max_hold_minutes,
                # The strategy's OWN threshold, shown as the "inherit" value
                # so an admin can see what they are deviating from.
                "cs_min_score": p.cs_min_score,
                # Session-anchored / multi-timeframe / scale-out settings.
                # Zero on every strategy that does not use them, which is what
                # lets the UI show the extra panel for exactly the ones that do
                # rather than hardcoding a list of keys.
                "htf_minutes": p.htf_minutes,
                "orb_minutes": p.orb_minutes,
                "orb_anchor_tz": p.orb_anchor_tz,
                "orb_anchor_hhmm": p.orb_anchor_hhmm,
                "partial_exit_fraction": p.partial_exit_fraction,
                "runner_rr_mult": p.runner_rr_mult,
                "trail_remainder": p.trail_remainder,
            },
        })
    return out


@router.get("/client-modes")
def list_client_modes():
    """The phases a client may run, for their Start Bot picker.

    Deliberately does NOT name the strategy behind a phase: which edge admin
    runs is not a client's to see, and omitting it here (rather than hiding it
    in the UI) keeps it out of the response body too. What's left is what a
    client legitimately needs — which phase, how much it trades, and the
    risk/reward they're taking. The authoritative check still happens in
    /bot/start."""
    import client_run          # on a fleet node: the running broadcast, not admin_config
    out = []
    for mode_name in client_run.available_modes():
        mode_cfg = client_run.mode_config(mode_name)
        bound = strategy.resolve_strategy(Mode(mode_name), mode_cfg.strategy_key)
        out.append({
            "key": mode_name,
            "label": admin_config.MODE_LABELS.get(mode_name, mode_name),
            # Admin's per-mode override wins; 0 falls back to the strategy's own.
            # Resolved here so the client sees the RR they will ACTUALLY trade,
            # not the strategy default the engine is about to replace.
            "risk_reward": mode_cfg.risk_reward or bound.params.risk_reward,
            "instrument_count": len(mode_cfg.symbols),
        })
    return out


@router.get("/rr-choices")
def list_rr_choices():
    """Risk:reward values admin may pick, for the config dropdown. 0 is offered
    first as "use the strategy's own"."""
    return {
        "choices": [{"value": rr, "label": config.rr_label(rr)}
                    for rr in config.RR_CHOICES],
        "inherit_value": 0.0,
    }


@router.get("/score-range")
def score_range():
    """Bounds for the admin panel's signal-score control, plus the landmarks
    that make the number mean something (see config.MIN_SCORE_MIN)."""
    return {
        "min": config.MIN_SCORE_MIN,
        "max": config.MIN_SCORE_MAX,
        "step": 0.5,
        "inherit_value": 0.0,
        "landmarks": [
            {"value": 1.0, "label": "1.0 — any single weak pattern (very loose)"},
            {"value": 3.0, "label": "3.0 — one high-strength single candle"},
            {"value": 4.0, "label": "4.0 — Scalper's own default"},
            {"value": 6.0, "label": "6.0 — roughly two agreeing patterns (strict)"},
        ],
    }


@router.get("/watchlists")
def list_watchlists():
    return {name: watchlists.get(name) for name in watchlists.names()}


@router.post("/watchlists")
def save_watchlist(req: WatchlistSaveRequest):
    ok = watchlists.save(req.name, req.symbols)
    return {"ok": ok}


@router.delete("/watchlists/{name}")
def delete_watchlist(name: str):
    ok = watchlists.delete(name)
    return {"ok": ok}


# --------------------------------------------------------------------------- #
#  The CLIENT's own candlestick-pattern choice (client_patterns.py)
# --------------------------------------------------------------------------- #
class MyPatternsRequest(BaseModel):
    enabled: bool = False
    allowed: list[str] = []


def _patterns_available() -> bool:
    """Whether the run admin set up uses a candlestick strategy — the only kind
    this choice can affect. Answered as a yes/no so the strategy itself is
    never named to the client."""
    import client_patterns
    import client_run
    try:
        return any(client_run.mode_config(m).strategy_key
                   in client_patterns.CANDLESTICK_STRATEGIES
                   for m in client_run.available_modes())
    except Exception:
        return False


def _my_patterns_body(username: str) -> dict:
    import client_patterns
    import pattern_config
    rules = client_patterns.get(username)
    return {
        "available": _patterns_available(),
        "catalogue": list(pattern_config.PATTERN_CATALOGUE),
        "enabled": rules.enabled,
        "allowed": rules.allowed,
    }


@router.get("/my-patterns")
def get_my_patterns(user: CurrentUser = Depends(get_current_user)):
    """This account's pattern choice plus the patterns that can be picked."""
    return _my_patterns_body(user.username)


@router.put("/my-patterns")
def set_my_patterns(req: MyPatternsRequest,
                    user: CurrentUser = Depends(get_current_user)):
    """Save this account's pattern choice. Takes effect on the next signal,
    including on a running bot; it only ever skips new entries."""
    import client_patterns
    import pattern_config
    client_patterns.set_rules(
        user.username,
        pattern_config.PatternRules(enabled=req.enabled, allowed=req.allowed))
    return _my_patterns_body(user.username)
