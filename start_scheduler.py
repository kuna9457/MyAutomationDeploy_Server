"""
start_scheduler.py
ADMIN-ONLY timed Start Bot: at a set time (default 09:30 IST) on trading days,
start the admin's bot from a SAVED SETUP (presets.py) the admin picked.

Why: broker tokens are authorised by hand each morning, and the bot then sits
idle because nobody pressed Start. This presses it.

What it does and does not do
  * It goes through the very same `bot.start_bot` an admin's Start button
    calls, so validation, sizing, risk limits, the strategy board, "start
    clients too" fan-out and every refusal (no token, simulated feed on Live,
    ...) behave identically. Nothing about how a trade is decided or sized
    lives here (Immutable Rules #1, #4, #8).
  * A bot STILL RUNNING when the scheduled time arrives (left on from the day
    before, on an overnight-expired broker token and yesterday's settings) is
    stopped and started again from the saved setup — exactly Stop then Start.
    Open positions are re-hydrated by the new engine, as for any restart.
  * Optional `sync_clients`: after a successful (re)start, the clients'
    broadcast is synced to what the admin's bot is now running, through the
    very same code as the sidebar's "Sync clients to my bot" button. For a Live
    run that tells client accounts to place real orders, so the box is OFF by
    default and ticking it is the admin's standing confirmation. A failed sync
    is reported in the panel and never undoes or retries the start.
  * Once per day. The day is recorded when the start SUCCEEDS or after the
    retry budget is spent, so a restart of the server cannot start it twice.
  * Failures (usually "broker not connected yet") are retried every minute for
    RETRY_MINUTES, so authorising the broker at 09:32 still gets the bot going.
    The reason is kept in `last_run` and shown in the panel.
  * Weekdays only by default, minus `skip_dates` the admin lists (exchange
    holidays — there is no holiday calendar in this codebase, so they are
    entered by hand).
  * A server that was down at 09:30 starts late, but never later than
    LATE_START_MINUTES after the set time.

HUB only. START_SCHEDULER_ENABLED=false turns the thread off (tests do).
"""
from __future__ import annotations

import os
import threading
import time
from datetime import date, datetime
from typing import Any, Optional

import config
import config_store
import presets
import user_manager

_KEY = "start_schedule"
_lock = threading.Lock()
_thread: Optional[threading.Thread] = None

DEFAULT_TIME = "09:30"
DEFAULT_SQUARE_OFF = "14:58"
#: Never start later than this many minutes after the set time.
LATE_START_MINUTES = 90
#: Keep retrying a failed start for this long after the first attempt.
RETRY_MINUTES = 15
_CHECK_SECONDS = 20
_RETRY_GAP_SECONDS = 60


def enabled() -> bool:
    return os.getenv("START_SCHEDULER_ENABLED", "true").strip().lower() not in (
        "0", "false", "no", "off")


# --------------------------------------------------------------------------- #
#  Stored schedule
# --------------------------------------------------------------------------- #
def _defaults() -> dict:
    return {"enabled": False, "preset": "", "time": DEFAULT_TIME,
            "days": [0, 1, 2, 3, 4], "skip_dates": [],
            #: End-of-day auto square-off used by the SCHEDULED start. Kept
            #: explicit (14:58) so the panel always shows what will be used;
            #: it overrides whatever the saved setup carried.
            "square_off_time": DEFAULT_SQUARE_OFF, "square_off_enabled": True,
            #: After the scheduled (re)start, sync the clients' broadcast.
            "sync_clients": False,
            "last_run": {}}


def get() -> dict:
    data = config_store.load(_KEY)
    out = _defaults()
    if isinstance(data, dict):
        out.update({k: v for k, v in data.items() if k in out})
    return out


def validate(raw: dict) -> dict:
    """Cleaned {enabled, preset, time, days, skip_dates}, or ValueError."""
    clock = config.parse_clock(str(raw.get("time") or DEFAULT_TIME))
    if clock is None:
        raise ValueError("Start time must be HH:MM (24-hour, IST).")
    days = sorted({int(d) for d in (raw.get("days") or [])})
    if any(d < 0 or d > 6 for d in days):
        raise ValueError("Days must be 0 (Mon) to 6 (Sun).")
    skips = []
    for s in raw.get("skip_dates") or []:
        try:
            skips.append(date.fromisoformat(str(s)).isoformat())
        except ValueError:
            raise ValueError(f"Skip date {s!r} must be YYYY-MM-DD.")
    so = config.parse_clock(str(raw.get("square_off_time") or DEFAULT_SQUARE_OFF))
    if so is None:
        raise ValueError("Square-off time must be HH:MM (24-hour, IST).")
    name = str(raw.get("preset") or "")
    on = bool(raw.get("enabled"))
    if on:
        if not name:
            raise ValueError("Pick a saved setup to start.")
        if presets.get(name) is None:
            raise ValueError(f"No saved setup named {name!r}.")
        if not days:
            raise ValueError("Pick at least one day.")
    return {"enabled": on, "preset": name, "time": clock.strftime("%H:%M"),
            "days": days, "skip_dates": sorted(set(skips)),
            "square_off_time": so.strftime("%H:%M"),
            "square_off_enabled": bool(raw.get("square_off_enabled", True)),
            "sync_clients": bool(raw.get("sync_clients", False))}


def save(raw: dict) -> dict:
    clean = validate(raw)
    with _lock:
        cur = get()
        cur.update(clean)
        config_store.save(_KEY, cur)
    return cur


def _record(result: dict) -> None:
    with _lock:
        cur = get()
        cur["last_run"] = result
        config_store.save(_KEY, cur)


# --------------------------------------------------------------------------- #
#  Deciding when
# --------------------------------------------------------------------------- #
def is_trading_day(d: date, sched: dict) -> bool:
    return d.weekday() in sched["days"] and d.isoformat() not in sched["skip_dates"]


def _minutes(t) -> int:
    return t.hour * 60 + t.minute


def due(now: datetime, sched: dict) -> bool:
    """Enabled, a trading day, inside [time, time + LATE_START_MINUTES], and
    not already finished for today."""
    if not sched["enabled"] or not sched["preset"]:
        return False
    if not is_trading_day(now.date(), sched):
        return False
    at = config.parse_clock(sched["time"])
    if at is None:
        return False
    since = _minutes(now.time()) - _minutes(at)
    if not (0 <= since <= LATE_START_MINUTES):
        return False
    last = sched.get("last_run") or {}
    return not (last.get("date") == now.date().isoformat() and last.get("final"))


# --------------------------------------------------------------------------- #
#  Doing it
# --------------------------------------------------------------------------- #
def _admin_user():
    from api.auth import CurrentUser
    admins = user_manager.list_users(role="admin")
    if not admins:
        raise RuntimeError("No admin account exists.")
    a = admins[0]
    return CurrentUser(user_id=a["user_id"], username=a["username"], role="admin",
                       display_name=a.get("display_name", ""))


def _request_from(preset: presets.ControlPreset, sched: dict):
    from api.schemas import StartBotRequest
    return StartBotRequest(
        environment=preset.environment, mode=preset.mode,
        strategy_key=preset.strategy_key, segments=preset.segments,
        symbols=preset.symbols, capital=preset.capital,
        broker=preset.broker if preset.environment == "Live" else None,
        mcx_lots=preset.mcx_lots, min_score=preset.min_score,
        square_off_time=sched.get("square_off_time") or DEFAULT_SQUARE_OFF,
        square_off_enabled=bool(sched.get("square_off_enabled", True)),
        exit_style=preset.exit_style, trail_atr_mult=preset.trail_atr_mult)


def _sync_clients(admin) -> str:
    """Sync the clients' broadcast to the admin's now-running bot. Returns a
    short sentence for the panel; never raises."""
    try:
        from fastapi import HTTPException
        from api.routers import fleet as fleet_router
        try:
            res = fleet_router.sync_broadcast_to_admin(
                fleet_router.SyncFromAdmin(confirm_live=True), admin)
        except HTTPException as exc:
            return f"Clients NOT synced: {exc.detail}"
        if res.get("changed") is False:
            return "Clients were already on the same settings."
        return "Clients synced to the new run."
    except Exception as exc:                  # never undo a good start
        return f"Clients NOT synced: {type(exc).__name__}: {exc}"


def start_now(sched: Optional[dict] = None, restart_running: bool = True) -> dict:
    """One start attempt from the scheduled setup. Returns {ok, message}.
    Never raises.

    `restart_running`: a bot that is still running is stopped and started
    again (the scheduled behaviour). With False it is left untouched."""
    sched = sched or get()
    name = sched.get("preset") or ""
    preset = presets.get(name)
    if preset is None:
        return {"ok": False, "message": f"Saved setup {name!r} no longer exists."}
    try:
        from api import engine_registry
        from api.routers import bot as bot_router
        from fastapi import HTTPException

        admin = _admin_user()
        running = engine_registry.get_engine(admin.username)
        was_running = running is not None and running.state.running
        if was_running:
            if not restart_running:
                return {"ok": True, "already": True,
                        "message": "Bot was already running — left untouched."}
            # Stop EVERY engine of the admin (a strategy board runs several),
            # the same call the Stop button makes.
            engine_registry.stop_engine(admin.username)
        # The setup's per-stock settings are what start_bot reads for this
        # mode, so restore them exactly as loading the setup would.
        presets.apply(name)
        try:
            bot_router.start_bot(_request_from(preset, sched), admin)
        except HTTPException as exc:
            gone = " The running bot had already been stopped." if was_running else ""
            return {"ok": False, "message": f"{exc.detail}{gone}"}
        msg = (f"Stopped the running bot and restarted “{name}”."
               if was_running else f"Started “{name}”.")
        if sched.get("sync_clients"):
            msg += " " + _sync_clients(admin)
        return {"ok": True, "restarted": was_running, "message": msg}
    except Exception as exc:                  # never let the thread die
        return {"ok": False, "message": f"{type(exc).__name__}: {exc}"}


def tick(now: Optional[datetime] = None) -> Optional[dict]:
    """One scheduler check. Returns the recorded result when it acted."""
    now = now or config.now_ist()
    sched = get()
    if not due(now, sched):
        return None
    last = sched.get("last_run") or {}
    today = now.date().isoformat()
    first = last.get("first_at") if last.get("date") == today else None
    attempts = int(last.get("attempts", 0)) if first else 0
    # Pace retries.
    if first and last.get("at"):
        try:
            gap = (now.replace(tzinfo=None)
                   - datetime.fromisoformat(last["at"]).replace(tzinfo=None)
                   ).total_seconds()
            if gap < _RETRY_GAP_SECONDS:
                return None
        except ValueError:
            pass
    res = start_now(sched)
    first = first or now.isoformat(timespec="seconds")
    attempts += 1
    spent = (now.replace(tzinfo=None)
             - datetime.fromisoformat(first).replace(tzinfo=None)
             ).total_seconds() >= RETRY_MINUTES * 60
    out = {"date": today, "at": now.isoformat(timespec="seconds"),
           "first_at": first, "attempts": attempts, "ok": res["ok"],
           "message": res["message"], "preset": sched["preset"],
           "final": bool(res["ok"] or spent)}
    _record(out)
    print(f"[start-scheduler] {today} attempt {attempts}: "
          f"{'OK' if res['ok'] else 'FAILED'} — {res['message']}")
    return out


def status() -> dict:
    sched = get()
    now = config.now_ist()
    return {**sched, "scheduler_enabled": enabled(),
            "today_is_trading_day": is_trading_day(now.date(), sched),
            "server_time_ist": now.strftime("%Y-%m-%d %H:%M:%S"),
            "presets": sorted(presets.load_all().keys())}


def start_background() -> None:
    """Check every 20 s. Hub only — the caller decides. Idempotent."""
    global _thread
    if not enabled() or (_thread is not None and _thread.is_alive()):
        return

    def _loop():
        while True:
            try:
                tick()
            except Exception as exc:          # pragma: no cover - defensive
                print(f"[start-scheduler] check failed: {exc}")
            time.sleep(_CHECK_SECONDS)

    _thread = threading.Thread(target=_loop, daemon=True, name="start-scheduler")
    _thread.start()
