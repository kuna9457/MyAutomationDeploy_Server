"""
api/routers/tickdata.py
ADMIN-ONLY control + download for the live tick recorder (tick_recorder.py).

Own Start/Stop, separate from the trading bot's. Nothing here touches an engine,
a strategy or the broadcast. Mounted on the hub only (see api/main.py).
"""
from __future__ import annotations

import os
from datetime import date as _date

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

import tick_export
import tick_recorder
from api.auth import CurrentUser, require_admin

router = APIRouter(prefix="/tickdata", tags=["tickdata"])


class TickSettings(BaseModel):
    max_mb: int


class TickSymbols(BaseModel):
    symbols: list[str]


def _valid_date(text: str) -> str:
    try:
        return _date.fromisoformat(text).isoformat()
    except ValueError:
        raise HTTPException(400, "date must be YYYY-MM-DD.")


@router.get("/status")
def status(_: CurrentUser = Depends(require_admin)):
    return tick_recorder.recorder.status()


@router.post("/start")
def start(_: CurrentUser = Depends(require_admin)):
    try:
        return tick_recorder.recorder.start()
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))


@router.post("/stop")
def stop(_: CurrentUser = Depends(require_admin)):
    return tick_recorder.recorder.stop()


@router.put("/settings")
def settings(req: TickSettings, _: CurrentUser = Depends(require_admin)):
    try:
        tick_recorder.recorder.set_max_mb(req.max_mb)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return tick_recorder.recorder.status()


@router.get("/instruments")
def instruments(_: CurrentUser = Depends(require_admin)):
    """Every stock the recorder can subscribe to (Indian equity + MCX)."""
    import config
    return [{"symbol": i.symbol, "segment": i.segment.value,
             "name": getattr(i, "name", "") or i.symbol}
            for i in config.ALL_INSTRUMENTS
            if i.segment != config.Segment.US_EQUITY]


@router.put("/symbols")
def symbols(req: TickSymbols, _: CurrentUser = Depends(require_admin)):
    """Choose the stocks to record — independent of the bot's. Applied live to
    a running recorder; refused beyond the safe limit."""
    try:
        return tick_recorder.recorder.set_symbols(req.symbols)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@router.get("/download")
def download(date: str, symbol: str = "", format: str = "xlsx",
             _: CurrentUser = Depends(require_admin)):
    """One date as Excel (xlsx) or CSV. `symbol` limits it to one stock."""
    date = _valid_date(date)
    kind = format.lower()
    if kind not in ("xlsx", "csv"):
        raise HTTPException(400, "format must be xlsx or csv.")
    rec = tick_recorder.recorder
    summary = [e for e in rec.usage(max_age=0) if e.get("date") == date]
    if not summary:
        raise HTTPException(404, f"No ticks stored for {date}.")
    symbol = symbol.strip()
    if symbol and not any(e.get("symbol") == symbol for e in summary):
        raise HTTPException(404, f"No ticks stored for {symbol} on {date}.")
    try:
        if kind == "xlsx":
            path = tick_export.build_xlsx(rec.store, date, symbol or None, summary)
            media = tick_export.XLSX_MEDIA
        else:
            path, media = tick_export.build_csv(rec.store, date, symbol or None)
    except ValueError as exc:
        raise HTTPException(413, str(exc))
    except Exception as exc:
        raise HTTPException(500, f"Export failed: {exc}")
    return FileResponse(path, media_type=media,
                        filename=tick_export.filename(date, symbol or None, kind),
                        background=BackgroundTask(_remove, path))


@router.delete("/{date}")
def delete_date(date: str, _: CurrentUser = Depends(require_admin)):
    """Free space by removing one stored date."""
    date = _valid_date(date)
    rec = tick_recorder.recorder
    try:
        removed = rec.store.delete_date(date)
    except Exception as exc:
        raise HTTPException(500, f"Could not delete: {exc}")
    rec._usage_cache = (0.0, [])
    return {"ok": True, "removed_chunks": removed, **rec.status()}


def _remove(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass
