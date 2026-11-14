"""
api/routers/risk.py
LIVE-only risk guardrails — thin wrapper over risk_manager.py's
get_limits()/set_limits(), unchanged. Keyed per logged-in user (Phase 2):
each account reads/writes only its own limits file.

The DAILY LOSS cap is the admin's, not the client's. A client may still tune
their own trades/day, qty/trade, leverage and capital, but `max_daily_loss_*`
sent by a client is ignored — the stored value is kept — so a client can
never loosen or switch off the kill-switch by calling the API directly. The
admin sets it per client through `/risk/admin/clients/{username}`.
"""
from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

import risk_manager
import user_manager
from api.auth import CurrentUser, get_current_user, require_admin
from api.schemas import RiskLimitsRequest

router = APIRouter(prefix="/risk", tags=["risk"])

#: Fields only an admin may change on a client's limits.
ADMIN_ONLY_FIELDS = ("max_daily_loss_cash", "max_daily_loss_pct")


class DailyLossRequest(BaseModel):
    #: Rupees. 0 = no cash cap.
    max_daily_loss_cash: float = Field(0.0, ge=0)
    #: Percent of allocated capital. 0 = no percent cap.
    max_daily_loss_pct: float = Field(0.0, ge=0, le=100)


@router.get("/limits")
def get_limits(user: CurrentUser = Depends(get_current_user)):
    return asdict(risk_manager.get_limits(user.username))


@router.put("/limits")
def set_limits(req: RiskLimitsRequest, user: CurrentUser = Depends(get_current_user)):
    fields = req.model_dump()
    if user.role == "client":
        for name in ADMIN_ONLY_FIELDS:
            fields.pop(name, None)       # keep what the admin stored
    updated = risk_manager.set_limits(user.username, **fields)
    return asdict(updated)


def _client_or_404(username: str) -> None:
    found = user_manager.get_user(username)
    if found is None or found.get("role") != "client":
        raise HTTPException(404, "No such client.")


@router.get("/admin/clients/{username}")
def get_client_limits(username: str, _: CurrentUser = Depends(require_admin)):
    _client_or_404(username)
    return asdict(risk_manager.get_limits(username))


@router.put("/admin/clients/{username}")
def set_client_daily_loss(username: str, req: DailyLossRequest,
                          _: CurrentUser = Depends(require_admin)):
    """Admin sets one client's daily-loss kill-switch. Only these two fields
    are touched; the client's own trades/qty/leverage settings are kept."""
    _client_or_404(username)
    return asdict(risk_manager.set_limits(username, **req.model_dump()))
