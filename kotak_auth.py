"""
kotak_auth.py
Kotak Neo Trade API login, mirroring kite_auth.py / upstox_auth.py so the
three brokers refresh the same way.

Kotak has no OAuth redirect. A session is opened with two factors, both typed
by the account holder at login time:

    1. totp_login(mobile, ucc, totp)  -> a VIEW token (read-only)
    2. totp_validate(mpin)            -> a TRADE token (can place orders)

What is stored, and what is NOT:

  * STORED (encrypted for a client, in .env for the admin): the Neo app's
    consumer key, the registered mobile number and the UCC. None of these can
    open a session on their own.
  * STORED: the resulting session (trade token + sid + the account's own API
    host). Like a Kite access token it is good for the trading day only, so
    logging in again each morning is part of the normal routine.
  * NEVER STORED: the TOTP code or the MPIN. They are used once, for the one
    login request, and dropped. Saving the MPIN or the TOTP secret would let
    this server log in as the client unattended; Kotak's own SDK deliberately
    does not automate that factor and neither does this.

SDK: `pip install kotakneoapi` (imports as `neo_api_client`, v3). The legacy
GitHub package `kotak-neo-api-v2` is archived and is not used.
"""
from __future__ import annotations

import base64
import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Optional

try:
    from dotenv import find_dotenv, set_key, unset_key
except Exception:  # dotenv is optional
    find_dotenv = None
    set_key = None
    unset_key = None


ENVIRONMENT = "prod"

CONSUMER_KEY_ENV = "KOTAK_NEO_CONSUMER_KEY"
MOBILE_ENV = "KOTAK_NEO_MOBILE"
UCC_ENV = "KOTAK_NEO_UCC"
SESSION_ENV = "KOTAK_NEO_SESSION"

# The NeoUtility attributes a REST call reads after totp_validate(). Restoring
# exactly these onto a fresh client is what lets the engine reuse a session
# opened from the UI without asking for the TOTP again.
_SESSION_FIELDS = ("edit_token", "edit_sid", "edit_rid", "base_url",
                   "data_center", "ucc", "sid", "view_token")

_MOBILE_RE = re.compile(r"^\+\d{11,13}$")


class SdkMissing(RuntimeError):
    """The kotakneoapi package is not installed on this server."""


# -- small helpers ------------------------------------------------------------ #
def _env(key: str) -> str:
    return (os.getenv(key, "") or "").strip()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_ok(resp: Any) -> bool:
    """Kotak's success marker. Its REST layer answers HTTP 200 with an error
    body often enough that the status code alone means nothing; `stat` is the
    field every endpoint carries ("Ok" / "ok" on success, "Not_Ok" on failure)."""
    return isinstance(resp, dict) and str(resp.get("stat", "")).lower() == "ok"


def error_text(resp: Any, default: str = "Kotak rejected the request.") -> str:
    """One human sentence out of the several error shapes the SDK returns:
    {"error": [{"message"}]}, {"Error": exc}, {"Error Message": str},
    {"errMsg": str}, {"message": str}."""
    if not isinstance(resp, dict):
        return default
    errs = resp.get("error")
    if isinstance(errs, list) and errs:
        first = errs[0]
        if isinstance(first, dict) and first.get("message"):
            return str(first["message"])
    if errs and not isinstance(errs, list):
        return str(errs)
    for key in ("errMsg", "Error Message", "Error", "message", "emsg"):
        if resp.get(key):
            return str(resp[key])
    return default


def normalize_mobile(raw: str) -> str:
    """'+91XXXXXXXXXX'. Accepts a bare 10-digit Indian number or one with a
    91/+91 prefix, with or without spaces/dashes. Returns "" when it can't be
    made into that shape — the caller reports it rather than sending junk."""
    digits = re.sub(r"[\s\-()]", "", raw or "")
    if re.fullmatch(r"\d{10}", digits):
        digits = "+91" + digits
    elif re.fullmatch(r"91\d{10}", digits):
        digits = "+" + digits
    return digits if _MOBILE_RE.fullmatch(digits) else ""


def mask_mobile(mobile: str) -> str:
    return f"{mobile[:3]}******{mobile[-3:]}" if len(mobile) >= 8 else ""


# -- identity (mobile + UCC) -------------------------------------------------- #
# A client's Kotak setup reuses the generic encrypted credential slot in
# user_manager: api_key <- consumer key, api_secret <- this packed identity.
# That keeps every existing per-client path (start, auto-start, delete) working
# unchanged; only this module knows what is inside the "secret".
def pack_identity(mobile: str, ucc: str) -> str:
    return json.dumps({"mobile": mobile, "ucc": ucc}, separators=(",", ":"))


def unpack_identity(packed: str) -> tuple[str, str]:
    try:
        d = json.loads(packed or "")
        return str(d.get("mobile", "")), str(d.get("ucc", ""))
    except (ValueError, AttributeError):
        return "", ""


# -- session (de)serialisation ----------------------------------------------- #
def dump_session(client: Any) -> str:
    cfg = client.configuration
    data = {f: getattr(cfg, f, None) for f in _SESSION_FIELDS}
    data["issued_at"] = _now()
    return json.dumps(data, separators=(",", ":"))


def load_session(session: str) -> dict:
    try:
        d = json.loads(session or "")
        return d if isinstance(d, dict) else {}
    except ValueError:
        return {}


def sdk_installed() -> bool:
    try:
        _sdk()
        return True
    except SdkMissing:
        return False


def _sdk():
    try:
        from neo_api_client import NeoAPI  # type: ignore
    except Exception as exc:
        raise SdkMissing(
            "Kotak Neo SDK not installed on this server — run "
            "`pip install kotakneoapi` and restart the backend.") from exc
    return NeoAPI


def client_from_session(consumer_key: str, session: str) -> Optional[Any]:
    """A NeoAPI client carrying a previously opened session, or None when the
    session is empty/malformed. Raises SdkMissing if the SDK isn't installed."""
    data = load_session(session)
    if not (consumer_key and data.get("edit_token") and data.get("edit_sid")):
        return None
    NeoAPI = _sdk()
    client = NeoAPI(consumer_key=consumer_key, environment=ENVIRONMENT)
    cfg = client.configuration
    for f in _SESSION_FIELDS:
        if data.get(f) is not None:
            setattr(cfg, f, data[f])
    return client


# -- the two calls the UI makes ---------------------------------------------- #
def login(consumer_key: str, mobile: str, ucc: str, totp: str, mpin: str) -> dict:
    """TOTP login + MPIN validate. Returns {ok, session, user_name, error}.
    Never raises. Neither factor is kept anywhere after this returns."""
    if not consumer_key:
        return {"ok": False, "error": "Consumer key is missing — save your Kotak setup first."}
    mobile = normalize_mobile(mobile)
    if not mobile:
        return {"ok": False, "error": "Mobile number must be your 10-digit registered number."}
    if not (ucc or "").strip():
        return {"ok": False, "error": "UCC is missing — save your Kotak setup first."}
    totp = (totp or "").strip()
    mpin = (mpin or "").strip()
    if not re.fullmatch(r"\d{6}", totp):
        return {"ok": False, "error": "TOTP must be the 6-digit code from your authenticator app."}
    if not re.fullmatch(r"\d{4,6}", mpin):
        return {"ok": False, "error": "MPIN must be 4-6 digits."}
    try:
        NeoAPI = _sdk()
    except SdkMissing as exc:
        return {"ok": False, "error": str(exc)}
    try:
        client = NeoAPI(consumer_key=consumer_key, environment=ENVIRONMENT)
        r1 = client.totp_login(mobile_number=mobile, ucc=ucc.strip(), totp=totp)
        d1 = r1.get("data") if isinstance(r1, dict) else None
        if not (isinstance(d1, dict) and d1.get("token")):
            return {"ok": False, "error": "TOTP login failed: " + error_text(r1)
                    + " (a TOTP is only valid ~30s — use a fresh one)."}
        r2 = client.totp_validate(mpin=mpin)
        d2 = r2.get("data") if isinstance(r2, dict) else None
        if not (isinstance(d2, dict) and d2.get("token")):
            return {"ok": False, "error": "MPIN validation failed: " + error_text(r2)}
    except Exception as exc:
        return {"ok": False, "error": f"Kotak login error: {exc}"}
    return {"ok": True, "session": dump_session(client),
            "user_name": str(d1.get("greetingName") or d1.get("ucc") or ucc),
            "error": ""}


def check_session(consumer_key: str, session: str) -> dict:
    """Cheap read-only validity probe: a limits() call on the stored session.
    Returns {ok, available_funds, error}. Never raises."""
    if not session:
        return {"ok": False, "error": "Not logged in."}
    try:
        client = client_from_session(consumer_key, session)
    except SdkMissing as exc:
        return {"ok": False, "error": str(exc)}
    if client is None:
        return {"ok": False, "error": "Stored session is incomplete — log in again."}
    try:
        resp = client.limits()
    except Exception as exc:
        return {"ok": False, "error": f"Network error: {exc}"}
    if not is_ok(resp):
        return {"ok": False, "error": "Session expired or invalid — log in again. ("
                + error_text(resp) + ")"}
    return {"ok": True, "available_funds": _float(resp.get("Net")), "error": ""}


def _float(v: Any) -> Optional[float]:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# -- the admin's .env-backed setup --------------------------------------------- #
def _encode_session(session: str) -> str:
    return base64.urlsafe_b64encode(session.encode("utf-8")).decode("ascii")


def decode_session(stored: str) -> str:
    """The .env holds the session base64'd (JSON quotes and .env quoting do not
    mix well). A raw JSON value is accepted too."""
    stored = (stored or "").strip()
    if not stored or stored.startswith("{"):
        return stored
    try:
        return base64.urlsafe_b64decode(stored.encode("ascii")).decode("utf-8")
    except Exception:
        return ""


def get_admin_setup() -> tuple[str, str, str]:
    """(consumer_key, mobile, ucc) from the environment."""
    return _env(CONSUMER_KEY_ENV), _env(MOBILE_ENV), _env(UCC_ENV)


def get_admin_session() -> str:
    return decode_session(_env(SESSION_ENV))


def _dotenv_path() -> str:
    if not (set_key and find_dotenv):
        raise RuntimeError("python-dotenv not available")
    path = find_dotenv() or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        open(path, "a").close()
    return path


def save_admin_setup(consumer_key: str, mobile: str, ucc: str) -> None:
    path = _dotenv_path()
    for key, val in ((CONSUMER_KEY_ENV, consumer_key), (MOBILE_ENV, mobile),
                     (UCC_ENV, ucc)):
        set_key(path, key, val)
        os.environ[key] = val
    # New identity -> the old session belongs to someone/something else.
    clear_admin_session()


def save_admin_session(session: str) -> None:
    path = _dotenv_path()
    enc = _encode_session(session)
    set_key(path, SESSION_ENV, enc)
    os.environ[SESSION_ENV] = enc


def clear_admin_session() -> None:
    os.environ.pop(SESSION_ENV, None)
    try:
        path = _dotenv_path()
        if unset_key:
            unset_key(path, SESSION_ENV)
    except Exception:
        pass
