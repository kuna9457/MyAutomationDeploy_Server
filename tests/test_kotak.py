"""Kotak Neo live trading: TOTP+MPIN login, session reuse, and the broker.

No network and no real SDK: a fake `neo_api_client` module is installed for
every test, shaped after kotakneoapi 3.0.x (same method names, same response
bodies as Kotak's published samples). What these pin:

  * the TOTP and MPIN are used for the login call and never land in the
    stored session;
  * a stored session is restored onto a fresh client and validated before
    the engine is handed a live broker (a dead one falls back to Simulated,
    which engine.start() then refuses for Live);
  * orders go out as NSE cash / MIS with Kotak's own codes, and a `stat`
    error body is a FAILED order even though no exception was raised;
  * MCX is refused, never guessed;
  * get_position only ever reports FLAT when Kotak shows the symbol traded and
    net zero — never for a missing row, which would skip a real exit.
"""
from __future__ import annotations

import json
import sys
import types

import pytest

import broker_api
import config
import kotak_auth
from config import Broker, Environment, Instrument, Segment

RELIANCE = Instrument("RELIANCE", Segment.EQUITY, "NSE_EQ|INE002A01018", 1, 0.05, 1300.0)
CRUDE = Instrument("CRUDEOIL", Segment.MCX, "MCX_FO|999", 100, 1.0, 6000.0)

OK = {"stat": "Ok", "stCode": 200}


class FakeCfg:
    def __init__(self):
        for f in kotak_auth._SESSION_FIELDS:
            setattr(self, f, None)
        self.consumer_key = None


class FakeNeo:
    """Class-level knobs so a test can script the broker before the code under
    test constructs its own client."""
    instances: list["FakeNeo"] = []
    login_resp: dict = {}
    validate_resp: dict = {}
    limits_resp: dict = {}
    place_resp: dict = {}
    trades_resp: dict = {}
    positions_resp: dict = {}
    modify_resp: dict = {}
    cancel_resp: dict = {}

    def __init__(self, consumer_key=None, environment="prod", **_kw):
        self.configuration = FakeCfg()
        self.configuration.consumer_key = consumer_key
        self.environment = environment
        self.calls: list[tuple[str, dict]] = []
        FakeNeo.instances.append(self)

    def totp_login(self, mobile_number=None, ucc=None, totp=None):
        self.calls.append(("totp_login", {"mobile_number": mobile_number,
                                          "ucc": ucc, "totp": totp}))
        d = (self.login_resp or {}).get("data")
        if isinstance(d, dict):
            self.configuration.view_token = d.get("token")
            self.configuration.sid = d.get("sid")
        return self.login_resp

    def totp_validate(self, mpin=None):
        self.calls.append(("totp_validate", {"mpin": mpin}))
        d = (self.validate_resp or {}).get("data")
        if isinstance(d, dict):
            c = self.configuration
            c.edit_token, c.edit_sid = d.get("token"), d.get("sid")
            c.edit_rid, c.base_url = d.get("rid"), d.get("baseUrl")
            c.data_center = d.get("dataCenter")
        return self.validate_resp

    def limits(self):
        self.calls.append(("limits", {}))
        return self.limits_resp

    def place_order(self, **kw):
        self.calls.append(("place_order", kw))
        return self.place_resp

    def trade_report(self):
        return self.trades_resp

    def positions(self):
        return self.positions_resp

    def modify_order(self, **kw):
        self.calls.append(("modify_order", kw))
        return self.modify_resp

    def cancel_order(self, order_id, amo="NO", isVerify=False):
        self.calls.append(("cancel_order", {"order_id": order_id}))
        return self.cancel_resp


@pytest.fixture(autouse=True)
def fake_sdk(monkeypatch):
    FakeNeo.instances = []
    FakeNeo.login_resp = {"data": {"token": "VIEW", "sid": "S1", "ucc": "AB123",
                                   "greetingName": "Asha", "kType": "View"}}
    FakeNeo.validate_resp = {"data": {"token": "TRADE", "sid": "S2", "rid": "R",
                                      "baseUrl": "https://cis.kotaksecurities.com",
                                      "dataCenter": "gdc", "kType": "Trade"}}
    FakeNeo.limits_resp = {**OK, "Net": "25000.50"}
    FakeNeo.place_resp = {**OK, "nOrdNo": "260101000001"}
    FakeNeo.trades_resp = {**OK, "data": []}
    FakeNeo.positions_resp = {**OK, "data": []}
    FakeNeo.modify_resp = dict(OK)
    FakeNeo.cancel_resp = {**OK, "result": "x"}
    mod = types.ModuleType("neo_api_client")
    mod.NeoAPI = FakeNeo
    monkeypatch.setitem(sys.modules, "neo_api_client", mod)
    yield


def _session() -> str:
    res = kotak_auth.login("CK", "9876543210", "AB123", "123456", "1234")
    assert res["ok"], res
    return res["session"]


def _broker() -> broker_api.KotakNeoBroker:
    b = broker_api.KotakNeoBroker(access_token=_session(), api_key="CK")
    assert b.connect()
    return b


def _last_client() -> FakeNeo:
    return FakeNeo.instances[-1]


# --------------------------------------------------------------------------- #
#  Login + session
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("raw,want", [
    ("9876543210", "+919876543210"),
    ("+91 98765-43210", "+919876543210"),
    ("919876543210", "+919876543210"),
    ("12345", ""),
    ("", ""),
])
def test_mobile_is_normalised_to_kotak_format(raw, want):
    assert kotak_auth.normalize_mobile(raw) == want


def test_login_opens_a_trade_session_and_never_stores_the_factors():
    res = kotak_auth.login("CK", "9876543210", "AB123", "654321", "9137")
    assert res["ok"] and res["user_name"] == "Asha"
    client = _last_client()
    assert client.configuration.consumer_key == "CK"
    assert client.calls[0] == ("totp_login", {"mobile_number": "+919876543210",
                                              "ucc": "AB123", "totp": "654321"})
    assert client.calls[1] == ("totp_validate", {"mpin": "9137"})
    sess = json.loads(res["session"])
    assert sess["edit_token"] == "TRADE" and sess["edit_sid"] == "S2"
    assert "654321" not in res["session"] and "9137" not in res["session"]


def test_malformed_factors_are_refused_before_any_network_call():
    assert not kotak_auth.login("CK", "9876543210", "AB123", "12ab56", "1234")["ok"]
    assert not kotak_auth.login("CK", "9876543210", "AB123", "123456", "")["ok"]
    assert not kotak_auth.login("CK", "bad", "AB123", "123456", "1234")["ok"]
    assert FakeNeo.instances == []


def test_a_rejected_totp_reports_kotaks_own_message():
    FakeNeo.login_resp = {"error": [{"code": "400", "message": "Invalid TOTP"}]}
    res = kotak_auth.login("CK", "9876543210", "AB123", "123456", "1234")
    assert not res["ok"] and "Invalid TOTP" in res["error"]
    # MPIN never sent when step 1 failed.
    assert [c[0] for c in _last_client().calls] == ["totp_login"]


def test_a_rejected_mpin_fails_the_login():
    FakeNeo.validate_resp = {"error": [{"code": "400", "message": "Invalid MPIN"}]}
    res = kotak_auth.login("CK", "9876543210", "AB123", "123456", "1234")
    assert not res["ok"] and "Invalid MPIN" in res["error"]


def test_a_stored_session_is_restored_onto_a_fresh_client():
    sess = _session()
    n = len(FakeNeo.instances)
    client = kotak_auth.client_from_session("CK", sess)
    assert len(FakeNeo.instances) == n + 1          # a NEW client, no login
    assert client.calls == []
    assert client.configuration.consumer_key == "CK"
    assert client.configuration.edit_token == "TRADE"
    assert client.configuration.base_url == "https://cis.kotaksecurities.com"
    assert kotak_auth.client_from_session("CK", "") is None
    assert kotak_auth.client_from_session("", sess) is None


def test_check_session_reads_funds_and_flags_an_expired_session():
    sess = _session()
    assert kotak_auth.check_session("CK", sess) == {
        "ok": True, "available_funds": 25000.5, "error": ""}
    FakeNeo.limits_resp = {"stat": "Not_Ok", "errMsg": "Invalid session"}
    r = kotak_auth.check_session("CK", sess)
    assert not r["ok"] and "Invalid session" in r["error"]


def test_missing_sdk_is_a_clear_error_not_a_crash(monkeypatch):
    monkeypatch.setitem(sys.modules, "neo_api_client", None)
    res = kotak_auth.login("CK", "9876543210", "AB123", "123456", "1234")
    assert not res["ok"] and "pip install kotakneoapi" in res["error"]
    assert not kotak_auth.sdk_installed()


def test_admin_session_round_trips_through_dotenv(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("")
    monkeypatch.setattr(kotak_auth, "find_dotenv", lambda: str(env))
    for k in (kotak_auth.SESSION_ENV, kotak_auth.CONSUMER_KEY_ENV,
              kotak_auth.MOBILE_ENV, kotak_auth.UCC_ENV):
        monkeypatch.delenv(k, raising=False)
    kotak_auth.save_admin_setup("CK", "+919876543210", "AB123")
    sess = _session()
    kotak_auth.save_admin_session(sess)
    assert kotak_auth.get_admin_setup() == ("CK", "+919876543210", "AB123")
    assert kotak_auth.get_admin_session() == sess
    assert '"edit_token"' not in env.read_text()      # stored base64'd
    kotak_auth.clear_admin_session()
    assert kotak_auth.get_admin_session() == ""


# --------------------------------------------------------------------------- #
#  The broker
# --------------------------------------------------------------------------- #
def test_connect_validates_the_session_first():
    sess = _session()
    FakeNeo.limits_resp = {"stat": "Not_Ok", "errMsg": "session expired"}
    assert not broker_api.KotakNeoBroker(access_token=sess, api_key="CK").connect()
    assert not broker_api.KotakNeoBroker(access_token="", api_key="CK").connect()


def test_make_broker_returns_kotak_or_falls_back_to_simulated():
    sess = _session()
    b = broker_api.make_broker(Environment.LIVE, Broker.KOTAK,
                               access_token=sess, api_key="CK")
    assert isinstance(b, broker_api.KotakNeoBroker)
    FakeNeo.limits_resp = {"stat": "Not_Ok"}
    b = broker_api.make_broker(Environment.LIVE, Broker.KOTAK,
                               access_token=sess, api_key="CK")
    # engine.start() refuses Live on this — see test_engine startup tests.
    assert isinstance(b, broker_api.SimulatedBroker)


def test_market_order_goes_out_as_nse_cash_mis():
    b = _broker()
    res = b.place_market_order(RELIANCE, "BUY", 7, ref_price=1301.2)
    assert res.ok and res.order_id == "260101000001" and res.filled_price == 1301.2
    name, kw = _last_client().calls[-1]
    assert name == "place_order"
    assert kw["exchange_segment"] == "nse_cm" and kw["product"] == "MIS"
    assert kw["order_type"] == "MKT" and kw["price"] == "0"
    assert kw["trading_symbol"] == "RELIANCE-EQ"
    assert kw["transaction_type"] == "B" and kw["quantity"] == "7"
    assert kw["validity"] == "DAY" and kw["amo"] == "NO"


def test_an_error_body_is_a_failed_order_even_without_an_exception():
    b = _broker()
    FakeNeo.place_resp = {"stat": "Not_Ok", "stCode": 1009,
                          "errMsg": "Insufficient funds"}
    res = b.place_market_order(RELIANCE, "SELL", 1, ref_price=1300)
    assert not res.ok and res.message == "Insufficient funds"
    FakeNeo.place_resp = dict(OK)       # "Ok" but no order number
    assert not b.place_market_order(RELIANCE, "SELL", 1).ok


def test_limit_price_is_snapped_to_the_tick_grid():
    b = _broker()
    res = b.place_limit_order(RELIANCE, "BUY", 2, 1300.12, ref_price=1300.2)
    assert res.ok and res.filled_price == 1300.12
    kw = _last_client().calls[-1][1]
    assert kw["order_type"] == "L" and kw["price"] == "1300.10"


def test_mcx_is_refused_and_nothing_is_sent():
    b = _broker()
    before = len(_last_client().calls)
    res = b.place_market_order(CRUDE, "BUY", 1, ref_price=6000)
    assert not res.ok and "not supported" in res.message
    assert len(_last_client().calls) == before


def test_confirm_fill_is_the_vwap_of_that_order_only():
    b = _broker()
    FakeNeo.trades_resp = {**OK, "data": [
        {"nOrdNo": "A", "avgPrc": "100.00", "fldQty": 3, "trdSym": "RELIANCE-EQ", "trnsTp": "B"},
        {"nOrdNo": "A", "avgPrc": "101.00", "fldQty": 1, "trdSym": "RELIANCE-EQ", "trnsTp": "B"},
        {"nOrdNo": "B", "avgPrc": "999.00", "fldQty": 9, "trdSym": "RELIANCE-EQ", "trnsTp": "B"},
    ]}
    assert b.confirm_fill("A", 4, timeout=0) == (100.25, 4)
    assert b.confirm_fill("Z", 1, timeout=0) is None


def test_unreadable_trade_book_keeps_the_assumed_price():
    b = _broker()
    FakeNeo.trades_resp = {"stat": "Not_Ok", "errMsg": "OMS down"}
    assert b.confirm_fill("A", 1, timeout=0) is None


def test_find_exit_fill_takes_the_latest_exit_order():
    b = _broker()
    FakeNeo.trades_resp = {**OK, "data": [
        {"nOrdNo": "E1", "avgPrc": "95", "fldQty": 2, "trdSym": "RELIANCE-EQ",
         "trnsTp": "S", "hsUpTm": "2026/11/02 10:00:00"},
        {"nOrdNo": "E2", "avgPrc": "97", "fldQty": 2, "trdSym": "RELIANCE-EQ",
         "trnsTp": "S", "hsUpTm": "2026/11/02 14:00:00"},
        {"nOrdNo": "X", "avgPrc": "50", "fldQty": 2, "trdSym": "TCS-EQ",
         "trnsTp": "S", "hsUpTm": "2026/11/02 15:00:00"},
    ]}
    assert b.find_exit_fill(RELIANCE, "SELL") == 97.0
    assert b.find_exit_fill(RELIANCE, "BUY") is None


def test_available_funds_is_kotaks_net():
    assert _broker().available_funds() == 25000.5


def _pos(**kw):
    row = {"trdSym": "RELIANCE-EQ", "exSeg": "nse_cm", "cfBuyQty": "0",
           "cfSellQty": "0", "flBuyQty": "0", "flSellQty": "0"}
    row.update(kw)
    return row


def test_position_reports_flat_only_when_traded_and_net_zero():
    b = _broker()
    FakeNeo.positions_resp = {**OK, "data": [_pos(flBuyQty="5", flSellQty="5")]}
    assert b.get_position(RELIANCE)["quantity"] == 0
    # Still open -> unknown to us (no LTP), so the engine keeps its own books.
    FakeNeo.positions_resp = {**OK, "data": [_pos(flBuyQty="5")]}
    assert b.get_position(RELIANCE) is None
    # No row at all is NOT flat — that would skip a real exit.
    FakeNeo.positions_resp = {**OK, "data": [_pos(trdSym="TCS-EQ", flBuyQty="1", flSellQty="1")]}
    assert b.get_position(RELIANCE) is None
    FakeNeo.positions_resp = {"stat": "Not_Ok"}
    assert b.get_position(RELIANCE) is None


def test_protective_stop_is_a_resting_sl_m_on_the_exit_side():
    b = _broker()
    FakeNeo.place_resp = {**OK, "nOrdNo": "SL1"}
    ok, pid, msg = b.place_oco_exit(RELIANCE, "BUY", 4, 1287.33, 1330.0, 1300.0)
    assert ok and pid == "order:SL1" and msg == ""
    kw = _last_client().calls[-1][1]
    assert kw["order_type"] == "SL-M" and kw["transaction_type"] == "S"
    assert kw["trigger_price"] == "1287.35" and kw["price"] == "0"
    assert kw["quantity"] == "4"

    ok, pid2, _ = b.modify_oco_exit(RELIANCE, "BUY", 4, 1295.0, 1330.0, 1300.0, pid)
    assert ok and pid2 == pid
    name, kw = _last_client().calls[-1]
    assert name == "modify_order" and kw["order_id"] == "SL1"
    assert kw["trigger_price"] == "1295.00" and kw["order_type"] == "SL-M"

    assert b.cancel_oco_exit(pid)
    assert _last_client().calls[-1] == ("cancel_order", {"order_id": "SL1"})


def test_a_rejected_modify_keeps_the_old_stop():
    b = _broker()
    FakeNeo.modify_resp = {"stat": "Not_Ok", "errMsg": "order is completed",
                           "stCode": 1021}
    ok, pid, msg = b.modify_oco_exit(RELIANCE, "BUY", 4, 1295, 1330, 1300, "order:SL1")
    assert not ok and pid == "order:SL1" and "completed" in msg
    FakeNeo.cancel_resp = {"stat": "Not_Ok", "stCode": 1021}
    assert not b.cancel_oco_exit("order:SL1")


def test_admin_status_light(monkeypatch):
    sess = _session()
    monkeypatch.setattr(config, "KOTAK_NEO_CONSUMER_KEY", "CK")
    monkeypatch.setattr(config, "KOTAK_NEO_SESSION", sess)
    for name in ("has_upstox_live", "has_dhan", "has_zerodha"):
        monkeypatch.setattr(config, name, lambda: False)
    st = broker_api.check_broker_status()["Kotak Neo"]
    assert st["ok"] is True and "25,000" in st["detail"]
    monkeypatch.setattr(config, "KOTAK_NEO_SESSION", "")
    assert broker_api.check_broker_status()["Kotak Neo"]["ok"] is False


def test_client_start_preflight_understands_a_kotak_session():
    from api.routers import bot
    sess = _session()
    assert bot._token_is_live("Kotak Neo", sess, "CK")
    FakeNeo.limits_resp = {"stat": "Not_Ok", "errMsg": "Invalid session"}
    assert not bot._token_is_live("Kotak Neo", sess, "CK")
    assert "Kotak Neo" in bot._CLIENT_LIVE_BROKERS
