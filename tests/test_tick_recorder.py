"""Tick Data recorder: parsing, date-wise storage, the space cap, the export,
and — most important — that listening can never disturb the live feed."""
import csv
import os
import zipfile
from datetime import datetime

import pytest

import config
import data_feed
import tick_export
import tick_recorder as tr


# --------------------------------------------------------------------------- #
#  Fixtures
# --------------------------------------------------------------------------- #
class MemStore:
    """The same interface as MongoStore, in memory."""

    def __init__(self):
        self.docs = []
        self.fail = False

    def ping(self):
        pass

    def insert(self, docs):
        if self.fail:
            raise RuntimeError("mongo down")
        self.docs.extend(docs)

    def usage(self):
        led = {}
        for d in self.docs:
            e = led.setdefault((d["date"], d["symbol"]), {
                "date": d["date"], "symbol": d["symbol"], "n": 0, "bytes": 0,
                "chunks": 0, "t0": d["t0"], "t1": d["t1"]})
            e["n"] += d["n"]
            e["bytes"] += d["bytes"]
            e["chunks"] += 1
            e["t0"] = min(e["t0"], d["t0"])
            e["t1"] = max(e["t1"], d["t1"])
        return list(led.values())

    def delete_date(self, date):
        n = sum(1 for d in self.docs if d["date"] == date)
        self.docs = [d for d in self.docs if d["date"] != date]
        return n

    def chunks(self, date, symbol=None):
        for d in sorted((d for d in self.docs if d["date"] == date
                         and (not symbol or d["symbol"] == symbol)),
                        key=lambda d: (d["symbol"], d["t0"])):
            yield d["symbol"], tr.unpack(d["data"])


@pytest.fixture
def rec(monkeypatch):
    mem = {}
    monkeypatch.setattr(tr.config_store, "load", lambda k: dict(mem.get(k, {})))
    monkeypatch.setattr(tr.config_store, "save", lambda k, v: mem.__setitem__(k, v))
    monkeypatch.setattr(tr.config, "now_ist", lambda: datetime(2026, 12, 22, 10, 0))
    r = tr.TickRecorder(store=MemStore())
    yield r
    data_feed.remove_message_tap(r._tap)


def ms(h, m, s=0, day=22):
    return int(datetime(2026, 12, day, h, m, s, tzinfo=tr.IST).timestamp() * 1000)


def msg(key, ltp, ltt, vtt="1000", kind="live_feed"):
    return {"type": kind, "feeds": {key: {"fullFeed": {"marketFF": {
        "ltpc": {"ltp": ltp, "ltt": str(ltt), "ltq": "5", "cp": 98.0},
        "marketLevel": {"bidAskQuote": [
            {"bidP": 99.5, "bidQ": "10", "askP": 100.5, "askQ": "20"},
            {"bidP": 99.4, "bidQ": "30"}]},
        "vtt": vtt, "atp": 99.1, "oi": "0", "tbq": 500.0, "tsq": 400.0}}}}}


KEYS = {"K1": "INFY", "K2": "TCS"}


def feed_in(r, *messages):
    r._armed = True
    for m in messages:
        r._tap(m, KEYS)
    while not r._q.empty():
        r._process(r._q.get_nowait())


# --------------------------------------------------------------------------- #
#  Parsing
# --------------------------------------------------------------------------- #
def test_row_reads_string_integers_depth_and_missing_fields():
    row = tr.tick_row(msg("K1", 100.25, ms(9, 15))["feeds"]["K1"], 123)
    cols = dict(zip(tr.COLUMNS, row))
    assert cols["ts"] == ms(9, 15) and cols["recv"] == 123
    assert cols["ltp"] == 100.25 and cols["ltq"] == 5 and cols["cp"] == 98
    assert cols["vtt"] == 1000 and cols["tbq"] == 500
    assert cols["b1p"] == 99.5 and cols["b1q"] == 10
    assert cols["a1p"] == 100.5 and cols["a1q"] == 20
    assert cols["b2p"] == 99.4 and cols["a2p"] is None      # absent -> blank
    assert cols["b5p"] is None
    assert len(row) == len(tr.COLUMNS) == len(tr.HEADERS)


def test_row_without_a_price_is_skipped():
    assert tr.tick_row({"fullFeed": {"marketFF": {}}}, 1) is None
    assert tr.tick_row("junk", 1) is None


def test_pack_roundtrip():
    rows = [[1, 2, 3.5, None]]
    assert tr.unpack(tr.pack(rows)) == rows


# --------------------------------------------------------------------------- #
#  Capture
# --------------------------------------------------------------------------- #
def test_ticks_are_stored_by_symbol_and_date(rec):
    feed_in(rec,
            msg("K1", 100, ms(9, 15, 1)), msg("K1", 101, ms(9, 15, 2)),
            msg("K2", 3000, ms(9, 15, 2)),
            msg("K1", 102, ms(0, 5, 0, day=23)))        # after midnight IST
    rec.flush()
    use = {(e["date"], e["symbol"]): e["n"] for e in rec.store.usage()}
    assert use == {("2026-12-22", "INFY"): 2, ("2026-12-22", "TCS"): 1,
                   ("2026-12-23", "INFY"): 1}
    rows = [r for _s, rs in rec.store.chunks("2026-12-22", "INFY") for r in rs]
    assert [r[2] for r in rows] == [100, 101]


def test_a_disarmed_recorder_takes_nothing(rec):
    rec._tap(msg("K1", 100, ms(9, 15)), KEYS)
    assert rec._q.empty()


def test_an_unselected_instrument_is_ignored(rec):
    feed_in(rec, msg("OTHER", 100, ms(9, 15)))
    rec.flush()
    assert rec.store.docs == []


def test_an_identical_repeat_is_dropped_but_a_new_quantity_is_kept(rec):
    feed_in(rec, msg("K1", 100, ms(9, 15)), msg("K1", 100, ms(9, 15)),
            msg("K1", 100, ms(9, 15), vtt="1005"))
    rec.flush()
    assert rec.duplicates == 1
    assert sum(e["n"] for e in rec.store.usage()) == 2


def test_the_connect_snapshot_from_an_old_session_is_not_filed_under_today(rec):
    recv = ms(9, 16)                              # received on the 22nd
    old = msg("K1", 100, ms(15, 29, 59, day=19), kind="initial_feed")
    fresh = msg("K2", 3001, ms(9, 15, 30), kind="initial_feed")
    live_old = msg("K1", 99, ms(15, 29, 58, day=19), kind="live_feed")
    for m in (old, fresh, live_old):
        rec._process((recv, m, KEYS))
    rec.flush()
    use = {(e["date"], e["symbol"]) for e in rec.store.usage()}
    # a stale snapshot is dropped; a same-day one is kept; a LIVE tick is
    # never second-guessed.
    assert use == {("2026-12-22", "TCS"), ("2026-12-19", "INFY")}
    assert rec.ticks_session == 2


def test_a_full_queue_drops_and_counts_instead_of_blocking(rec):
    rec._q = tr.queue.Queue(maxsize=1)
    rec._armed = True
    for i in range(4):
        rec._tap(msg("K1", 100 + i, ms(9, 15, i)), KEYS)
    assert rec.dropped == 3


def test_a_failed_write_is_kept_and_retried(rec):
    feed_in(rec, msg("K1", 100, ms(9, 15)))
    rec.store.fail = True
    rec.flush()
    assert rec.store.docs == [] and rec._unsent and "retry" in rec.last_error
    rec.store.fail = False
    rec.flush()
    assert len(rec.store.docs) == 1 and rec._unsent == [] and rec.last_error == ""


def test_unsent_rows_are_bounded_during_a_long_outage(rec, monkeypatch):
    monkeypatch.setattr(tr, "UNSENT_MAX_ROWS", 3)
    rec.store.fail = True
    for i in range(5):
        feed_in(rec, msg("K1", 100 + i, ms(9, 15, i)))
        rec.flush()
    assert sum(d["n"] for d in rec._unsent) <= 3 and rec.lost_rows >= 2


# --------------------------------------------------------------------------- #
#  The space cap
# --------------------------------------------------------------------------- #
def _chunk(date, sym, n, size):
    return {"date": date, "symbol": sym, "key": "", "n": n, "t0": 1, "t1": 2,
            "bytes": size, "cols": 1, "data": tr.pack([[1, 1, 1.0] + [None] * 27])}


def test_oldest_dates_go_first_and_today_never(rec):
    mb = 1024 * 1024
    rec.store.docs = [_chunk("2026-12-18", "INFY", 1, 40 * mb),
                      _chunk("2026-12-19", "INFY", 1, 40 * mb),
                      _chunk("2026-12-22", "INFY", 1, 40 * mb)]
    rec._save(max_mb=100)
    rec.enforce_limit()
    assert sorted({d["date"] for d in rec.store.docs}) == ["2026-12-19", "2026-12-22"]
    assert rec.deleted[0]["date"] == "2026-12-18"
    assert not rec.space_full


def test_today_alone_over_the_cap_pauses_recording(rec, monkeypatch):
    mb = 1024 * 1024
    rec._armed = True
    data_feed.add_message_tap(rec._tap)
    rec.store.docs = [_chunk("2026-12-22", "INFY", 1, 80 * mb)]
    rec._save(max_mb=50)
    rec.enforce_limit()
    assert rec.space_full and not rec._armed
    assert rec._tap not in data_feed._message_taps
    assert len(rec.store.docs) == 1                  # today's data is kept
    assert rec.settings()["enabled"] is False


def test_limit_is_validated(rec):
    with pytest.raises(ValueError):
        rec.set_max_mb(5)
    assert rec.set_max_mb(500)["max_mb"] == 500


# --------------------------------------------------------------------------- #
#  Start / stop
# --------------------------------------------------------------------------- #
def test_start_and_stop_register_and_remove_the_tap(rec):
    rec.start()
    assert rec._tap in data_feed._message_taps and rec.armed
    assert rec.settings()["enabled"] is True
    rec._tap(msg("K1", 100, ms(9, 15)), KEYS)
    rec.stop()
    assert rec._tap not in data_feed._message_taps and not rec.armed
    assert rec.settings()["enabled"] is False
    assert sum(e["n"] for e in rec.store.usage()) == 1     # flushed on stop


def test_start_is_refused_when_mongo_is_unreachable(rec):
    def boom():
        raise RuntimeError("MongoDB is not reachable.")
    rec.store.ping = boom
    with pytest.raises(RuntimeError, match="Cannot start"):
        rec.start()
    assert not rec.armed and rec._tap not in data_feed._message_taps


def test_resume_only_when_left_on(rec):
    rec.resume_if_enabled()
    assert not rec.armed
    rec._save(enabled=True)
    rec.resume_if_enabled()
    assert rec.armed
    rec.stop()


# --------------------------------------------------------------------------- #
#  The feed hook: listening must never disturb the feed
# --------------------------------------------------------------------------- #
def _feed():
    f = data_feed.UpstoxWebSocketFeed("tok", config.Mode.INTRADAY)
    f._key_to_symbol = {"K1": "INFY"}
    return f


def test_a_raising_tap_cannot_stop_the_feed_updating(monkeypatch):
    monkeypatch.setattr(data_feed, "_message_taps", [])

    def bad(message, keys):
        raise RuntimeError("tap exploded")
    data_feed.add_message_tap(bad)
    f = _feed()
    f._on_message(msg("K1", 123.5, ms(9, 15)))
    q = f._quotes["INFY"]
    assert q.ltp == 123.5 and f.tick_count == 1


def test_with_no_tap_the_feed_behaves_exactly_as_before(monkeypatch):
    monkeypatch.setattr(data_feed, "_message_taps", [])
    f = _feed()
    f._on_message(msg("K1", 55.0, ms(9, 15)))
    assert f._quotes["INFY"].ltp == 55.0


def test_the_tap_gets_the_raw_message_and_the_symbol_map(monkeypatch):
    monkeypatch.setattr(data_feed, "_message_taps", [])
    seen = []
    data_feed.add_message_tap(lambda m, k: seen.append((m, dict(k))))
    f = _feed()
    m = msg("K1", 10.0, ms(9, 15))
    f._on_message(m)
    assert seen == [(m, {"K1": "INFY"})]


def test_recording_does_not_import_or_touch_the_trading_modules():
    import tick_recorder, tick_export
    for mod in (tick_recorder, tick_export):
        src = open(mod.__file__, encoding="utf-8").read()
        for banned in ("import engine", "import strategy_runner",
                       "import exit_manager", "import broker_api",
                       "import risk_manager", "import fleet_broadcast"):
            assert banned not in src


# --------------------------------------------------------------------------- #
#  Export
# --------------------------------------------------------------------------- #
def _loaded(rec):
    feed_in(rec,
            msg("K1", 100, ms(9, 15, 1)), msg("K1", 101, ms(9, 15, 2)),
            msg("K2", 3000, ms(9, 15, 2)))
    rec.flush()
    return rec.store.usage()


def _names(path):
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True)
    try:
        return wb.sheetnames
    finally:
        wb.close()


def test_excel_has_a_summary_and_one_sheet_per_stock(rec):
    from openpyxl import load_workbook
    summary = _loaded(rec)
    path = tick_export.build_xlsx(rec.store, "2026-12-22", None, summary)
    try:
        wb = load_workbook(path, read_only=True)
        assert wb.sheetnames == ["Summary", "INFY", "TCS"]
        rows = list(wb["INFY"].iter_rows(values_only=True))
        assert list(rows[0]) == tr.HEADERS
        assert len(rows) == 3 and rows[1][2] == 100 and rows[2][2] == 101
        assert str(rows[1][0]).startswith("2026-12-22 09:15:01")
        assert [r[0:2] for r in wb["Summary"].iter_rows(values_only=True)][1:3] \
            == [("INFY", 2), ("TCS", 1)]
        wb.close()
    finally:
        os.remove(path)


def test_excel_for_one_stock_has_only_that_sheet(rec):
    summary = _loaded(rec)
    path = tick_export.build_xlsx(rec.store, "2026-12-22", "TCS", summary)
    try:
        assert _names(path) == ["Summary", "TCS"]
    finally:
        os.remove(path)


def test_a_whole_day_workbook_over_the_ceiling_is_refused(rec, monkeypatch):
    summary = _loaded(rec)
    monkeypatch.setattr(tick_export, "MAX_XLSX_ROWS", 2)
    with pytest.raises(ValueError, match="too many"):
        tick_export.build_xlsx(rec.store, "2026-12-22", None, summary)
    # one stock is still allowed
    os.remove(tick_export.build_xlsx(rec.store, "2026-12-22", "INFY", summary))


def test_sheets_split_past_the_row_limit(rec, monkeypatch):
    monkeypatch.setattr(tick_export, "SHEET_ROWS", 1)
    summary = _loaded(rec)
    path = tick_export.build_xlsx(rec.store, "2026-12-22", "INFY", summary)
    try:
        assert _names(path) == ["Summary", "INFY", "INFY_2"]
    finally:
        os.remove(path)


def test_csv_zip_has_one_file_per_stock_and_single_stock_is_a_csv(rec):
    _loaded(rec)
    path, media = tick_export.build_csv(rec.store, "2026-12-22")
    try:
        assert media == "application/zip"
        with zipfile.ZipFile(path) as zf:
            assert sorted(zf.namelist()) == ["INFY_2026-12-22.csv",
                                             "TCS_2026-12-22.csv"]
            body = zf.read("INFY_2026-12-22.csv").decode().splitlines()
            assert len(body) == 3 and body[0].split(",")[2] == "LTP"
    finally:
        os.remove(path)
    path, media = tick_export.build_csv(rec.store, "2026-12-22", "TCS")
    try:
        assert media == "text/csv"
        assert len(list(csv.reader(open(path, encoding="utf-8")))) == 2
    finally:
        os.remove(path)


def test_sheet_names_are_safe_and_unique():
    taken = set()
    a = tick_export._sheet_name("A/B:C", 1, taken)
    b = tick_export._sheet_name("A/B:C", 1, taken)
    assert a == "A_B_C" and b != a and len(b) <= 31
    assert len(tick_export._sheet_name("X" * 50, 2, taken)) <= 31


# --------------------------------------------------------------------------- #
#  Status
# --------------------------------------------------------------------------- #
def test_status_reports_dates_sizes_and_symbols(rec):
    _loaded(rec)
    st = rec.status()
    assert st["dates"][0]["date"] == "2026-12-22" and st["dates"][0]["ticks"] == 3
    assert [s["symbol"] for s in st["dates"][0]["symbols"]] == ["INFY", "TCS"]
    assert st["ticks_session"] == 3 and st["symbols_today"] == {"INFY": 2, "TCS": 1}
    assert st["max_mb"] == tr.DEFAULT_MAX_MB and st["used_mb"] >= 0


# --------------------------------------------------------------------------- #
#  The real MongoStore, against an in-memory Mongo (never the live cluster)
# --------------------------------------------------------------------------- #
@pytest.fixture
def mongo(monkeypatch):
    mongomock = pytest.importorskip("mongomock")
    db = mongomock.MongoClient().db
    monkeypatch.setattr(tr.mongo_client, "get_db", lambda: db)
    return db


def test_mongo_store_roundtrip_ledger_and_delete(mongo, monkeypatch):
    mem = {}
    monkeypatch.setattr(tr.config_store, "load", lambda k: dict(mem.get(k, {})))
    monkeypatch.setattr(tr.config_store, "save", lambda k, v: mem.__setitem__(k, v))
    monkeypatch.setattr(tr.config, "now_ist", lambda: datetime(2026, 12, 22, 10, 0))
    r = tr.TickRecorder(store=tr.MongoStore())
    feed_in(r, msg("K1", 100, ms(9, 15, 1)), msg("K1", 101, ms(9, 15, 2)),
            msg("K2", 3000, ms(9, 15, 2)))
    r.flush()
    feed_in(r, msg("K1", 102, ms(9, 15, 3)))
    r.flush()

    assert mongo[tr.COLLECTION].count_documents({}) == 3          # 2 + 1 chunks
    led = {(e["date"], e["symbol"]): e for e in r.store.usage()}
    assert led[("2026-12-22", "INFY")]["n"] == 3
    assert led[("2026-12-22", "INFY")]["chunks"] == 2
    assert led[("2026-12-22", "INFY")]["t0"] == ms(9, 15, 1)
    assert led[("2026-12-22", "INFY")]["t1"] == ms(9, 15, 3)
    assert led[("2026-12-22", "TCS")]["bytes"] > 0

    got = [(s, [row[2] for row in rows])
           for s, rows in r.store.chunks("2026-12-22")]
    assert got == [("INFY", [100, 101]), ("INFY", [102]), ("TCS", [3000])]
    assert [s for s, _ in r.store.chunks("2026-12-22", "TCS")] == ["TCS"]

    # the whole export path also works off the real store
    path = tick_export.build_xlsx(r.store, "2026-12-22", None, r.store.usage())
    os.remove(path)

    assert r.store.delete_date("2026-12-22") == 3
    assert r.store.usage() == [] and mongo[tr.COLLECTION].count_documents({}) == 0


def test_mongo_store_refuses_cleanly_when_mongo_is_down(monkeypatch):
    monkeypatch.setattr(tr.mongo_client, "get_db", lambda: None)
    with pytest.raises(RuntimeError, match="not reachable"):
        tr.MongoStore().ping()
