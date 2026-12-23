"""
tick_recorder.py
ADMIN-ONLY recorder of every live Upstox tick for the stocks the bot trades.

What it is
  A passive listener. It registers one "tap" on the market-data socket the bot
  ALREADY holds (data_feed.add_message_tap) and copies each tick into MongoDB,
  date-wise. It never opens a socket of its own: the broker allows one
  market-data socket per token, so a second would be refused or would starve
  the trading feed.

What it is not
  It decides nothing, sizes nothing and places nothing. The tap only puts the
  raw message on a bounded queue; a separate writer thread does all parsing,
  compression and database work. If that thread is slow, stalled or dead the
  queue fills and ticks are DROPPED (and counted) — the feed is never delayed.
  Nothing in engine / strategy_runner / exit_manager imports this module.

What is stored (one row per tick, columns in COLUMNS)
  exchange time, received time, LTP, last qty, previous close, day volume,
  average price, open interest, total buy/sell qty and the 5-level bid/ask
  ladder. Rows are batched, JSON-encoded and zlib-compressed into one document
  per (date, symbol) per flush — roughly a tenth of the size of a document per
  tick, and a few thousand writes a day instead of millions.

Space
  `max_mb` is a cap on this feature's own data. When a flush would exceed it,
  the OLDEST date is deleted whole (never today's), repeatedly, until it fits.
  If today alone exceeds the cap, recording pauses rather than filling the
  database the trade ledger lives in. Sizes come from a tiny per-(date,symbol)
  ledger collection, so no query ever scans the tick documents.

Storage is MongoDB only. If Mongo is unreachable, Start is refused; if it
drops mid-session the batch is kept in memory and retried (bounded).

HUB only; enabled/disabled by the admin from the Tick Data tab, and resumed
after a server restart if it was left on.
"""
from __future__ import annotations

import json
import queue
import threading
import time
import zlib
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator, Optional

import config
import config_store
import data_feed
import mongo_client

COLLECTION = "tick_data"
LEDGER = "tick_data_usage"
_KEY = "tick_recorder"

IST = timezone(timedelta(hours=5, minutes=30))
LEVELS = 5
COLUMNS = (["ts", "recv", "ltp", "ltq", "cp", "vtt", "atp", "oi", "tbq", "tsq"]
           + [f"{side}{i}{kind}" for i in range(1, LEVELS + 1)
              for side in ("b", "a") for kind in ("p", "q")])
HEADERS = (["Exchange time (IST)", "Received (IST)", "LTP", "Last qty",
            "Prev close", "Day volume", "Avg price", "OI", "Total buy qty",
            "Total sell qty"]
           + [f"{'Bid' if side == 'b' else 'Ask'} {i}{' qty' if kind == 'q' else ''}"
              for i in range(1, LEVELS + 1)
              for side in ("b", "a") for kind in ("p", "q")])

FLUSH_SECONDS = 20.0
MAINTAIN_SECONDS = 60.0
QUEUE_MAX = 200_000
#: Rows kept in memory while Mongo is down; beyond this the oldest are lost.
UNSENT_MAX_ROWS = 300_000
#: BSON/index overhead added to each chunk's payload when estimating size.
CHUNK_OVERHEAD = 220
DEFAULT_MAX_MB = 300
MIN_MAX_MB = 50
MAX_MAX_MB = 50_000
#: A feed that has not delivered a tick for this long is "not receiving".
RECEIVING_WINDOW = 30.0


# --------------------------------------------------------------------------- #
#  Parsing a tick
# --------------------------------------------------------------------------- #
def _num(x) -> Optional[float]:
    """int when whole, else float, None when absent or junk. The protobuf JSON
    form carries 64-bit integers as STRINGS, so everything goes through here."""
    if x is None or x == "":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v:
        return None
    return int(v) if v.is_integer() and abs(v) < 1e15 else v


def tick_row(feed: dict, recv_ms: int) -> Optional[list]:
    """One storable row from one instrument's entry in a feed message, or None
    when it carries no price. Mirrors how data_feed reads the same message."""
    if not isinstance(feed, dict):
        return None
    full = feed.get("fullFeed") or {}
    ff = full.get("marketFF") or full.get("indexFF") or {}
    ltpc = ff.get("ltpc") or feed.get("ltpc") or {}
    ltp = _num(ltpc.get("ltp"))
    if ltp is None:
        return None
    ts = _num(ltpc.get("ltt")) or recv_ms
    quotes = (ff.get("marketLevel") or {}).get("bidAskQuote") or []
    depth: list = []
    for i in range(LEVELS):
        q = quotes[i] if i < len(quotes) and isinstance(quotes[i], dict) else {}
        depth += [_num(q.get("bidP")), _num(q.get("bidQ")),
                  _num(q.get("askP")), _num(q.get("askQ"))]
    return [int(ts), int(recv_ms), ltp, _num(ltpc.get("ltq")),
            _num(ltpc.get("cp")), _num(ff.get("vtt")), _num(ff.get("atp")),
            _num(ff.get("oi")), _num(ff.get("tbq")), _num(ff.get("tsq"))] + depth


def ist_date(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, IST).date().isoformat()


def fmt_ms(ms: Optional[int]) -> str:
    if ms is None:
        return ""
    return datetime.fromtimestamp(ms / 1000.0, IST).strftime(
        "%Y-%m-%d %H:%M:%S.%f")[:-3]


def pack(rows: list) -> bytes:
    return zlib.compress(json.dumps(rows, separators=(",", ":")).encode(), 6)


def unpack(blob: bytes) -> list:
    return json.loads(zlib.decompress(bytes(blob)).decode())


def est_bytes(entry: dict) -> int:
    return int(entry.get("bytes", 0)) + CHUNK_OVERHEAD * int(entry.get("chunks", 0))


# --------------------------------------------------------------------------- #
#  Storage
# --------------------------------------------------------------------------- #
class MongoStore:
    """Chunk documents in `tick_data`, sizes in `tick_data_usage`."""

    def __init__(self) -> None:
        self._indexed = False

    def _db(self):
        db = mongo_client.get_db()
        if db is None:
            raise RuntimeError("MongoDB is not reachable.")
        if not self._indexed:
            db[COLLECTION].create_index([("date", 1), ("symbol", 1), ("t0", 1)])
            db[LEDGER].create_index("date")
            self._indexed = True
        return db

    def ping(self) -> None:
        self._db()

    def insert(self, docs: list[dict]) -> None:
        if not docs:
            return
        from pymongo import UpdateOne  # type: ignore
        db = self._db()
        db[COLLECTION].insert_many(docs, ordered=False)
        ops = []
        for d in docs:
            ops.append(UpdateOne(
                {"_id": f"{d['date']}|{d['symbol']}"},
                {"$inc": {"n": d["n"], "bytes": d["bytes"], "chunks": 1},
                 "$min": {"t0": d["t0"]}, "$max": {"t1": d["t1"]},
                 "$setOnInsert": {"date": d["date"], "symbol": d["symbol"]}},
                upsert=True))
        db[LEDGER].bulk_write(ops, ordered=False)

    def usage(self) -> list[dict]:
        return list(self._db()[LEDGER].find({}, {"_id": 0}))

    def delete_date(self, date: str) -> int:
        db = self._db()
        n = db[COLLECTION].delete_many({"date": date}).deleted_count
        db[LEDGER].delete_many({"date": date})
        return n

    def chunks(self, date: str, symbol: Optional[str] = None
               ) -> Iterator[tuple[str, list]]:
        """(symbol, rows) per stored chunk, ordered by symbol then time."""
        q: dict = {"date": date}
        if symbol:
            q["symbol"] = symbol
        cur = self._db()[COLLECTION].find(q).sort([("symbol", 1), ("t0", 1)])
        for doc in cur:
            yield doc["symbol"], unpack(doc["data"])


# --------------------------------------------------------------------------- #
#  The recorder
# --------------------------------------------------------------------------- #
class TickRecorder:
    def __init__(self, store: Any = None, flush_seconds: float = FLUSH_SECONDS,
                 maintain_seconds: float = MAINTAIN_SECONDS) -> None:
        self.store = store or MongoStore()
        self.flush_seconds = flush_seconds
        self.maintain_seconds = maintain_seconds
        self._q: queue.Queue = queue.Queue(maxsize=QUEUE_MAX)
        self._lock = threading.RLock()
        self._thread: Optional[threading.Thread] = None
        self._armed = False
        self._running = False
        # Buffers — touched only by the writer thread (and stop(), after it).
        self._buf: dict[str, list] = defaultdict(list)
        self._keys: dict[str, str] = {}
        self._last: dict[str, list] = {}
        self._unsent: list[dict] = []
        # Counters
        self.ticks_session = 0
        self.dropped = 0
        self.lost_rows = 0
        self.duplicates = 0
        self.last_error = ""
        self.space_full = False
        self.last_tick_mono = 0.0
        self.last_tick_ms = 0
        self.last_flush_ms = 0
        self.deleted: list[dict] = []
        self.symbols_today: dict[str, int] = {}
        self._symbols_day = ""
        self._usage_cache: tuple[float, list] = (0.0, [])

    # -- settings ----------------------------------------------------------- #
    def settings(self) -> dict:
        data = config_store.load(_KEY)
        try:
            mb = int(data.get("max_mb", DEFAULT_MAX_MB))
        except (TypeError, ValueError):
            mb = DEFAULT_MAX_MB
        return {"enabled": bool(data.get("enabled", False)),
                "max_mb": min(MAX_MAX_MB, max(MIN_MAX_MB, mb))}

    def _save(self, **patch) -> dict:
        cur = self.settings()
        cur.update(patch)
        config_store.save(_KEY, cur)
        return cur

    def set_max_mb(self, mb: int) -> dict:
        if not (MIN_MAX_MB <= int(mb) <= MAX_MAX_MB):
            raise ValueError(f"Limit must be between {MIN_MAX_MB} and "
                             f"{MAX_MAX_MB} MB.")
        return self._save(max_mb=int(mb))

    # -- lifecycle ---------------------------------------------------------- #
    @property
    def armed(self) -> bool:
        return self._armed

    def start(self) -> dict:
        """Arm the recorder. Raises RuntimeError when Mongo is unreachable."""
        with self._lock:
            if self._armed and self._thread is not None and self._thread.is_alive():
                return self.status()
            try:
                self.store.ping()
            except Exception as exc:
                raise RuntimeError(f"Cannot start: {exc}")
            self.last_error = ""
            self.space_full = False
            self._running = True
            self._armed = True
            self._thread = threading.Thread(target=self._loop, daemon=True,
                                            name="tick-recorder")
            self._thread.start()
            data_feed.add_message_tap(self._tap)
            self._save(enabled=True)
        return self.status()

    def stop(self) -> dict:
        """Disarm, write whatever is buffered and end the writer thread."""
        with self._lock:
            self._armed = False
            data_feed.remove_message_tap(self._tap)
            self._running = False
            t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=20)
        self._thread = None
        self._save(enabled=False)
        return self.status()

    def resume_if_enabled(self) -> None:
        """Server start: pick up where the admin left it. Never raises."""
        try:
            if self.settings()["enabled"]:
                self.start()
        except Exception as exc:
            self.last_error = str(exc)
            print(f"[tick-recorder] could not resume: {exc}")

    # -- the tap (runs on the feed's thread: no work, no blocking) ---------- #
    def _tap(self, message, key_to_symbol) -> None:
        if not self._armed:
            return
        try:
            self._q.put_nowait((int(time.time() * 1000), message, key_to_symbol))
        except queue.Full:
            self.dropped += 1

    # -- writer thread ------------------------------------------------------ #
    def _process(self, item) -> None:
        recv_ms, message, key_to_symbol = item
        if not isinstance(message, dict):
            return
        feeds = message.get("feeds") or {}
        initial = str(message.get("type", "")).lower() == "initial_feed"
        today = ist_date(recv_ms)
        for key, feed in feeds.items():
            sym = key_to_symbol.get(key)
            if not sym:
                continue
            row = tick_row(feed, recv_ms)
            if row is None:
                continue
            # The snapshot sent on connect repeats the LAST trade, possibly from
            # a previous session; filing it under today would be wrong.
            if initial and ist_date(row[0]) != today:
                continue
            last = self._last.get(sym)
            if last is not None and last[0] == row[0] and last[2:] == row[2:]:
                self.duplicates += 1
                continue
            self._last[sym] = row
            self._buf[sym].append(row)
            self._keys[sym] = key
            self.ticks_session += 1
            self.last_tick_mono = time.monotonic()
            self.last_tick_ms = recv_ms
            if self._symbols_day != today:
                self._symbols_day, self.symbols_today = today, {}
            self.symbols_today[sym] = self.symbols_today.get(sym, 0) + 1

    def _build_docs(self) -> list[dict]:
        buf, self._buf = self._buf, defaultdict(list)
        docs: list[dict] = []
        for sym, rows in buf.items():
            by_date: dict[str, list] = defaultdict(list)
            for r in rows:
                by_date[ist_date(r[0])].append(r)
            for date, rs in by_date.items():
                blob = pack(rs)
                docs.append({"date": date, "symbol": sym,
                             "key": self._keys.get(sym, ""), "n": len(rs),
                             "t0": rs[0][0], "t1": rs[-1][0],
                             "bytes": len(blob), "cols": 1, "data": blob})
        return docs

    def flush(self) -> None:
        """Compress what is buffered and write it. A failed write keeps the
        documents for the next attempt, bounded so a long outage cannot eat
        the server's memory."""
        self._unsent.extend(self._build_docs())
        if not self._unsent:
            return
        try:
            self.store.insert(self._unsent)
            self._unsent = []
            self.last_flush_ms = int(time.time() * 1000)
            if not self.space_full:
                self.last_error = ""
        except Exception as exc:
            self.last_error = f"Write failed, will retry: {exc}"
            rows = sum(d["n"] for d in self._unsent)
            while rows > UNSENT_MAX_ROWS and self._unsent:
                gone = self._unsent.pop(0)
                rows -= gone["n"]
                self.lost_rows += gone["n"]

    def usage(self, max_age: float = 5.0) -> list[dict]:
        at, cached = self._usage_cache
        if time.monotonic() - at < max_age and cached is not None and at:
            return cached
        try:
            cached = self.store.usage()
        except Exception as exc:
            self.last_error = f"Could not read usage: {exc}"
            return cached or []
        self._usage_cache = (time.monotonic(), cached)
        return cached

    def enforce_limit(self) -> None:
        """Delete the oldest WHOLE dates until under the cap. Today is never
        deleted; if it alone is over, recording pauses instead."""
        cap = self.settings()["max_mb"] * 1024 * 1024
        usage = self.usage(max_age=0)
        by_date: dict[str, int] = defaultdict(int)
        for e in usage:
            by_date[e["date"]] += est_bytes(e)
        total = sum(by_date.values())
        today = config.now_ist().date().isoformat()
        while total > cap:
            older = sorted(d for d in by_date if d < today)
            if not older:
                break
            d = older[0]
            try:
                self.store.delete_date(d)
            except Exception as exc:
                self.last_error = f"Could not delete {d}: {exc}"
                return
            total -= by_date.pop(d)
            self.deleted.append({"date": d, "at": datetime.now(IST).isoformat(
                timespec="seconds"), "reason": "space limit"})
            self.deleted = self.deleted[-20:]
            self._usage_cache = (0.0, [])
        if total > cap:
            self.space_full = True
            self.last_error = (f"Today's ticks alone use more than the "
                               f"{cap // (1024 * 1024)} MB limit — recording "
                               f"paused. Raise the limit or trade fewer stocks.")
            self._armed = False
            self._running = False
            data_feed.remove_message_tap(self._tap)
            self._save(enabled=False)

    def _loop(self) -> None:
        last_flush = last_maint = time.monotonic()
        while True:
            try:
                handled = 0
                while handled < 5000:
                    try:
                        item = self._q.get(timeout=0.5 if handled == 0 else 0)
                    except queue.Empty:
                        break
                    self._process(item)
                    handled += 1
                now = time.monotonic()
                done = not self._running and self._q.empty()
                if done or now - last_flush >= self.flush_seconds:
                    self.flush()
                    last_flush = now
                if done:
                    return
                if now - last_maint >= self.maintain_seconds:
                    self.enforce_limit()
                    last_maint = now
            except Exception as exc:                 # never let the thread die
                self.last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(1.0)

    # -- reporting ---------------------------------------------------------- #
    def dates(self) -> list[dict]:
        grouped: dict[str, dict] = {}
        for e in self.usage():
            g = grouped.setdefault(e["date"], {"date": e["date"], "ticks": 0,
                                               "bytes": 0, "symbols": [],
                                               "first_ms": None, "last_ms": None})
            g["ticks"] += int(e.get("n", 0))
            g["bytes"] += est_bytes(e)
            g["symbols"].append({"symbol": e["symbol"], "ticks": int(e.get("n", 0))})
            t0, t1 = e.get("t0"), e.get("t1")
            if t0 is not None and (g["first_ms"] is None or t0 < g["first_ms"]):
                g["first_ms"] = t0
            if t1 is not None and (g["last_ms"] is None or t1 > g["last_ms"]):
                g["last_ms"] = t1
        out = []
        for d in sorted(grouped, reverse=True):
            g = grouped[d]
            g["symbols"].sort(key=lambda s: s["symbol"])
            g["mb"] = round(g["bytes"] / 1024 / 1024, 2)
            g["first"] = fmt_ms(g.pop("first_ms"))
            g["last"] = fmt_ms(g.pop("last_ms"))
            out.append(g)
        return out

    def status(self) -> dict:
        st = self.settings()
        dates = self.dates()
        used = sum(d["bytes"] for d in dates)
        receiving = (self._armed and self.last_tick_mono > 0
                     and time.monotonic() - self.last_tick_mono < RECEIVING_WINDOW)
        alive = self._thread is not None and self._thread.is_alive()
        return {
            "armed": self._armed, "alive": alive, "receiving": receiving,
            "enabled": st["enabled"], "max_mb": st["max_mb"],
            "used_mb": round(used / 1024 / 1024, 2),
            "ticks_session": self.ticks_session,
            "symbols_today": dict(sorted(self.symbols_today.items())),
            "last_tick": fmt_ms(self.last_tick_ms) if self.last_tick_ms else "",
            "last_flush": fmt_ms(self.last_flush_ms) if self.last_flush_ms else "",
            "queue": self._q.qsize(), "dropped": self.dropped,
            "lost_rows": self.lost_rows, "duplicates": self.duplicates,
            "unsent_chunks": len(self._unsent),
            "space_full": self.space_full, "last_error": self.last_error,
            "deleted": list(self.deleted),
            "mongo": mongo_client.is_connected(),
            "dates": dates,
        }


#: The process-wide recorder the API and the server start-up use.
recorder = TickRecorder()


def start_background() -> None:
    """Server start (hub only): resume if the admin left it on. Runs on its own
    thread so a slow Mongo can never delay the server coming up."""
    threading.Thread(target=recorder.resume_if_enabled, daemon=True,
                     name="tick-recorder-resume").start()
