"""
tick_export.py
Turn one stored date of ticks (tick_recorder.py) into a download.

  * Excel (.xlsx): one sheet per stock, plus a Summary sheet. A stock with more
    rows than a sheet can hold continues on "<SYMBOL>_2", "_3", ...
  * CSV: a single .csv for one stock, or a .zip of one .csv per stock for the
    whole day.

Everything is streamed chunk by chunk — a full day is millions of rows, so it
is never held in memory as one table. The whole-day Excel workbook is refused
above MAX_XLSX_ROWS because building it would take many minutes inside a web
request; the CSV zip (fast) or one stock at a time (Excel) is offered instead.
"""
from __future__ import annotations

import csv
import io
import os
import re
import tempfile
import zipfile
from itertools import groupby
from typing import Iterator, Optional

import tick_recorder as tr

#: Excel's hard limit is 1,048,576 rows per sheet; one is the header.
SHEET_ROWS = 1_048_000
#: Whole-day workbook ceiling (all stocks together).
MAX_XLSX_ROWS = 600_000
XLSX_MEDIA = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
_BAD_SHEET = re.compile(r"[\[\]:*?/\\]")
_BAD_FILE = re.compile(r"[^A-Za-z0-9_.-]")


def _sheet_name(symbol: str, part: int, taken: set[str]) -> str:
    base = _BAD_SHEET.sub("_", symbol) or "STOCK"
    suffix = "" if part == 1 else f"_{part}"
    name = base[: 31 - len(suffix)] + suffix
    n = 2
    while name.lower() in taken:
        tag = f"~{n}"
        name = base[: 31 - len(suffix) - len(tag)] + tag + suffix
        n += 1
    taken.add(name.lower())
    return name


def safe_part(text: str) -> str:
    return _BAD_FILE.sub("_", text) or "x"


def _display(row: list) -> list:
    """Stored row -> display row: the two epoch-ms columns become IST text."""
    out = list(row)
    out[0] = tr.fmt_ms(row[0])
    out[1] = tr.fmt_ms(row[1])
    return out


def _by_symbol(store, date: str, symbol: Optional[str]
               ) -> Iterator[tuple[str, Iterator[list]]]:
    """(symbol, row iterator) for each stock, rows in time order. The store
    yields chunks ordered by symbol then time, so one pass groups them; each
    row iterator is consumed before the next symbol is asked for (groupby
    skips whatever the caller left unread)."""
    for sym, group in groupby(store.chunks(date, symbol), key=lambda c: c[0]):
        yield sym, (row for _s, rows in group for row in rows)


def build_xlsx(store, date: str, symbol: Optional[str] = None,
               summary: Optional[list[dict]] = None) -> str:
    """Write the workbook to a temp file and return its path (caller deletes).
    `summary` is the ledger usage list, used for the Summary sheet and for the
    size guard on a whole-day workbook."""
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.styles import Font

    day = [e for e in (summary or []) if e.get("date") == date]
    if symbol:
        day = [e for e in day if e.get("symbol") == symbol]
    total = sum(int(e.get("n", 0)) for e in day)
    if not symbol and total > MAX_XLSX_ROWS:
        raise ValueError(
            f"{total:,} ticks is too many for one Excel workbook. Download a "
            f"single stock as Excel, or the whole day as CSV (zip).")

    wb = Workbook(write_only=True)
    bold = Font(bold=True)
    taken: set[str] = set()

    ws = wb.create_sheet(_sheet_name("Summary", 1, taken))
    head = []
    for h in ("Symbol", "Ticks", "First tick (IST)", "Last tick (IST)"):
        cell = WriteOnlyCell(ws, value=h)
        cell.font = bold
        head.append(cell)
    ws.append(head)
    for e in sorted(day, key=lambda x: x.get("symbol", "")):
        ws.append([e.get("symbol"), int(e.get("n", 0)),
                   tr.fmt_ms(e.get("t0")), tr.fmt_ms(e.get("t1"))])
    ws.append([])
    ws.append([f"Date {date}. Times are IST. Missing values are blank (the "
               f"exchange did not send that field with the tick)."])

    for sym, rows in _by_symbol(store, date, symbol):
        part, in_sheet, sheet = 1, 0, None
        for row in rows:
            if sheet is None or in_sheet >= SHEET_ROWS:
                sheet = wb.create_sheet(_sheet_name(sym, part, taken))
                sheet.freeze_panes = "A2"
                head = []
                for h in tr.HEADERS:
                    cell = WriteOnlyCell(sheet, value=h)
                    cell.font = bold
                    head.append(cell)
                sheet.append(head)
                part += 1
                in_sheet = 0
            sheet.append(_display(row))
            in_sheet += 1

    fd, path = tempfile.mkstemp(suffix=".xlsx", prefix="ticks_")
    os.close(fd)
    wb.save(path)
    return path


def build_csv(store, date: str, symbol: Optional[str] = None) -> tuple[str, str]:
    """(path, media_type). One .csv for a single stock, else a .zip of them."""
    if symbol:
        fd, path = tempfile.mkstemp(suffix=".csv", prefix="ticks_")
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(tr.HEADERS)
            for _sym, rows in _by_symbol(store, date, symbol):
                for row in rows:
                    w.writerow(_display(row))
        return path, "text/csv"

    fd, path = tempfile.mkstemp(suffix=".zip", prefix="ticks_")
    os.close(fd)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for sym, rows in _by_symbol(store, date, None):
            with zf.open(f"{safe_part(sym)}_{date}.csv", "w") as raw:
                text = io.TextIOWrapper(raw, encoding="utf-8", newline="")
                w = csv.writer(text)
                w.writerow(tr.HEADERS)
                for row in rows:
                    w.writerow(_display(row))
                text.flush()
                text.detach()
    return path, "application/zip"


def filename(date: str, symbol: Optional[str], kind: str) -> str:
    who = safe_part(symbol) if symbol else "all_stocks"
    ext = "xlsx" if kind == "xlsx" else ("csv" if symbol else "zip")
    return f"ticks_{date}_{who}.{ext}"
