"""
performance_reports.py
WelthWest's weekly and monthly performance workbooks, in the layout the admin
already sends to clients (one row per trading day, KPI strip, chart).

SCOPE: the admin account's own LIVE trades, Indian EQUITY only. Figures come
from the same CLOSED-trade, entry-day grouping as the Trade Log's day-wise
table (`DBManager._perf_row`), so the two agree.

WHEN (HUB only, IST):
  * weekly  - Friday midnight, i.e. as soon as Saturday begins;
  * monthly - midnight at the end of the month's last day.
A server that was down at that moment catches up when it is next running, and
the first run also creates every earlier week and month that has trades.

A week runs Saturday to Friday, so a rare special weekend session lands in the
following week's report instead of being left out of both.

FROZEN: a finished report stores its daily rows and capital, so the file that
was sent to a client can always be downloaded again unchanged. If the trade log
later differs the panel says so, and "Rebuild" takes the new numbers. The .xlsx
itself is rendered on download; nothing depends on files surviving a redeploy.

READ-ONLY toward trading: no engine, strategy or broker import, and no strategy
name ever reaches the workbook.

PERFORMANCE_REPORTS_ENABLED=false turns the scheduler off (tests do).
"""
from __future__ import annotations

import io
import os
import re
import threading
import time
import zipfile
from datetime import date, datetime, timedelta, timezone
from typing import Optional

import config
import config_store
import user_manager
from config import Category, Environment, Segment
from db_manager import DBManager

WEEKLY, MONTHLY = "weekly", "monthly"
KINDS = (WEEKLY, MONTHLY)
#: The base the admin's own sheet divides each day's P&L by.
DEFAULT_CAPITAL = 30_000.0
_CHECK_SECONDS = 5 * 60
_LOGO = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "assets", "welthwest_logo.png")

_lock = threading.RLock()
_thread: Optional[threading.Thread] = None


# --------------------------------------------------------------------------- #
#  Periods
# --------------------------------------------------------------------------- #
def period_start(kind: str, day: date) -> date:
    if kind == WEEKLY:
        return day - timedelta(days=(day.weekday() + 2) % 7)     # Saturday
    if kind == MONTHLY:
        return day.replace(day=1)
    raise ValueError("Report type must be 'weekly' or 'monthly'.")


def period_end(kind: str, start: date) -> date:
    if kind == WEEKLY:
        return start + timedelta(days=6)                         # Friday
    next_month = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
    return next_month - timedelta(days=1)


def is_finished(kind: str, start: date, today: date) -> bool:
    return today > period_end(kind, start)


def last_finished(kind: str, today: date) -> date:
    return period_start(kind, period_start(kind, today) - timedelta(days=1))


def _parse_start(kind: str, start: str) -> date:
    try:
        day = date.fromisoformat(start)
    except (TypeError, ValueError):
        raise ValueError("Report date must be YYYY-MM-DD.")
    if period_start(kind, day) != day:
        raise ValueError(f"{start} is not the first day of a {kind} report.")
    return day


def label(kind: str, start: date, rows: Optional[list[dict]] = None) -> str:
    """"Nov 2026", or the week's Monday-Friday: "14-18 Dec 2026"."""
    if kind == MONTHLY:
        return f"{start:%b %Y}"
    a, b = start + timedelta(days=2), period_end(kind, start)
    if rows:                              # a special weekend session came first
        a = min(a, date.fromisoformat(min(r["date"] for r in rows)))
    if a.year != b.year:
        return f"{a.day} {a:%b %Y} - {b.day} {b:%b %Y}"
    if a.month != b.month:
        return f"{a.day} {a:%b} - {b.day} {b:%b %Y}"
    return f"{a.day}-{b.day} {b:%b %Y}"


def filename(report: dict) -> str:
    word = "Week" if report["kind"] == WEEKLY else "Month"
    return f"{report['label']} {word} WelthWest PnL.xlsx"


# --------------------------------------------------------------------------- #
#  Ledger -> daily rows
# --------------------------------------------------------------------------- #
def daily_rows(username: str, db: DBManager) -> list[dict]:
    """One row per trading day with a closed trade, newest first."""
    df = db.get_trades(Environment.LIVE, user_id=username,
                       category=Category.EQUITY.value)
    if df.empty:
        return []
    df = df[df["status"] == "CLOSED"]
    if "segment" in df.columns:           # dollars must never be added to rupees
        df = df[df["segment"] != Segment.US_EQUITY.value]
    rows = []
    for day, g in df.groupby(df["timestamp"].map(DBManager._trade_day)):
        if not day:
            continue
        perf = DBManager._perf_row(g)
        rows.append({"date": day, "trades": perf["Closed"], "wins": perf["Wins"],
                     "pnl": perf["Realized PnL (₹)"]})
    return sorted(rows, key=lambda r: r["date"], reverse=True)


def _build(kind: str, start: date, rows: list[dict], capital: float) -> dict:
    first, last = start.isoformat(), period_end(kind, start).isoformat()
    mine = [r for r in rows if first <= r["date"] <= last]
    return {"kind": kind, "start": first, "end": last,
            "label": label(kind, start, mine), "capital": capital, "rows": mine}


def totals(report: dict) -> dict:
    rows = report["rows"]
    trades = sum(r["trades"] for r in rows)
    pnl = round(sum(r["pnl"] for r in rows), 2)
    return {"days": len(rows), "trades": trades, "pnl": pnl,
            "win_rate": sum(r["wins"] for r in rows) / trades if trades else 0.0,
            "gain": pnl / report["capital"]}


# --------------------------------------------------------------------------- #
#  Stored reports (config_store: MongoDB, mirrored to local JSON)
# --------------------------------------------------------------------------- #
def _doc_name(username: str) -> str:
    return "performance_reports_" + re.sub(r"[^A-Za-z0-9_-]", "_", username)


def _load(username: str) -> dict:
    doc = config_store.load(_doc_name(username)) or {}
    doc.setdefault("capital", DEFAULT_CAPITAL)
    doc.setdefault("reports", {})
    doc.setdefault("done", {})
    return doc


def _key(kind: str, start: date) -> str:
    return f"{kind}:{start.isoformat()}"


def _stamp(report: dict) -> dict:
    return {**report, "generated_at":
            datetime.now(timezone.utc).isoformat(timespec="seconds")}


def set_capital(username: str, capital: float) -> None:
    """Applies to reports made from now on; finished ones keep theirs until
    they are rebuilt."""
    if not 1 <= capital <= 1e12:                 # also rejects NaN
        raise ValueError("Capital must be at least ₹1.")
    with _lock:
        doc = _load(username)
        doc["capital"] = float(capital)
        config_store.save(_doc_name(username), doc)


def generate_due(username: str, today: Optional[date] = None,
                 db: Optional[DBManager] = None) -> list[str]:
    """Create every finished report that does not exist yet. Existing ones are
    never touched. Returns the keys created."""
    today = today or config.now_ist().date()
    target = {k: last_finished(k, today).isoformat() for k in KINDS}
    with _lock:
        doc = _load(username)
        if doc["done"] == target:
            return []
        db = db or DBManager()
        rows = daily_rows(username, db)
        # The trade store silently falls back to a local file when Mongo drops.
        # Freezing a report from that would publish wrong numbers: retry later.
        if db.backend != config_store.backend():
            raise RuntimeError("trade database unavailable")
        made = []
        for kind in KINDS:
            for start in sorted({period_start(kind, date.fromisoformat(r["date"]))
                                 for r in rows}):
                key = _key(kind, start)
                if is_finished(kind, start, today) and key not in doc["reports"]:
                    doc["reports"][key] = _stamp(
                        _build(kind, start, rows, doc["capital"]))
                    made.append(key)
        doc["done"] = target
        config_store.save(_doc_name(username), doc)
        return made


def rebuild(username: str, kind: str, start: str,
            db: Optional[DBManager] = None) -> dict:
    """Re-freeze one finished report from the current trade log and capital."""
    day = _parse_start(kind, start)
    if not is_finished(kind, day, config.now_ist().date()):
        raise ValueError("This period is still running; its download is always "
                         "up to date.")
    with _lock:
        doc = _load(username)
        report = _build(kind, day, daily_rows(username, db or DBManager()),
                        doc["capital"])
        if not report["rows"]:
            raise ValueError("No closed Live equity trades in that period.")
        doc["reports"][_key(kind, day)] = _stamp(report)
        config_store.save(_doc_name(username), doc)
        return report


def get_report(username: str, kind: str, start: str,
               db: Optional[DBManager] = None) -> dict:
    """The frozen report, or a live one for a period not frozen yet."""
    day = _parse_start(kind, start)
    doc = _load(username)
    report = doc["reports"].get(_key(kind, day)) or _build(
        kind, day, daily_rows(username, db or DBManager()), doc["capital"])
    if not report["rows"]:
        raise ValueError("No closed Live equity trades in that period.")
    return report


def overview(username: str, db: Optional[DBManager] = None) -> dict:
    """Everything the panel shows, newest period first."""
    today = config.now_ist().date()
    doc = _load(username)
    rows = daily_rows(username, db or DBManager())
    found = dict(doc["reports"])
    for kind in KINDS:
        for start in {period_start(kind, date.fromisoformat(r["date"])) for r in rows}:
            found.setdefault(_key(kind, start),
                             _build(kind, start, rows, doc["capital"]))
    out = []
    for rep in found.values():
        start = date.fromisoformat(rep["start"])
        now = _build(rep["kind"], start, rows, doc["capital"])
        out.append({
            **{k: rep[k] for k in ("kind", "start", "end", "label", "capital")},
            **totals(rep), "filename": filename(rep),
            "generated_at": rep.get("generated_at", ""),
            "finished": is_finished(rep["kind"], start, today),
            "outdated": bool(rep.get("generated_at")) and (
                now["rows"] != rep["rows"] or now["capital"] != rep["capital"]),
        })
    out.sort(key=lambda r: r["start"], reverse=True)
    return {"capital": doc["capital"], "enabled": enabled(), "reports": out}


# --------------------------------------------------------------------------- #
#  Workbook
# --------------------------------------------------------------------------- #
def render(report: dict) -> bytes:
    """The report as .xlsx, in the admin's own sheet layout. Rupee P&L is left
    out on purpose (owner's request): clients see percentages only."""
    from openpyxl import Workbook
    from openpyxl.chart import LineChart, Reference
    from openpyxl.chart.axis import DateAxis
    from openpyxl.chart.shapes import GraphicalProperties
    from openpyxl.drawing.image import Image
    from openpyxl.drawing.line import LineProperties
    from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, OneCellAnchor
    from openpyxl.drawing.xdr import XDRPositiveSize2D
    from openpyxl.formatting.rule import CellIsRule
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

    def fill(rgb):
        return PatternFill("solid", fgColor=rgb, bgColor=rgb)

    def box(rgb, **kw):
        side = Side("thin", color=rgb)
        return Border(**{**dict(left=side, right=side, top=side, bottom=side), **kw})

    green, ink, pale, white = "FF1F6A4E", "FF161D1A", "FFF5FAF5", "FFFFFFFF"
    rows, capital = report["rows"], report["capital"]
    first, last = 12, 11 + len(rows)

    wb = Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "A12"
    for col, width in zip("ABCDE", (65.6, 15, 18, 19.6, 3.6)):
        ws.column_dimensions[col].width = width
    heights = {1: 22.5, 2: 16.5, 3: 16.5, 4: 7.5, 5: 28.5, 6: 18, 7: 10.5,
               8: 16.5, 9: 24, 10: 10.5, 11: 21, last + 1: 9, last + 2: 33}
    heights.update({r: 18 for r in range(first, last + 1)})
    for r, h in heights.items():
        ws.row_dimensions[r].height = h

    def banner(row, text, font, bg, border=None, wrap=True):
        for c in range(1, 5):
            ws.cell(row, c).fill = fill(bg)
            if border:
                ws.cell(row, c).border = border
        ws.cell(row, 1, text).font = font
        ws.cell(row, 1).alignment = Alignment(
            horizontal="left", vertical="center", wrap_text=wrap)
        ws.merge_cells(start_row=row, end_row=row, start_column=1, end_column=4)

    black = box("FF000000")
    banner(1, "        WELTHWEST AI (OPC) PRIVATE LIMITED",
           Font("Google Sans", 14, bold=True, color=green), pale, black)
    banner(2, "Phone: +91 8532921733  |  Email: contact@welthwest.com  |  "
              "Web: welthwest.com",
           Font("Roboto", 9, bold=True, color=green), pale, black)
    banner(3, "CIN: U62011UP2025OPC230577",
           Font("Roboto", 9, color="FF344A40"), pale, black)
    banner(5, f"{report['label']} WelthWest",
           Font("Google Sans", 18, bold=True, color=white), green, wrap=False)
    banner(6, f"{report['kind'].capitalize()} Trading Performance Report",
           Font("Google Sans", 10, color="FFCFE9D9"), green, wrap=False)

    # KPI strip: formulas, as in the original. `cached` holds their results for
    # phone and mail previews that do not calculate (see _cache_results).
    t = totals(report)
    cached: dict[str, float] = {}
    trades, wins = f"B{first}:B{last}", f"C{first}:C{last}"
    kpis = {
        "A": ("Percent Gain", f"=SUM(D{first}:D{last})", "0.00%", t["gain"]),
        "B": ("Total Trades", f"=SUM({trades})", "#,##0", t["trades"]),
        "C": ("Overall Win Rate", f"=SUMPRODUCT({trades},{wins})/SUM({trades})",
              "0.0%", t["win_rate"]),
        "D": ("Trading Days", f"=COUNT(A{first}:A{last})", "#,##0", t["days"]),
    }
    gain_ink, gain_bg = (("FF137333", "FFD9EAD2") if t["gain"] >= 0
                         else ("FFC5211F", "FFFBE8E6"))
    for col, (head, formula, fmt, value) in kpis.items():
        top, big = ws[f"{col}8"], ws[f"{col}9"]
        top.value, big.value, big.number_format = head, formula, fmt
        top.font = Font("Roboto", 9, bold=True, color="FF354A40")
        big.font = Font("Roboto", 13, bold=True, color=gain_ink if col == "A" else ink)
        top.fill, big.fill = fill("FFEAEEE9"), fill(gain_bg if col == "A" else pale)
        top.border = box("FF6F7973", bottom=None)
        big.border = box("FF6F7973", top=None, bottom=Side("medium", color=green))
        top.alignment = big.alignment = Alignment(horizontal="center", vertical="center")
        cached[f"{col}9"] = value

    def align(c):
        return Alignment(horizontal="left" if c == 1 else "right", vertical="center")

    for c, head in enumerate(("Date", "Trades", "Win Rate %",
                              "Percent Gain/Loss"), 1):
        cell = ws.cell(11, c, head)
        cell.font = Font("Roboto", 10, bold=True, color=white)
        cell.fill, cell.alignment = fill(green), align(c)

    formats = ('d"-"mmm"-"yyyy', "#,##0", "0%", "0.00%")
    for r, row in enumerate(rows, first):
        values = (datetime.fromisoformat(row["date"]), row["trades"],
                  row["wins"] / row["trades"], row["pnl"] / capital)
        for c, (value, fmt) in enumerate(zip(values, formats), 1):
            cell = ws.cell(r, c, value)
            cell.number_format = fmt
            cell.font = Font("Roboto", 10, color=ink)
            cell.fill = fill(pale if (r - first) % 2 else white)
            cell.border, cell.alignment = box("FFD8E0DB"), align(c)
    for op, rgb, bg in (("greaterThan", "FF137333", "FFE6F4EA"),
                        ("lessThan", "FFC5211F", "FFFBE8E6")):
        ws.conditional_formatting.add(f"D{first}:D{last}", CellIsRule(
            operator=op, formula=["0"], stopIfTrue=True,
            font=Font(bold=True, color=rgb), fill=fill(bg)))

    banner(last + 2,
           "Disclaimer: Past performance is not indicative of future results. "
           "Trading in financial markets involves risk. This report is prepared by "
           "WELTHWEST AI (OPC) PRIVATE LIMITED solely for informational purposes for "
           "the intended recipient.",
           Font("Roboto", 9, italic=True, color="FF344A40"), "FFE9EFE9",
           Border(top=Side("thin", color="FF6F7873")))

    chart = LineChart()
    chart.x_axis = DateAxis(crossAx=100)         # oldest day on the left
    chart.x_axis.majorTimeUnit = "days"
    chart.y_axis.crossAx = 500
    chart.title = "Percent Gain/Loss vs. Date"
    chart.add_data(Reference(ws, min_col=4, min_row=11, max_row=last),
                   titles_from_data=True)
    chart.set_categories(Reference(ws, min_col=1, min_row=first, max_row=last))
    line = chart.series[0]
    line.smooth = False
    line.graphicalProperties.line.solidFill = "4285F4"
    line.marker.symbol, line.marker.size = "circle", 5
    line.marker.graphicalProperties.solidFill = "4285F4"
    line.marker.graphicalProperties.line.solidFill = "4285F4"
    chart.legend = None
    chart.x_axis.title, chart.y_axis.title = "Date", "Percent Gain/Loss"
    chart.x_axis.number_format, chart.y_axis.number_format = "d mmm", "0.0%"
    chart.x_axis.delete = chart.y_axis.delete = False
    chart.x_axis.tickLblPos = "low"              # below the plot on losing days
    for titled in (chart, chart.x_axis, chart.y_axis):
        titled.title.overlay = False
    chart.y_axis.majorGridlines.spPr = GraphicalProperties(
        ln=LineProperties(solidFill="D9D9D9"))
    chart.width, chart.height = 16.4, 10.05
    ws.add_chart(chart, "F8")

    if os.path.exists(_LOGO):
        logo = Image(_LOGO)
        logo.anchor = OneCellAnchor(_from=AnchorMarker(col=0, colOff=133350, row=0),
                                    ext=XDRPositiveSize2D(276225, 276225))
        ws.add_image(logo)

    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.print_options.horizontalCentered = True

    out = io.BytesIO()
    wb.save(out)
    return _cache_results(out.getvalue(), cached)


def _cache_results(data: bytes, cached: dict[str, float]) -> bytes:
    """openpyxl writes formulas with no result, so a phone or mail preview
    shows blanks. Put each known result beside its formula."""
    def with_value(m):
        return f"{m[1]}<v>{cached[m[2]]!r}</v>" if m[2] in cached else m[0]

    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as src, \
            zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            body = src.read(item.filename)
            if item.filename == "xl/worksheets/sheet1.xml":
                body = re.sub(
                    r'(<c r="([A-Z]+\d+)"[^>]*><f>[^<]*</f>)<v\s*(?:/>|></v>)',
                    with_value, body.decode("utf-8")).encode("utf-8")
            dst.writestr(item, body)
    return out.getvalue()


# --------------------------------------------------------------------------- #
#  Scheduler
# --------------------------------------------------------------------------- #
def enabled() -> bool:
    return os.getenv("PERFORMANCE_REPORTS_ENABLED", "true").strip().lower() not in (
        "0", "false", "no", "off")


def run_due() -> None:
    for user in user_manager.list_users(role="admin"):
        try:
            made = generate_due(user["username"])
            if made:
                print(f"[performance-reports] created {', '.join(made)}")
        except Exception as exc:          # retried on the next check
            print(f"[performance-reports] {user['username']}: {exc}")


def start_background() -> None:
    """Check every 5 minutes. Hub only - the caller decides. Idempotent."""
    global _thread
    if not enabled() or (_thread is not None and _thread.is_alive()):
        return

    def _loop():
        while True:
            try:
                run_due()
            except Exception as exc:      # pragma: no cover - defensive
                print(f"[performance-reports] check failed: {exc}")
            time.sleep(_CHECK_SECONDS)

    _thread = threading.Thread(target=_loop, daemon=True, name="performance-reports")
    _thread.start()
