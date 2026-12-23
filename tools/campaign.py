"""Christmas campaign batch sender, driven by an Excel sheet.

    python tools/campaign.py --init               create the empty recipient sheet
    python tools/campaign.py                      PREVIEW the next batch (sends nothing)
    python tools/campaign.py --test               one mail to yourself (SMTP_USER), sheet untouched
    python tools/campaign.py --send               send the next batch of the first mail
    python tools/campaign.py --followup 1 --send  follow-up 1 (then 2, 3)

One mail per person. Each send is marked in the sheet immediately. A row is
skipped if already sent, or if Replied / Stop has anything in it. The daily
limit (CAMPAIGN_DAILY_LIMIT) counts every mail sent today. Close the sheet in
Excel before sending.
"""
import argparse
import html
import pathlib
import random
import re
import smtplib
import ssl
import sys
import time
import urllib.parse
from datetime import datetime, timedelta
from email.message import EmailMessage

import openpyxl
from dotenv import dotenv_values
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

BACKEND = pathlib.Path(__file__).resolve().parents[1]
CAMPAIGN = BACKEND / "campaign"           # gitignored: holds client names and emails
SHEET = CAMPAIGN / "christmas_recipients.xlsx"
ATTACH = CAMPAIGN / "attachments"         # monthly sheets the figures are read from (not attached)
STAGES = ["Mail Sent", "Follow-up 1", "Follow-up 2", "Follow-up 3"]
HEADERS = ["Name", "Email", *STAGES, "Replied", "Stop", "Note"]
SUBJECT = "Your Christmas gift: 7-day paper trading trial"
FOLLOWUPS = {
    1: ("Your free 7-day Algo Trial is still waiting",
        "Just checking you saw our Christmas gift: a free 7-day trial of the WelthWest Algo Bot "
        "on paper trading, with virtual money."),
    2: ("Any questions about the WelthWest Algo Trial?",
        "In case you were wondering: the trial is free, it uses virtual money, and your broker "
        "account is connected only if you ask for it after the trial."),
    3: ("Last reminder: your free Algo Trial",
        "This is our last reminder about the free 7-day trial. We will not follow up on it again."),
}
DATE = "%Y-%m-%d %H:%M"
WHATSAPP = "918532821733"                 # WhatsApp number given by the owner


def init(path=SHEET):
    if path.exists():
        print(f"Sheet already exists, left as it is: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    ATTACH.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Recipients"
    ws.append(HEADERS)
    for i, width in enumerate([22, 34, 18, 18, 18, 18, 10, 8, 40], 1):
        col = openpyxl.utils.get_column_letter(i)
        ws.column_dimensions[col].width = width
        cell = ws.cell(1, i)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F6A4E")
        cell.alignment = Alignment(horizontal="center")
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = "A1:I1"
    yes = DataValidation(type="list", formula1='"Yes"', allow_blank=True)
    ws.add_data_validation(yes)
    yes.add("G2:H2000")
    wb.save(path)
    print(f"Created {path}")


def load(path):
    wb = openpyxl.load_workbook(path)
    ws = wb.active
    cols = {c.value: c.column for c in ws[1] if c.value}
    missing = [h for h in HEADERS if h not in cols]
    if missing:
        sys.exit(f"Sheet is missing columns: {missing}")
    return wb, ws, cols


def sent_time(value):
    if isinstance(value, datetime):
        return value
    try:
        return datetime.strptime(str(value)[:16], DATE)
    except ValueError:
        return None


def pick(ws, cols, stage, limit, gap_days, now):
    """Rows due for STAGES[stage], after today's earlier sends are taken off the limit."""
    get = lambda r, h: ws.cell(r, cols[h]).value
    rows = range(2, ws.max_row + 1)
    used = sum(1 for r in rows for s in STAGES
               if (t := sent_time(get(r, s))) and t.date() == now.date())
    email_of = lambda r: str(get(r, "Email") or "").strip().lower()
    stopped = {email_of(r) for r in rows if get(r, "Stop") or get(r, "Replied")}
    done = {email_of(r) for r in rows if get(r, STAGES[stage])}
    due = []
    for r in rows:
        email = email_of(r)
        if not re.fullmatch(r"[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+", email) or email in stopped | done:
            continue
        if stage:
            before = sent_time(get(r, STAGES[stage - 1]))
            if not before or now - before < timedelta(days=gap_days):
                continue
        done.add(email)                    # a duplicate row is mailed once
        due.append(r)
    return due[:max(0, limit - used)], used


def figures(files):
    """Table values read from the attached monthly sheets, oldest month first."""
    months = []
    for f in files:
        ws = openpyxl.load_workbook(f, data_only=True).active
        rows = list(ws.iter_rows(values_only=True))
        head = next(i for i, r in enumerate(rows) if "Percent Gain" in r)
        gain, trades, win, days = [v for v in rows[head + 1] if v is not None][:4]
        label = next(str(v) for r in rows[:head] for v in r if v and str(v).endswith(" WelthWest"))
        label = label.replace(" WelthWest", "")
        months.append((datetime.strptime(label, "%b %Y"), label, gain, trades, win, days))
    months.sort()
    if len(months) != 2:
        sys.exit(f"Put exactly two monthly sheets in {ATTACH} (found {len(months)}).")
    out = {}
    for p, (_, label, gain, trades, win, days) in zip("ab", months):
        out.update({f"{p}_label": label, f"{p}_kind": "Monthly",
                    f"{p}_gain": f"{gain:.2%}", f"{p}_trades": str(trades),
                    f"{p}_win_rate": f"{win:.1%}", f"{p}_days": str(days),
                    f"{p}_gain_color": "#137333" if gain >= 0 else "#C5211F",
                    f"{p}_gain_bg": "#E6F4EA" if gain >= 0 else "#FBE8E6"})
    return out


def build(stage, name, to, sender, values):
    name = str(name or "").strip().split(" ")[0].title() or "there"
    msg = EmailMessage()
    msg["From"], msg["To"] = sender, to
    tpl = (BACKEND / "email_templates/christmas_invite.html").read_text(encoding="utf-8")
    if stage == 0:
        msg["Subject"] = SUBJECT
        body = tpl
    else:
        msg["Subject"], line = FOLLOWUPS[stage]
        # from the "Questions?" paragraph to the outer </div>; survives re-formatting of the file
        signature = tpl[tpl.rindex("<p", 0, tpl.index("Questions?")):tpl.rindex("</div>")]
        signature = signature.replace("Merry Christmas,", "Thanks and Regards")
        body = ('<html><body style="font-family:Verdana,Arial,sans-serif;font-size:14px;">'
                f'<p>Hi {{{{name}}}},</p><p>{line}</p><p>Reply <b>"Click"</b> to this email or on WhatsApp (+91-8532821733) to start.</p>'
                f'{signature}</body></html>')
    ask = (f"Click. I want to start the free 7-day Algo Trial. Please share my username and password."
           f"\nName: {'' if name == 'there' else name}\nEmail: {to}")
    values = {**values, "wa_link": f"https://wa.me/{WHATSAPP}?text={urllib.parse.quote(ask)}"}
    for key, value in {**values, "name": html.escape(name)}.items():
        body = body.replace("{{" + key + "}}", value)
    if "{{" in re.sub(r"<!--.*?-->", "", body, flags=re.S):
        sys.exit("A placeholder was left unfilled; nothing sent.")
    # plain-text part says the same as the HTML: a mismatch counts against a mail in spam filters
    plain = re.sub(r"<!--.*?-->|<head>.*?</head>|<!DOCTYPE[^>]*>", "", body, flags=re.S)
    plain = re.sub(r'<a href="(https://wa\.me/[^"]+)"[^>]*>(.*?)</a>', r"\2 (\1)", plain, flags=re.S)
    plain = re.sub(r"</td>\s*(?=<td)", " | ", plain)
    plain = re.sub(r"<br>\s*|</p>\s*|</tr>\s*", "\n", plain)
    plain = html.unescape(re.sub(r"<[^>]+>", "", plain))
    msg.set_content(re.sub(r"\n[ \t]+", "\n", plain).strip() + "\n")
    msg.add_alternative(body, subtype="html")
    return msg


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", action="store_true")
    ap.add_argument("--send", action="store_true", help="really send; without it, preview only")
    ap.add_argument("--test", action="store_true", help="one mail to SMTP_USER, sheet untouched")
    ap.add_argument("--followup", type=int, choices=[1, 2, 3], default=0)
    ap.add_argument("--gap-days", type=int, default=3)
    ap.add_argument("--delay", type=float, default=20, help="seconds between mails")
    ap.add_argument("--delay-max", type=float, help="random gap between --delay and this many seconds")
    ap.add_argument("--limit", type=int, help="daily limit for this run (default CAMPAIGN_DAILY_LIMIT)")
    ap.add_argument("--sheet", type=pathlib.Path, default=SHEET)
    args = ap.parse_args(argv)
    if args.init:
        return init(args.sheet)

    env = dotenv_values(BACKEND / ".env")
    g = lambda k, d="": (env.get(k) or d).strip()
    sender = f"{g('CAMPAIGN_SMTP_FROM_NAME', 'WelthWest')} <{g('CAMPAIGN_SMTP_FROM') or g('CAMPAIGN_SMTP_USER')}>"
    files = sorted(ATTACH.glob("[!~]*.xlsx")) if not args.followup else []
    values = figures(files) if not args.followup else {}

    def connect():
        s = smtplib.SMTP_SSL(g("CAMPAIGN_SMTP_HOST"), int(g("CAMPAIGN_SMTP_PORT", "465")),
                             timeout=30, context=ssl.create_default_context())
        s.login(g("CAMPAIGN_SMTP_USER"), g("CAMPAIGN_SMTP_PASSWORD"))
        return s

    if args.test:
        with connect() as s:
            s.send_message(build(args.followup, "Kunal", g("SMTP_USER"), sender, values))
        return print("Test mail sent to yourself.")

    if not args.sheet.exists():
        sys.exit(f"No sheet at {args.sheet}. Run with --init first.")
    wb, ws, cols = load(args.sheet)
    limit = args.limit or int(g("CAMPAIGN_DAILY_LIMIT", "80"))
    due, used = pick(ws, cols, args.followup, limit, args.gap_days, datetime.now())
    stage = STAGES[args.followup]
    print(f"{stage}: {len(due)} to send now ({used} already sent today, limit {limit}).")
    if not args.send:
        for r in due[:10]:
            print("  ", ws.cell(r, cols["Name"]).value, ws.cell(r, cols["Email"]).value)
        return print("PREVIEW only. Add --send to send.")
    if not due:
        return
    try:
        wb.save(args.sheet)
    except PermissionError:
        sys.exit("Close the sheet in Excel first; nothing sent.")

    sent = 0
    server = connect()
    try:
        for n, r in enumerate(due):
            to = str(ws.cell(r, cols["Email"]).value).strip()
            msg = build(args.followup, ws.cell(r, cols["Name"]).value, to, sender, values)
            # Zoho drops an idle connection during the gaps, so check it and log in again if needed
            try:
                alive = server.noop()[0] == 250
            except Exception:
                alive = False
            if not alive:
                try:
                    server = connect()
                except Exception as e:
                    print(f"STOPPED, could not reconnect: {e}")
                    break
            mark = ws.cell(r, cols[stage])
            # Marked BEFORE sending: a crash mid-send must never mail someone twice.
            mark.value = "sending"
            wb.save(args.sheet)
            try:
                server.send_message(msg)
            except smtplib.SMTPRecipientsRefused:
                mark.value = "failed"
                ws.cell(r, cols["Note"]).value = "address refused"
                wb.save(args.sheet)
                continue
            except Exception as e:
                ws.cell(r, cols["Note"]).value = f"stopped: {type(e).__name__}; check Zoho Sent"
                wb.save(args.sheet)
                print(f"STOPPED at {to}: {e}")
                break
            mark.value = datetime.now().strftime(DATE)
            wb.save(args.sheet)
            sent += 1
            print(f"  {sent}/{len(due)} sent: {to}")
            if n < len(due) - 1:
                time.sleep(random.uniform(args.delay, max(args.delay, args.delay_max or 0)))
    finally:
        try:
            server.quit()
        except Exception:
            pass
    print(f"Done: {sent} sent, marked in {args.sheet.name}.")


if __name__ == "__main__":
    main()
