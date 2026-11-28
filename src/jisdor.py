"""JISDOR (Bank Indonesia reference USD/IDR rate): parser for manually downloaded files and the
script that queries Bank Indonesia's public web service.

Parser: accepts Indonesian and English date and number formats, for example
    "11 November 2026"   /  "11 Nov 2026"  /  "11 Nopember 2026"  /  "2026-11-11"  /  "11/11/2026"
    "Rp 18.154,00"       /  "Rp 18,154.00" /  "18154"            /  "18.154,00"
Any text-like file (csv, txt, html, the HTML-table 'xls' that Bank Indonesia serves) and any
xlsx file can be read. Several files in data/raw/jisdor/ are merged (the later file wins).

Numeric dates (a/b/yyyy) are ambiguous, so the order is decided once per file from the whole file: a first
number above 12 means day-first, a second number above 12 means month-first (the Excel file of the Bank Indonesia
website writes '5/20/2013 12:00:00 AM', month-first). A file that shows both is refused; a file that shows neither
is read in the order that keeps its rows chronological.
"""
from __future__ import annotations

import datetime as dt
import glob
import html as _html
import os
import re
import time
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

MONTHS = {
    # Indonesian
    "januari": 1, "februari": 2, "maret": 3, "april": 4, "mei": 5, "juni": 6, "juli": 7,
    "agustus": 8, "september": 9, "oktober": 10, "november": 11, "desember": 12,
    "nopember": 11, "pebruari": 2, "agt": 8, "agu": 8, "okt": 10, "des": 12, "nop": 11,
    # English
    "january": 1, "february": 2, "march": 3, "may": 5, "june": 6, "july": 7, "august": 8,
    "october": 10, "december": 12, "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7,
    "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
_MON_RE = "|".join(sorted(MONTHS, key=len, reverse=True))
_DATE_PATTERNS = [
    re.compile(rf"\b(\d{{1,2}})[\s\-/.]+({_MON_RE})[a-z]*\.?[\s\-/.,]+(\d{{2,4}})\b", re.I),   # 11 November 2026
    re.compile(rf"\b({_MON_RE})[a-z]*\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.I),                   # November 11, 2026
    re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)"),                                           # 2026-11-11
    re.compile(r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})\b"),                                      # 11/11/2026
]
_NUM_RE = re.compile(r"(?:Rp\.?\s*)?(\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,4})?|\d+(?:[.,]\d{1,4})?)", re.I)


def _scan_date(text: str):
    """('ts', Timestamp) for an unambiguous date (month name or ISO form), ('num', (a, b, year)) for a/b/yyyy, else None."""
    s = str(text)
    m = _DATE_PATTERNS[0].search(s)
    if m:
        d, mon, y = int(m.group(1)), MONTHS[m.group(2).lower()], int(m.group(3))
        ts = _mk(y + 2000 if y < 100 else y, mon, d)
        return ("ts", ts) if ts is not None else None
    m = _DATE_PATTERNS[1].search(s)
    if m:
        ts = _mk(int(m.group(3)), MONTHS[m.group(1).lower()], int(m.group(2)))
        return ("ts", ts) if ts is not None else None
    m = _DATE_PATTERNS[2].search(s)
    if m:
        ts = _mk(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return ("ts", ts) if ts is not None else None
    m = _DATE_PATTERNS[3].search(s)
    if m:
        return ("num", (int(m.group(1)), int(m.group(2)), int(m.group(3))))
    return None


def _resolve(a: int, b: int, y: int, order: str):
    return _mk(y, b, a) if order == "dmy" else _mk(y, a, b)


def parse_date(text: str, order: str | None = None) -> pd.Timestamp | None:
    """First date found in `text`, or None. order 'dmy' / 'mdy' settles a/b/yyyy; without it a single string is read
    day-first unless that is impossible (use parse_file for files: it decides the order from the whole file)."""
    r = _scan_date(text)
    if r is None:
        return None
    if r[0] == "ts":
        return r[1]
    a, b, y = r[1]
    if order is None:
        order = "dmy" if b <= 12 else "mdy"
    return _resolve(a, b, y, order)


def infer_order(nums: list) -> str:
    """'dmy' or 'mdy' for a list of (a, b, year) triples taken from one file, in file order."""
    day_first = sum(1 for a, b, _ in nums if a > 12 and b <= 12)         # first number cannot be a month
    month_first = sum(1 for a, b, _ in nums if b > 12 and a <= 12)       # second number cannot be a month
    if day_first and month_first:
        raise ValueError("the file shows dates in both orders (for example 25/03/2020 and 03/25/2020)")
    if day_first:
        return "dmy"
    if month_first:
        return "mdy"

    def against_trend(order: str) -> int:                                # all numbers <= 12: keep the rows chronological
        ds = [d for d in (_resolve(a, b, y, order) for a, b, y in nums) if d is not None]
        down = sum(1 for x, z in zip(ds, ds[1:]) if z < x)
        return min(down, len(ds) - 1 - down) if len(ds) > 1 else 0
    return "mdy" if against_trend("mdy") < against_trend("dmy") else "dmy"


def _mk(y, m, d):
    try:
        return pd.Timestamp(dt.date(y, m, d))
    except ValueError:
        return None


def parse_rate(text: str) -> float | None:
    """Number in Indonesian ('18.154,00') or English ('18,154.00') format; 'Rp' prefix allowed."""
    s = str(text).strip()
    s = re.sub(r"(?i)\bRp\.?", "", s).replace(" ", " ").strip()
    m = _NUM_RE.search(s)
    if not m:
        return None
    tok = m.group(1)
    has_dot, has_com = "." in tok, "," in tok
    if has_dot and has_com:
        dec = "." if tok.rfind(".") > tok.rfind(",") else ","
        thou = "," if dec == "." else "."
        tok = tok.replace(thou, "").replace(dec, ".")
    elif has_dot or has_com:
        sep = "." if has_dot else ","
        parts = tok.split(sep)
        if len(parts) > 2 or (len(parts) == 2 and len(parts[1]) == 3 and len(parts[0]) <= 3 and parts[0] != "0"):
            tok = "".join(parts)                           # thousands separator ('18.154' / '18,154')
        else:
            tok = parts[0] + "." + parts[1]
    try:
        return float(tok)
    except ValueError:
        return None


def _rows_from_text(text: str) -> list[list[str]]:
    """Split text-like content (csv / html table / plain lines) into rows of cell strings."""
    if re.search(r"<\s*tr[\s>]", text, re.I):
        rows = []
        for tr in re.findall(r"<\s*tr[^>]*>(.*?)<\s*/\s*tr\s*>", text, re.I | re.S):
            cells = re.findall(r"<\s*t[dh][^>]*>(.*?)<\s*/\s*t[dh]\s*>", tr, re.I | re.S)
            rows.append([_html.unescape(re.sub(r"<[^>]+>", " ", c)).strip() for c in cells])
        return rows
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        rows.append([c.strip().strip('"') for c in re.split(r"[;\t|]|,(?=\s*(?:Rp|\"?Rp))", line)])
        if len(rows[-1]) < 2:
            rows[-1] = [c.strip().strip('"') for c in line.split(",")]
    return rows


def _rows_from_xlsx(path: str) -> list[list[str]]:
    import openpyxl
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = []
    for ws in wb.worksheets:
        for r in ws.iter_rows(values_only=True):
            rows.append(["" if v is None else (v.strftime("%Y-%m-%d") if hasattr(v, "strftime") else str(v))
                         for v in r])
    return rows


def parse_file(path: str) -> pd.DataFrame:
    """Parse one manual JISDOR file -> DataFrame(obs_date, value). Raises ValueError when nothing parses."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".xlsx":
        rows = _rows_from_xlsx(path)
    else:
        raw = open(path, "rb").read()
        if ext == ".xls" and raw[:4] == b"\xd0\xcf\x11\xe0":          # genuine binary xls
            rows = [[("" if pd.isna(v) else str(v)) for v in r] for r in pd.read_excel(path, header=None).values]
        else:
            text = raw.decode("utf-8", errors="ignore") if raw[:3] != b"\xff\xfe" else raw.decode("utf-16")
            rows = _rows_from_text(text)
    found, nums = [], []
    for cells in rows:
        d, v = None, None
        for c in cells:
            if d is None:
                d = _scan_date(c)
                if d is not None:
                    continue
            if d is not None and v is None:
                x = parse_rate(c)
                if x is not None and 1000 < x < 100000:
                    v = x
        if d is not None and v is not None:
            found.append((d, v))
            if d[0] == "num":
                nums.append(d[1])
    order = infer_order(nums) if nums else "dmy"
    recs = []
    for (kind, payload), v in found:
        ts = payload if kind == "ts" else _resolve(*payload, order)
        if ts is not None:
            recs.append((ts, v))
    if not recs:
        raise ValueError(f"no (date, rate) rows could be read from {os.path.basename(path)}")
    df = pd.DataFrame(recs, columns=["obs_date", "value"])
    return df.drop_duplicates("obs_date", keep="last").sort_values("obs_date").reset_index(drop=True)


def load_manual(folder: str) -> pd.DataFrame | None:
    """Merge every file in `folder`; later files (by name) override earlier ones. None if folder empty."""
    paths = sorted(p for p in glob.glob(os.path.join(folder, "*"))
                   if os.path.isfile(p) and not os.path.basename(p).lower().startswith(("readme", ".")))
    if not paths:
        return None
    parts = []
    for p in paths:
        try:
            parts.append(parse_file(p))
        except ValueError as e:
            raise ValueError(f"data/raw/jisdor/{os.path.basename(p)}: {e}. Download the table again from the Bank Indonesia page "
                             f"and save it in that folder without opening it in Excel.") from e
    df = pd.concat(parts).drop_duplicates("obs_date", keep="last").sort_values("obs_date")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Script: Bank Indonesia public web service (ASMX). Operation getSubKursJisdor3(mts, startDate, endDate).
# Not testable from the development sandbox: the first real call happens in notebook 00.
# ---------------------------------------------------------------------------------------------
BI_ENDPOINT = "https://www.bi.go.id/biwebservice/wskursbi.asmx"
BI_PAGE = "https://www.bi.go.id/id/statistik/informasi-kurs/jisdor/default.aspx"     # table + 'Unduh' for manual files
JISDOR_TIMEOUT = (10, 25)            # seconds: open the connection, wait for the answer
_DATE_FORMATS = ["%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y", "%Y%m%d"]


def _parse_dataset_xml(xml_text: str) -> pd.DataFrame:
    """Read a .NET DataSet response generically: every repeated row element becomes a record; the date
    is the child that parses as a date, the rate is the numeric child between 1,000 and 100,000."""
    root = ET.fromstring(xml_text)
    recs = []
    for el in root.iter():
        kids = list(el)
        if len(kids) >= 2 and all(len(k) == 0 for k in kids):          # a flat record
            d, v = None, None
            for k in kids:
                tag = k.tag.split("}")[-1].lower()
                txt = (k.text or "").strip()
                if d is None and any(w in tag for w in ("tgl", "tanggal", "date", "time")):
                    d = parse_date(txt[:10] if re.match(r"\d{4}-\d{2}-\d{2}", txt) else txt)
                if v is None and any(w in tag for w in ("nilai", "kurs", "rate", "value")):
                    x = parse_rate(txt)
                    if x is not None and 1000 < x < 100000:
                        v = x
            if d is None or v is None:                                   # fall back to content sniffing
                for k in kids:
                    txt = (k.text or "").strip()
                    d = d or (parse_date(txt) if re.search(r"\d{4}|\d{1,2}\s*[A-Za-z]", txt) else None)
                    if v is None:
                        x = parse_rate(txt)
                        v = x if x is not None and 1000 < x < 100000 else None
            if d is not None and v is not None:
                recs.append((d.normalize(), v))
    if not recs:
        raise ValueError("web service answered but no (date, rate) records could be read")
    return pd.DataFrame(recs, columns=["obs_date", "value"]).drop_duplicates("obs_date", keep="last")


def _soap_envelope(op: str, params: dict) -> str:
    body = "".join(f"<{k}>{v}</{k}>" for k, v in params.items())
    return ('<?xml version="1.0" encoding="utf-8"?>'
            '<soap:Envelope xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
            'xmlns:xsd="http://www.w3.org/2001/XMLSchema" '
            'xmlns:soap="http://schemas.xmlsoap.org/soap/envelope/"><soap:Body>'
            f'<{op} xmlns="http://tempuri.org/">{body}</{op}></soap:Body></soap:Envelope>')


def fetch_chunk(start: pd.Timestamp, end: pd.Timestamp, session=None, timeout=None) -> pd.DataFrame:
    """One request (<= about a year). Tries HTTP POST with several date formats, then SOAP 1.1.
    Gives up after two attempts that got no answer at all (timeout or refused connection): the other
    date formats would meet the same silence."""
    import requests
    s = session or requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (research script; antam-forecasting)"})
    timeout = timeout or JISDOR_TIMEOUT
    last_err, silent = None, 0
    for fmt in _DATE_FORMATS:
        sd, ed = start.strftime(fmt), end.strftime(fmt)
        for mode in ("post", "soap"):
            try:
                if mode == "post":
                    r = s.post(f"{BI_ENDPOINT}/getSubKursJisdor3", data={"mts": "USD", "startDate": sd, "endDate": ed},
                               timeout=timeout)
                else:
                    r = s.post(BI_ENDPOINT, data=_soap_envelope("getSubKursJisdor3", {"mts": "USD", "startDate": sd, "endDate": ed}).encode("utf-8"),
                               headers={"Content-Type": "text/xml; charset=utf-8",
                                        "SOAPAction": '"http://tempuri.org/getSubKursJisdor3"'}, timeout=timeout)
                r.raise_for_status()
                df = _parse_dataset_xml(r.text)
                df = df[(df.obs_date >= start.normalize()) & (df.obs_date <= end.normalize())]
                if len(df):
                    return df
                last_err = f"{mode}/{fmt}: empty after date filter"
            except Exception as e:                                       # noqa: BLE001
                last_err = f"{mode}/{fmt}: {type(e).__name__}: {str(e)[:120]}"
                if isinstance(e, (requests.exceptions.Timeout, requests.exceptions.ConnectionError)):
                    silent += 1
                    if silent >= 2:
                        raise RuntimeError(f"Bank Indonesia web service gave no answer for {start.date()}.."
                                           f"{end.date()} ({last_err})") from e
    raise RuntimeError(f"Bank Indonesia web service failed for {start.date()}..{end.date()} ({last_err})")


def download(start: str, end: str, out_csv: str, pause: float = 1.0) -> pd.DataFrame:
    """Download JISDOR year by year; write a plain CSV (obs_date,value). Raises with a clear message on failure."""
    s0, e0 = pd.Timestamp(start), pd.Timestamp(end)
    parts, cur = [], s0
    while cur <= e0:
        nxt = min(cur + pd.DateOffset(years=1) - pd.Timedelta(days=1), e0)
        parts.append(fetch_chunk(cur, nxt))
        cur = nxt + pd.Timedelta(days=1)
        time.sleep(pause)
    df = pd.concat(parts).drop_duplicates("obs_date", keep="last").sort_values("obs_date").reset_index(drop=True)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df
