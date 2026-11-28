"""Data sources: readers, download scripts, freezing, and the Bundle used by every later step.

Layout (real run; the synthetic world mimics it under data_synthetic/):
    data/raw/antam/Antam_official_chart.csv           official Antam chart series (see data/raw/antam/README.md)
    data/raw/bis/<BIS export>.csv                      placed by hand (BIS daily policy rate, wide CSV)
    data/raw/jisdor/*                                  optional: manual JISDOR files (used only if present)
    data/downloads/*.csv + MANIFEST.json               written by the download scripts (notebook 00)
    data/frozen/*                                      hashed copies; every later step reads only these
"""
from __future__ import annotations

import csv
import glob
import os
import re
import shutil
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import clock, config as C, jisdor
from .common import combine_hashes, ensure_dir, hash_frame, now_iso, read_json, sha256_file, versions, write_json

DOWNLOAD_START = "2009-10-01"
DOWNLOAD_END = "2026-09-15"
ANTAM_FILE = "Antam_official_chart.csv"


# ---------------------------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------------------------
def _find_one(folder: str, name: str) -> str | None:
    """Exact file name anywhere under `folder` (the original download may be kept inside its own folder)."""
    hits = sorted(h for h in glob.glob(os.path.join(folder, "**", name), recursive=True) if os.path.isfile(h))
    return hits[0] if hits else None


def load_antam(path: str, shift_workdays: int = 0) -> tuple[pd.DataFrame, dict]:
    """Antam price file (Time (ms), Gold Price, Date) -> one row per Monday-Friday date.

    * time stamps are read as WIB wall-clock (the file labels them UTC, but the hours only make sense as WIB;
      tools/convert_official_capture.py writes the official chart in exactly this convention)
    * weekend rows are ignored (Antam working day = Monday-Friday date that has a price in the file)
    * first update of the day = row with the earliest effective time; last update = latest
      (a 00:00:00 stamp means "no time recorded" and is assumed announced at 08:30)
    """
    raw = pd.read_csv(path)
    need = {"Time (ms)", "Gold Price"}
    if not need <= set(raw.columns):
        raise ValueError(f"{os.path.basename(path)}: expected columns {sorted(need)}, found {list(raw.columns)}")
    df = pd.DataFrame({"stamp": pd.to_datetime(raw["Time (ms)"].astype("int64"), unit="ms"),
                       "price": raw["Gold Price"].astype(float)})
    df["order"] = np.arange(len(df))
    if shift_workdays:
        old_day = df["stamp"].dt.normalize()
        new_day = old_day + pd.offsets.BDay(shift_workdays)
        df["stamp"] = df["stamp"] + (new_day - old_day)
    df["day"] = df["stamp"].dt.normalize()
    meta = {"rows_raw": int(len(df)), "dates_raw": int(df["day"].nunique())}
    wk = df["stamp"].dt.dayofweek < 5
    meta["weekend_rows_dropped"] = int((~wk).sum())
    meta["weekend_dates_dropped"] = int(df.loc[~wk, "day"].nunique())
    df = df[wk & (df["day"] >= pd.Timestamp(C.SAMPLE_START)) & (df["day"] <= pd.Timestamp(C.SAMPLE_END))].copy()
    if df.empty:
        raise ValueError("no Antam rows inside the sample window")
    df["undated_row"] = df["stamp"] == df["day"]
    nominal = pd.Timedelta(hours=C.ANTAM_NOMINAL_HHMM[0], minutes=C.ANTAM_NOMINAL_HHMM[1])
    df["eff"] = df["stamp"].where(~df["undated_row"], df["day"] + nominal)
    df = df.sort_values(["day", "eff", "order"])
    g = df.groupby("day", sort=True)
    first, last = g.first(), g.last()
    out = pd.DataFrame({
        "p_first": first["price"], "t_first": first["stamp"], "undated": first["undated_row"],
        "p_last": last["price"], "t_last_eff": last["eff"], "n_updates": g.size(),
    })
    out.index.name = "date"
    out["t_first_eff"] = clock.effective_first_update(out["t_first"], out["undated"])
    lo, hi = C.ANTAM_FIRST_UPDATE_RANGE
    tod = (out["t_first"] - out.index) / pd.Timedelta(minutes=1)
    out["out_of_range"] = (~out["undated"]) & ((tod < lo[0] * 60 + lo[1]) | (tod > hi[0] * 60 + hi[1]))
    if out.index.duplicated().any():
        raise ValueError("duplicate Antam dates after grouping")
    meta.update(dates=int(len(out)), undated_dates=int(out["undated"].sum()),
                undated_share=float(out["undated"].mean()), out_of_range_dates=int(out["out_of_range"].sum()),
                multi_update_dates=int((out["n_updates"] > 1).sum()), shift_workdays=int(shift_workdays))
    return out, meta


def load_bis_policy_rate(path: str) -> pd.DataFrame:
    """BIS wide CSV export (metadata header, then 'TIME_PERIOD:Period' and rows 'date,daily[,monthly]')."""
    with open(path, encoding="utf-8-sig") as f:
        lines = f.read().splitlines()
    col, start = None, None
    for i, ln in enumerate(lines):
        cells = [c.strip() for c in ln.split(",")]
        if cells and cells[0].upper().startswith("FREQ"):
            for j, c in enumerate(cells[1:], start=1):
                if c.upper().startswith("D:") and col is None:
                    col = j
        if cells and cells[0].upper().startswith("TIME_PERIOD"):
            start = i + 1
            break
    if start is None:
        raise ValueError("BIS export: no 'TIME_PERIOD' line found - is this the wide CSV export?")
    if col is None:
        col = 1
    recs = []
    for ln in lines[start:]:
        cells = ln.split(",")
        if len(cells) <= col or not cells[0].strip():
            continue
        v = cells[col].strip()
        if v == "":
            continue
        try:
            recs.append((pd.Timestamp(cells[0].strip()), float(v)))
        except ValueError:
            continue
    if not recs:
        raise ValueError("BIS export: no daily observations parsed")
    return pd.DataFrame(recs, columns=["obs_date", "value"])


def read_yahoo_csv(path: str, field: str = "Close") -> pd.DataFrame:
    df = pd.read_csv(path)
    dcol = "Date" if "Date" in df.columns else df.columns[0]
    if field not in df.columns:
        raise ValueError(f"{os.path.basename(path)}: column {field!r} missing (columns: {list(df.columns)})")
    out = pd.DataFrame({"obs_date": pd.to_datetime(df[dcol].astype(str).str[:10]),
                        "value": pd.to_numeric(df[field], errors="coerce")})
    return out.dropna().drop_duplicates("obs_date", keep="last").sort_values("obs_date").reset_index(drop=True)


def read_fred_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, na_values=[".", ""])
    dcol = next((c for c in df.columns if c.lower() in ("observation_date", "date")), df.columns[0])
    vcol = [c for c in df.columns if c != dcol][0]
    out = pd.DataFrame({"obs_date": pd.to_datetime(df[dcol].astype(str).str[:10]),
                        "value": pd.to_numeric(df[vcol], errors="coerce")})
    return out.dropna().drop_duplicates("obs_date", keep="last").sort_values("obs_date").reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# Download scripts (cannot be exercised from the development sandbox; first real run = notebook 00)
# ---------------------------------------------------------------------------------------------
def download_yahoo(ticker: str, out_csv: str, start: str = DOWNLOAD_START, end: str = DOWNLOAD_END,
                   retries: int = 4) -> pd.DataFrame:
    import yfinance as yf
    err = None
    for k in range(retries):
        try:
            df = yf.download(ticker, start=start, end=end, interval="1d", auto_adjust=False,
                             progress=False, threads=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df is not None and len(df) > 100 and "Close" in df.columns:
                idx = pd.DatetimeIndex(df.index)
                if idx.tz is not None:
                    idx = idx.tz_localize(None)
                df = df.copy()
                df.index = idx.normalize()
                df.index.name = "Date"
                keep = [c for c in ("Open", "High", "Low", "Close", "Adj Close", "Volume") if c in df.columns]
                ensure_dir(os.path.dirname(out_csv))
                df[keep].to_csv(out_csv)
                return df[keep]
            err = f"empty or incomplete answer ({0 if df is None else len(df)} rows)"
        except Exception as e:                                           # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:160]}"
        time.sleep(2 ** (k + 1))
    raise RuntimeError(f"Yahoo download failed for {ticker}: {err}. Nothing was substituted; fix the "
                       f"connection (or wait for rate limits) and run the cell again.")


# --- FRED ------------------------------------------------------------------------------------
# Three automatic routes per series (site CSV; the same CSV over a direct connection that ignores any system proxy;
# the plain text list). If all fail, the folder data/raw/fred takes files saved by hand from the browser. Whatever
# the route, the file stored in data/downloads has the same form: 'observation_date,<ID>', sample window only, so
# the data hash does not depend on the route.
FRED_HOST = "https://fred.stlouisfed.org"
FRED_CONNECT_TIMEOUT = 15.0          # seconds allowed to open the connection
FRED_READ_TIMEOUT = 75.0             # seconds allowed to wait for the server's answer
FRED_PAUSE = 2.0                     # seconds between two attempts
FRED_USER_AGENT = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/126.0.0.0 Safari/537.36")
_FRED_NA = {"", ".", "NA", "N/A", "NAN", "NULL"}
_FRED_TXT_ROW = re.compile(r"^\s*(\d{4}-\d{2}-\d{2})\s+(\S+)\s*$")


class FredUnavailable(RuntimeError):
    """Every automatic FRED route failed (network or server); the manual folder is the way on."""


class _NotThisSeries(ValueError):
    """The text is readable but does not hold the requested series."""


def fred_csv_link(series_id: str, start: str = DOWNLOAD_START, end: str = DOWNLOAD_END) -> str:
    return f"{FRED_HOST}/graph/fredgraph.csv?id={series_id}&cosd={start}&coed={end}"


def parse_fred_text(text: str, series_id: str, strict: bool = False) -> pd.DataFrame:
    """FRED answer or hand-saved file -> DataFrame(obs_date, value), missing values dropped.

    Accepted: the CSV of the site ('observation_date,<ID>' or 'DATE,<ID>'; comma or semicolon; '.' or empty = missing)
    and the 'DATE VALUE' text list (/data/<ID>.txt). strict=True (files saved by hand): the text itself must say that
    it holds `series_id` (column name, or a 'Series ID:' line). strict=False (a direct answer for a series we asked
    for): a CSV with exactly two columns is accepted whatever its value column is called."""
    text = text.lstrip("﻿")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("empty answer")
    head = lines[0]
    delim = max((",", ";", "\t"), key=head.count)
    cells = [c.strip().strip('"') for c in head.split(delim)]
    if head.count(delim) >= 1 and cells[0].lower() in ("observation_date", "date"):
        names = [c.upper() for c in cells]
        if series_id.upper() in names[1:]:
            j = names.index(series_id.upper(), 1)
        elif not strict and len(cells) == 2:
            j = 1
        else:
            raise _NotThisSeries(f"no column {series_id} (columns: {cells[:5]})")
        raw_dates, raw_vals = [], []
        for row in csv.reader(lines[1:], delimiter=delim):
            if len(row) > len(cells) and any(x.strip() for x in row[len(cells):]):
                raise ValueError(f"row {row[:4]} has more fields than the header "
                                 f"(decimal comma in a comma-separated file? file saved again in Excel?)")
            if len(row) > j:
                raw_dates.append(row[0].strip())
                raw_vals.append(row[j].strip())
    else:
        m = re.search(r"^\s*Series\s*ID\s*:\s*(\S+)", text, re.I | re.M)
        if m and m.group(1).upper() != series_id.upper():
            raise _NotThisSeries(f"the file holds series {m.group(1)}")
        if strict and not m:
            raise _NotThisSeries("no 'Series ID:' line and no CSV header 'observation_date,<series>'")
        pairs = [mm.groups() for mm in map(_FRED_TXT_ROW.match, lines) if mm]
        raw_dates, raw_vals = [p[0] for p in pairs], [p[1] for p in pairs]
    if not raw_dates:
        raise ValueError("no observations found (not a FRED CSV or text list?)")
    ds = pd.Series(raw_dates).str[:10]
    dates = pd.to_datetime(ds, format="%Y-%m-%d", errors="coerce")
    if dates.isna().any():
        raise ValueError(f"date {ds[dates.isna()].iloc[0]!r} is not in YYYY-MM-DD form "
                         f"(file opened and saved again in Excel?)")
    vs = pd.Series(raw_vals)
    missing = vs.str.upper().isin(_FRED_NA)
    num = pd.to_numeric(vs.where(~missing), errors="coerce")
    if (num.isna() & ~missing).any():
        raise ValueError(f"value {vs[num.isna() & ~missing].iloc[0]!r} is not a number "
                         f"(decimal comma? file opened and saved again in Excel?)")
    out = pd.DataFrame({"obs_date": dates, "value": num}).dropna()
    out = out.drop_duplicates("obs_date", keep="last").sort_values("obs_date").reset_index(drop=True)
    if out.empty:
        raise ValueError("no usable observations")
    return out


def _fred_window(df: pd.DataFrame, start: str, end: str, min_rows: int = 50) -> pd.DataFrame:
    """Keep start..end; refuse data that do not cover the sample window."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    w = df[(df["obs_date"] >= s) & (df["obs_date"] <= e)].reset_index(drop=True)
    span = f"data cover {df['obs_date'].min().date()} to {df['obs_date'].max().date()}"
    if len(w) < min_rows:
        raise ValueError(f"only {len(w)} observations between {start} and {end} ({span})")
    if w["obs_date"].iloc[0] > s + pd.Timedelta(days=45):
        raise ValueError(f"first observation {w['obs_date'].iloc[0].date()} is too late, need data from {start} ({span})")
    if w["obs_date"].iloc[-1] < e - pd.Timedelta(days=120):
        raise ValueError(f"last observation {w['obs_date'].iloc[-1].date()} is too early, need data up to {end} ({span})")
    return w


def _write_fred_csv(df: pd.DataFrame, series_id: str, out_csv: str) -> None:
    ensure_dir(os.path.dirname(out_csv))
    body = pd.DataFrame({"observation_date": df["obs_date"].dt.strftime("%Y-%m-%d"), series_id: df["value"]})
    body.to_csv(out_csv, index=False, lineterminator="\n")


def download_fred(series_id: str, out_csv: str, start: str = DOWNLOAD_START, end: str = DOWNLOAD_END,
                  log=None) -> pd.DataFrame:
    import requests
    say = log or (lambda *_a, **_k: None)
    routes = [("site CSV", fred_csv_link(series_id, start, end), True),
              ("site CSV, direct connection", fred_csv_link(series_id, start, end), False),
              ("text list", f"{FRED_HOST}/data/{series_id}.txt", True)]
    errors = []
    for k, (label, url, use_env) in enumerate(routes):
        t0 = time.monotonic()
        try:
            with requests.Session() as s:
                s.trust_env = use_env
                r = s.get(url, headers={"User-Agent": FRED_USER_AGENT, "Accept": "text/csv,text/plain,*/*"},
                          timeout=(FRED_CONNECT_TIMEOUT, FRED_READ_TIMEOUT))
            r.raise_for_status()
            w = _fred_window(parse_fred_text(r.content.decode("utf-8-sig", errors="replace"), series_id), start, end)
            _write_fred_csv(w, series_id, out_csv)
            say(f"  FRED {series_id}: {label} worked ({time.monotonic() - t0:.0f} s)")
            return w
        except Exception as e:                                           # noqa: BLE001
            msg = f"{type(e).__name__}: {str(e)[:140]}"
            errors.append(f"{label}: {msg}")
            say(f"  FRED {series_id}: {label} failed after {time.monotonic() - t0:.0f} s - {msg}")
        if k < len(routes) - 1:
            time.sleep(FRED_PAUSE)
    raise FredUnavailable(f"FRED download failed for {series_id} on all {len(routes)} routes: " + " | ".join(errors))


def scan_manual_fred(folder: str, ids: list[str], start: str = DOWNLOAD_START, end: str = DOWNLOAD_END,
                     log=print) -> dict:
    """Files saved by hand in `folder` (CSV or text list from the FRED site; any file name, also in sub-folders).
    The series is recognised from the file content. Returns {series_id: (path, DataFrame of the sample window)}.
    Raises ValueError when the chosen file for a series does not cover the sample window."""
    if not os.path.isdir(folder):
        return {}
    found: dict[str, list] = {i: [] for i in ids}
    for p in sorted(q for q in glob.glob(os.path.join(folder, "**", "*"), recursive=True) if os.path.isfile(q)):
        base, ext = os.path.basename(p), os.path.splitext(p)[1].lower()
        if base.lower().startswith("readme"):
            continue
        if ext in (".xls", ".xlsx"):
            log(f"  FRED (manual): {base} skipped, Excel files are not read; download the CSV instead")
            continue
        if ext not in (".csv", ".txt"):
            continue
        with open(p, "rb") as f:
            text = f.read().decode("utf-8-sig", errors="replace")
        hit, problems = False, []
        for i in ids:
            try:
                found[i].append((p, parse_fred_text(text, i, strict=True)))
                hit = True
            except _NotThisSeries:
                continue
            except ValueError as e:
                problems.append(f"{i}: {e}")
        if not hit:
            why = problems[0] if problems else f"it holds none of {', '.join(ids)}"
            log(f"  FRED (manual): {base} skipped ({why})")
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    out = {}
    for i, cands in found.items():
        if not cands:
            continue
        cands.sort(key=lambda c: (int(((c[1]["obs_date"] >= s) & (c[1]["obs_date"] <= e)).sum()),
                                  os.path.getmtime(c[0])), reverse=True)
        p, df = cands[0]
        if len(cands) > 1:
            log(f"  FRED (manual): {i}: {len(cands)} matching files, using {os.path.basename(p)} (most complete)")
        try:
            out[i] = (p, _fred_window(df, start, end))
        except ValueError as err:
            raise ValueError(f"{os.path.basename(p)} ({i}): {err}") from err
    return out


def fred_manual_steps(series_ids: list[str], folder: str, start: str = DOWNLOAD_START,
                      end: str = DOWNLOAD_END) -> list[str]:
    lines = ["", "FRED tidak bisa diunduh otomatis dari komputer ini. Tidak ada data yang diganti.",
             "LANGKAH MANUAL (sekali saja, sekitar 2 menit):",
             "  1. Di Chrome, buka tautan berikut satu per satu. Berkas CSV terunduh sendiri (nama berkas bebas):"]
    lines += [f"       {i:9s} {fred_csv_link(i, start, end)}" for i in series_ids]
    lines += [f"  2. Pindahkan berkas-berkas itu ke folder: {folder}",
              "     (jangan dibuka lalu disimpan ulang di Excel; bila isinya tampil sebagai teks di tab, "
              "tekan Ctrl+S dan simpan sebagai .csv)",
              "  3. Jalankan sel ini lagi (Shift+Enter). Seri yang sudah terunduh dilewati.", ""]
    return lines


# ---------------------------------------------------------------------------------------------
# Acquire / freeze / verify
# ---------------------------------------------------------------------------------------------
def raw_antam_path() -> str:
    p = _find_one(os.path.join(C.RAW_DIR, "antam"), ANTAM_FILE)
    if p is None:
        raise FileNotFoundError(
            f"Antam file not found. Place '{ANTAM_FILE}' (the official Antam chart series, see README.md in that folder) "
            f"in {os.path.join(C.RAW_DIR, 'antam')}")
    return p


def raw_bis_path() -> str:
    hits = sorted(glob.glob(os.path.join(C.RAW_DIR, "bis", "*.csv")))
    if not hits:
        raise FileNotFoundError(f"BIS export not found. Place the BIS CSV export of the Indonesian policy "
                                f"rate (wide format, daily series) in {os.path.join(C.RAW_DIR, 'bis')}")
    return hits[0]


def acquire_all(force: bool = False, log=print) -> dict:
    """Download everything that is scripted. Never substitutes anything silently."""
    if C.SYNTHETIC:
        from . import synthetic
        return synthetic.write_world(C.DATA_DIR, log=log)
    ensure_dir(C.DOWNLOAD_DIR)
    fred_dir = os.path.join(C.RAW_DIR, "fred")
    ensure_dir(fred_dir)
    man_path = os.path.join(C.DOWNLOAD_DIR, "MANIFEST.json")
    man = read_json(man_path, {})
    jobs = [(f"yahoo_{k}", "yahoo", t) for k, t in C.YAHOO_TICKERS.items()] + \
           [(f"fred_{k}", "fred", i) for k, i in C.FRED_IDS.items()]
    manual, fred_missing, fred_failed = None, [], False
    for name, kind, ident in jobs:
        out = os.path.join(C.DOWNLOAD_DIR, f"{name}.csv")
        if os.path.exists(out) and name in man and not force:
            log(f"  kept   {name:16s} (downloaded {man[name]['downloaded_at']}; pass force=True to repeat)")
            continue
        if kind == "yahoo":
            df, origin = download_yahoo(ident, out), {"source": f"yahoo:{ident}"}
        else:
            if manual is None:
                try:
                    manual = scan_manual_fred(fred_dir, list(C.FRED_IDS.values()), log=log)
                except ValueError as e:
                    raise RuntimeError(
                        f"FRED file saved by hand cannot be used: {e}. Download that file again (do not open and "
                        f"save it again in Excel), replace it in {fred_dir}, and run this cell again.") from e
            if ident in manual:
                path, df = manual[ident]
                _write_fred_csv(df, ident, out)
                origin = {"source": f"manual:fred:{ident}", "manual_file": os.path.basename(path),
                          "manual_file_sha256": sha256_file(path)}
                log(f"  FRED {ident}: taken from the file saved by hand, {os.path.basename(path)}")
            elif fred_failed:
                fred_missing.append(ident)
                log(f"  FRED {ident}: not tried again (the earlier FRED download failed)")
                continue
            else:
                try:
                    df, origin = download_fred(ident, out, log=log), {"source": f"fred:{ident}"}
                except FredUnavailable:
                    fred_failed = True
                    fred_missing.append(ident)
                    continue
        man[name] = {"file": os.path.basename(out), **origin, "sha256": sha256_file(out),
                     "rows": int(len(df)), "downloaded_at": now_iso()}
        write_json(man_path, man)
        log(f"  loaded {name:16s} {len(df):6d} rows  {man[name]['sha256']}")
    if fred_missing:
        for line in fred_manual_steps(fred_missing, fred_dir):
            log(line)
        raise RuntimeError(f"FRED: no data yet for {', '.join(fred_missing)}. Follow the LANGKAH MANUAL printed above, "
                           f"then run this cell again. Nothing was substituted.")
    man["jisdor"] = acquire_jisdor(man.get("jisdor"), force, log)
    man["_versions"] = versions()
    write_json(man_path, man)
    return man


def jisdor_manual_steps(folder: str) -> list[str]:
    return ["", "JISDOR tidak bisa diunduh otomatis dari komputer ini. Tidak ada data yang diganti.",
            "LANGKAH MANUAL (sekali saja):",
            f"  1. Di Chrome, buka {jisdor.BI_PAGE}",
            f"  2. Isi \"Dari Tanggal\" {C.SAMPLE_START} dan \"Sampai Tanggal\" {C.SAMPLE_END}, tampilkan tabelnya, lalu tekan \"Unduh\".",
            "     Bila situs membatasi panjang periode, unduh per tahun; beberapa berkas tidak masalah.",
            f"  3. Simpan semua berkas hasil unduhan ke folder: {folder}",
            "     (apa adanya, tanpa disunting)",
            "  4. Jalankan sel ini lagi (Shift+Enter). Seri yang sudah terunduh dilewati.", ""]


def acquire_jisdor(prev: dict | None, force: bool, log=print) -> dict:
    out = os.path.join(C.DOWNLOAD_DIR, "jisdor.csv")
    manual = jisdor.load_manual(os.path.join(C.RAW_DIR, "jisdor")) if os.path.isdir(os.path.join(C.RAW_DIR, "jisdor")) else None
    if manual is not None:
        manual.to_csv(out, index=False)
        files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(C.RAW_DIR, "jisdor", "*"))
                       if not os.path.basename(p).lower().startswith("readme"))
        log(f"  JISDOR from MANUAL files in data/raw/jisdor ({len(files)} file(s), {len(manual)} rows)")
        return {"file": "jisdor.csv", "source": "manual:" + ",".join(files), "sha256": sha256_file(out),
                "rows": int(len(manual)), "downloaded_at": now_iso()}
    if prev and os.path.exists(out) and not force:
        log(f"  kept   jisdor            (downloaded {prev['downloaded_at']}; pass force=True to repeat)")
        return prev
    try:
        df = jisdor.download(C.SAMPLE_START, C.SAMPLE_END, out)
    except Exception as e:                                               # noqa: BLE001
        log(f"  JISDOR: web service failed ({str(e)[:240]})")
        for line in jisdor_manual_steps(os.path.join(C.RAW_DIR, "jisdor")):
            log(line)
        raise RuntimeError(f"JISDOR script failed: {str(e)[:240]}. Nothing was substituted. Follow the LANGKAH "
                           f"MANUAL printed above, then run this cell again.") from e
    log(f"  loaded jisdor           {len(df):6d} rows (Bank Indonesia web service)")
    return {"file": "jisdor.csv", "source": "bi:getSubKursJisdor3", "sha256": sha256_file(out),
            "rows": int(len(df)), "downloaded_at": now_iso()}


def source_files(frozen: bool) -> dict:
    """File paths of every input, from the frozen folder or from raw+downloads."""
    if frozen:
        d = C.FROZEN_DIR
        return {"antam": os.path.join(d, "antam.csv"), "bis": os.path.join(d, "bis.csv"),
                "jisdor": os.path.join(d, "jisdor.csv"),
                **{f"yahoo_{k}": os.path.join(d, f"yahoo_{k}.csv") for k in C.YAHOO_TICKERS},
                **{f"fred_{k}": os.path.join(d, f"fred_{k}.csv") for k in C.FRED_IDS}}
    d = C.DOWNLOAD_DIR
    return {"antam": raw_antam_path(), "bis": raw_bis_path(), "jisdor": os.path.join(d, "jisdor.csv"),
            **{f"yahoo_{k}": os.path.join(d, f"yahoo_{k}.csv") for k in C.YAHOO_TICKERS},
            **{f"fred_{k}": os.path.join(d, f"fred_{k}.csv") for k in C.FRED_IDS}}


def freeze(log=print) -> dict:
    """Copy every input into data/frozen with its hash. Later steps stop if any hash changes."""
    files = source_files(frozen=False)
    ensure_dir(C.FROZEN_DIR)
    entries = {}
    for key, src in files.items():
        if not os.path.exists(src):
            raise FileNotFoundError(f"cannot freeze: missing {key} ({src})")
        dst = os.path.join(C.FROZEN_DIR, os.path.basename(src) if key not in ("antam", "bis") else f"{key}.csv")
        shutil.copyfile(src, dst)
        entries[key] = {"file": os.path.basename(dst), "sha256": sha256_file(dst), "bytes": os.path.getsize(dst)}
    master = combine_hashes([entries[k]["sha256"] for k in sorted(entries)])
    man = read_json(os.path.join(C.DOWNLOAD_DIR, "MANIFEST.json"), {})
    rec = {"frozen_at": now_iso(), "files": entries, "master_hash": master, "protocol": C.PROTOCOL,
           "config_hash": C.CONFIG_HASH, "download_manifest": man, "versions": versions()}
    write_json(os.path.join(C.FROZEN_DIR, "FROZEN.json"), rec)
    log(f"frozen {len(entries)} files, master hash {master}")
    return rec


def verify_frozen() -> dict:
    rec = read_json(os.path.join(C.FROZEN_DIR, "FROZEN.json"))
    if rec is None:
        raise FileNotFoundError("data are not frozen yet: run notebook 00 first")
    bad = []
    for key, e in rec["files"].items():
        p = os.path.join(C.FROZEN_DIR, e["file"])
        if not os.path.exists(p) or sha256_file(p) != e["sha256"]:
            bad.append(key)
    if bad:
        raise RuntimeError(f"frozen data changed or missing: {bad}. Restore the frozen files or start again "
                           f"from notebook 00 (all later results depend on these files).")
    return rec


# ---------------------------------------------------------------------------------------------
# Bundle
# ---------------------------------------------------------------------------------------------
@dataclass
class Bundle:
    antam: pd.DataFrame                       # one row per Antam working day
    ext: dict                                 # name -> DataFrame(obs_date, value, birth)
    gc_clean: pd.DataFrame                    # cleaned GC return carrier (same schema)
    usdidr: pd.DataFrame | None               # Yahoo FX (JISDOR date check only)
    meta: dict = field(default_factory=dict)
    data_hash: str = ""
    raw_levels: dict = field(default_factory=dict)   # name -> DataFrame(obs_date, value) before births


def clean_gc(gc: pd.DataFrame, gld: pd.DataFrame, thr: float = C.GC_GLD_ANOMALY):
    """Replace GC daily return by GLD return on anomaly days (|r_GC - r_GLD| > thr). Returns
    (cleaned level carrier DataFrame(obs_date,value), anomaly dates, corr of raw returns)."""
    a = gc.set_index("obs_date")["value"]
    b = gld.set_index("obs_date")["value"]
    both = a.index.intersection(b.index)
    ra = np.log(a.loc[both]).diff()
    rb = np.log(b.loc[both]).diff()
    anomaly = ra.index[(ra - rb).abs() > thr]
    corr = float(pd.concat([ra, rb], axis=1).dropna().corr().iloc[0, 1])
    r_gc = np.log(a).diff()
    r_clean = r_gc.copy()
    r_clean.loc[r_clean.index.intersection(anomaly)] = rb.loc[r_clean.index.intersection(anomaly)]
    lvl = np.exp(r_clean.fillna(0.0).cumsum())
    return pd.DataFrame({"obs_date": lvl.index, "value": lvl.values}), pd.DatetimeIndex(anomaly), corr


def build_bundle(frozen: bool = True, clock_fix: dict | None = None) -> Bundle:
    """Read all inputs (frozen by default), attach birth times, return a Bundle."""
    fx = clock_fix or {}
    paths = source_files(frozen)
    antam, ameta = load_antam(paths["antam"], int(fx.get("antam_shift_workdays", 0)))
    if C.QUICK:
        antam = antam.iloc[-C.QUICK_N_DAYS:]
    raw = {}
    for k in ("ihsg", "sp500", "dxy", "vix", "gc", "gld", "usdidr"):
        raw[k] = read_yahoo_csv(paths[f"yahoo_{k}"])
    for k in C.FRED_IDS:
        raw[k] = read_fred_csv(paths[f"fred_{k}"])
    raw["bi_rate"] = load_bis_policy_rate(paths["bis"])
    jis = pd.read_csv(paths["jisdor"], parse_dates=["obs_date"])
    js = int(fx.get("jisdor_shift_workdays", 0))
    if js:
        jis["obs_date"] = jis["obs_date"] + pd.offsets.BDay(js)
    raw["jisdor"] = jis[["obs_date", "value"]]
    gc_clean, anomalies, corr = clean_gc(raw["gc"], raw["gld"])
    ext = {}
    for k in list(C.MACRO) + ["gc", "gld"]:
        ext[k] = clock.make_series(k, raw[k]["obs_date"], raw[k]["value"])
    gcc = clock.make_series("gc", gc_clean["obs_date"], gc_clean["value"])
    usd = clock.make_series("usdidr", raw["usdidr"]["obs_date"], raw["usdidr"]["value"])
    meta = {"antam": ameta, "gc_gld_corr_all": corr, "gc_anomaly_dates": [str(d.date()) for d in anomalies],
            "n_gc_anomalies": int(len(anomalies)), "clock_fix": fx,
            "series_rows": {k: int(len(v)) for k, v in ext.items()}}
    parts = [hash_frame(antam[["p_first", "p_last", "n_updates"]].astype(float))]
    parts += [hash_frame(v.set_index("obs_date")[["value"]]) for k, v in sorted(ext.items())]
    data_hash = combine_hashes(parts)
    return Bundle(antam=antam, ext=ext, gc_clean=gcc, usdidr=usd, meta=meta, data_hash=data_hash, raw_levels=raw)
