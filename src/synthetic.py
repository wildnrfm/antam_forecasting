"""Synthetic data world used ONLY to test the code end to end (TA_SYNTHETIC=1).

The world writes files in exactly the formats the real sources produce (Antam chart CSV with weekend
rows / undated rows / multi-update days, BIS wide CSV, Yahoo-style CSVs, FRED CSVs, a manual JISDOR table in
English format), so every reader, birth-time rule, design and statistic runs on it. It carries a planted
structure so the pipeline can be checked for what it should find:

  * Antam's morning price already contains the latest US gold close and JISDOR born before the update
    (adjustment speed KAPPA < 1) plus a mean-reverting premium and noise;
  * therefore information that arrives AFTER the update and BEFORE the next update (the US close of day d)
    predicts the next Antam return (W2 beats W1), gold content beats macro-only content, and a gold series
    lagged by 20 days (placebo) carries no information;
  * the macro series are weakly related to gold and FX, so design 4 gains less than design 5.

Nothing here is real data. Results from this world must never be interpreted.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import clock, config as C
from .common import ensure_dir, now_iso, sha256_file, write_json

KAPPA = 0.75            # share of the gap to the fundamental value closed at each morning update
PREM_MEAN = 0.20        # Antam premium over gold x FX / 31.1035 (log)
TRUTH = {"kappa": KAPPA, "prem_mean": PREM_MEAN}


def _calendar(rng, start, end):
    wd = pd.bdate_range(start, end)
    antam = wd[np.sort(rng.choice(len(wd), size=len(wd) - 198, replace=False))]
    us = wd[np.sort(rng.choice(len(wd), size=len(wd) - int(9 * len(wd) / 261), replace=False))]
    idx = wd[np.sort(rng.choice(len(wd), size=len(wd) - int(14 * len(wd) / 261), replace=False))]
    return wd, antam, us, idx


def make_world(seed: int = 7, start: str = "2010-01-04", end: str = "2026-08-03", label_shift: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    wd, antam_days, us_days, idx_days = _calendar(rng, start, end)
    n = len(wd)
    z = lambda: rng.standard_normal(n)

    # --- US drivers (per weekday; masked later) --------------------------------------------------
    dxy_r = 0.004 * z()
    spx_r = 0.010 * z()
    vix_r = -3.0 * spx_r + 0.04 * z()
    ust_d = 0.04 * z()
    real_d = 0.8 * ust_d + 0.02 * z()
    sv = np.zeros(n)
    for i in range(1, n):
        sv[i] = 0.97 * sv[i - 1] + 0.15 * rng.standard_normal()
    gold_r = 0.00030 - 0.8 * dxy_r - 0.06 * real_d + 0.009 * np.exp(0.3 * sv) * z()
    fx_r = 0.00013 + 0.5 * dxy_r - 0.2 * spx_r + 0.0032 * z()
    ihsg_r = 0.5 * np.r_[0, spx_r[:-1]] + 0.008 * z()

    G = 1100.0 * np.exp(np.cumsum(gold_r))                   # true gold, USD/oz, per weekday
    F = 9400.0 * np.exp(np.cumsum(fx_r))                     # JISDOR, IDR/USD
    SPX = 1100.0 * np.exp(np.cumsum(spx_r))
    DXY = 80.0 * np.exp(np.cumsum(dxy_r))
    vix = np.zeros(n)
    vix[0] = np.log(20.0)
    for i in range(1, n):
        vix[i] = vix[i - 1] + vix_r[i] - 0.03 * (vix[i - 1] - np.log(20.0))
    VIX = np.exp(vix)
    DGS = np.clip(3.5 + np.cumsum(ust_d) * 0.15, 0.3, 6.0)
    DFII = DGS - 1.8 + np.cumsum(0.02 * z()) * 0.1
    IHSG = 2500.0 * np.exp(np.cumsum(ihsg_r))

    # --- gold as observed by Yahoo ---------------------------------------------------------------
    carry = np.cumsum((rng.random(n) < 1 / 22) * rng.choice([-0.004, 0.004], size=n))   # roll offsets (< 1.5 pp)
    GCo = G * np.exp(carry)
    glitch = rng.choice(np.arange(10, n - 10), size=10, replace=False)
    GCg = GCo.copy()
    GCg[glitch] = GCg[glitch] * np.exp(rng.choice([-0.035, 0.035], size=10))             # one-day bad prints
    GLDo = (G / 10.0) * np.exp(0.0015 * z())

    ser = lambda a, days: pd.Series(np.asarray(a), index=wd).reindex(days)
    gc_u, gld_u = ser(GCg, us_days), ser(GLDo, us_days)
    spx_u, dxy_u, vix_u = ser(SPX, us_days), ser(DXY, us_days), ser(VIX, us_days)
    dgs_u, dfii_u = ser(DGS, us_days), ser(DFII, us_days)
    ihsg_x = ser(IHSG, idx_days)
    jis_x = ser(F, idx_days)
    usdidr_y = ser(F * np.exp(0.002 * z()), idx_days)

    # --- policy rates ---------------------------------------------------------------------------
    allday = pd.date_range("2005-07-05", "2026-09-03", freq="D")
    bi = pd.Series(np.nan, index=allday)
    level, cur = 5.75, []
    ch = rng.random(len(allday)) < 1 / 90
    steps = rng.choice([-0.25, 0.25], size=len(allday))
    for i in range(len(allday)):
        level = float(np.clip(level + (steps[i] if ch[i] else 0.0), 3.0, 9.0))
        cur.append(level)
    bi[:] = cur
    bi[(allday.dayofweek >= 5)] = np.nan
    ff_months = pd.date_range("2009-06-01", "2026-09-01", freq="MS")
    ff = pd.Series(np.clip(0.15 + np.cumsum(0.03 * rng.standard_normal(len(ff_months))) * 0.5 + 1.0, 0.05, 5.5),
                   index=ff_months)

    # --- Antam ---------------------------------------------------------------------------------
    ad = list(antam_days)
    tfirst = []
    for d in ad:
        t = 8 * 60 + 15 + rng.normal(0, 12)
        tfirst.append(d + pd.Timedelta(minutes=float(np.clip(t, 6 * 60 + 45, 9 * 60 + 45))))
    tfirst = pd.DatetimeIndex(tfirst)
    us_births = clock.birth_times("gc", us_days)
    jis_births = clock.birth_times("jisdor", idx_days)
    g_true = pd.Series(G, index=wd).reindex(us_days).to_numpy()
    f_true = pd.Series(F, index=wd).reindex(idx_days).to_numpy()
    pu = clock.asof_positions(us_births.to_numpy(), tfirst.to_numpy())
    pj = clock.asof_positions(jis_births.to_numpy(), tfirst.to_numpy())
    prem = PREM_MEAN
    lnA = np.log(g_true[max(pu[0], 0)] * f_true[max(pj[0], 0)] / C.TROY_OUNCE_G) + PREM_MEAN
    first_price = np.zeros(len(ad))
    for i in range(len(ad)):
        prem = PREM_MEAN + 0.9 * (prem - PREM_MEAN) + 0.0025 * rng.standard_normal()
        lnV = np.log(g_true[max(pu[i], 0)]) + np.log(f_true[max(pj[i], 0)]) - np.log(C.TROY_OUNCE_G) + prem
        lnA = lnA + KAPPA * (lnV - lnA) + 0.0015 * rng.standard_normal()
        first_price[i] = np.round(np.exp(lnA) / 1000.0) * 1000.0
    rows = []
    undated = rng.random(len(ad)) < 0.19
    odd = rng.choice(len(ad), size=3, replace=False)
    for i, d in enumerate(ad):
        stamp = tfirst[i]
        if undated[i]:
            stamp = d
        if i == odd[0]:
            stamp = d + pd.Timedelta(hours=1)
        if i == odd[1]:
            stamp = d + pd.Timedelta(hours=5, minutes=2, seconds=53)
        rows.append((stamp, first_price[i]))
        if rng.random() < 0.035:                                  # later updates the same day
            for k in range(int(rng.integers(1, 3))):
                st = d + pd.Timedelta(hours=float(rng.uniform(10, 15)))
                rows.append((st, np.round(first_price[i] * (1 + rng.normal(0, 0.002)) / 1000.0) * 1000.0))
        if undated[i] and rng.random() < 0.04:                    # mixed day: midnight stamp + dated row
            rows.append((tfirst[i] + pd.Timedelta(minutes=20), first_price[i]))
    for k in range(1, len(ad)):                                   # weekend rows (ignored by the pipeline)
        gap = (ad[k] - ad[k - 1]).days
        if ad[k].dayofweek == 0 and gap >= 3:
            fri = first_price[k - 1]
            if rng.random() < 0.67:
                rows.append((ad[k - 1] + pd.Timedelta(days=1, hours=float(rng.uniform(7, 9))),
                             np.round(fri * (1 + rng.normal(0, 0.001)) / 1000.0) * 1000.0))
            if rng.random() < 0.33:
                rows.append((ad[k - 1] + pd.Timedelta(days=2, hours=float(rng.uniform(6.5, 9))),
                             np.round(fri * (1 + rng.normal(0, 0.001)) / 1000.0) * 1000.0))
    rows.sort(key=lambda r: r[0])
    antam = pd.DataFrame(rows, columns=["stamp", "price"])
    if label_shift:
        antam["stamp"] = antam["stamp"] - pd.offsets.BDay(label_shift)
    return {"antam": antam, "gc": gc_u, "gld": gld_u, "sp500": spx_u, "dxy": dxy_u, "vix": vix_u,
            "dgs10": dgs_u, "dfii10": dfii_u, "ihsg": ihsg_x, "jisdor": jis_x, "usdidr": usdidr_y,
            "bi": bi, "fedfunds": ff, "us_days": us_days, "idx_days": idx_days}


# ---------------------------------------------------------------------------------------------
def _yahoo_csv(s: pd.Series, path: str, rng) -> None:
    c = s.dropna()
    df = pd.DataFrame({"Open": c * (1 + 0.002 * rng.standard_normal(len(c))),
                       "High": c * 1.004, "Low": c * 0.996, "Close": c, "Adj Close": c * 0.98,
                       "Volume": rng.integers(1000, 100000, len(c))})
    df.index.name = "Date"
    df.to_csv(path)


def _fred_csv(s: pd.Series, col: str, path: str, daily_days=None) -> None:
    if daily_days is not None:
        s = s.reindex(pd.bdate_range(s.index.min(), s.index.max()))
    out = pd.DataFrame({"observation_date": s.index.strftime("%Y-%m-%d"), col: s.round(4).values})
    out.to_csv(path, index=False)


def _bis_csv(bi: pd.Series, path: str) -> None:
    lines = ["Time Series Search Export,Search term,Search filters,,Last update of Central bank policy rates data,"
             "Downloaded at,Source,Source URL,Download URL,About Central bank policy rates",
             ",,,,2026-09-10,2026-09-11 10:07 CEST,BIS,https://data.bis.org/example,https://data.bis.org/example,"
             "https://data.bis.org/topics/CBPOL",
             "",
             "KEY:Timeseries Key,BIS:WS_CBPOL(1.0):D.ID,BIS:WS_CBPOL(1.0):M.ID",
             "FREQ:Frequency,D:Daily,M:Monthly",
             "REF_AREA:Reference area,ID:Indonesia,ID:Indonesia",
             "Unit,Per cent per year,Per cent per year",
             "Unit multiplier,Units,Units",
             "TIME_PERIOD:Period"]
    for d, v in bi.items():
        dv = "" if pd.isna(v) else f"{v:g}"
        lines.append(f"{d:%Y-%m-%d},{dv}" + (f",{v:g}" if d.is_month_end and not pd.isna(v) else ""))
    with open(path, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(lines) + "\n")


def _jisdor_html(s: pd.Series, path: str) -> None:
    """English-format table as Bank Indonesia shows it: '13 November 2026' | 'Rp 18,218.00', newest first."""
    rows = "".join(f"<tr><td>{d.day} {d:%B %Y}</td><td>Rp {v:,.2f}</td></tr>" for d, v in s.dropna().sort_index(ascending=False).items())
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"<html><body><table><tr><th>Date</th><th>Rates</th></tr>{rows}</table></body></html>")


def write_world(data_dir: str, seed: int = 7, log=print, label_shift: int = 0) -> dict:
    """Write the synthetic world in the real file layout. Returns the download manifest."""
    w = make_world(seed, label_shift=label_shift)
    rng = np.random.default_rng(seed + 1)
    raw, dl = os.path.join(data_dir, "raw"), os.path.join(data_dir, "downloads")
    for sub in ("antam", "bis", "jisdor"):
        ensure_dir(os.path.join(raw, sub))
    ensure_dir(dl)
    a = w["antam"]
    pd.DataFrame({"Time (ms)": ((a["stamp"] - pd.Timestamp("1970-01-01")) // pd.Timedelta(milliseconds=1)).astype("int64"),
                  "Gold Price": a["price"].astype("int64"),
                  "Date": a["stamp"].dt.strftime("%Y-%m-%d %H:%M:%S")}).to_csv(
        os.path.join(raw, "antam", "Antam_official_chart.csv"), index=False)
    _bis_csv(w["bi"], os.path.join(raw, "bis", "bis_bi_rate_export.csv"))
    _jisdor_html(w["jisdor"], os.path.join(raw, "jisdor", "jisdor_table.xls"))
    man = {}
    for name, key in (("yahoo_ihsg", "ihsg"), ("yahoo_sp500", "sp500"), ("yahoo_dxy", "dxy"), ("yahoo_vix", "vix"),
                      ("yahoo_gc", "gc"), ("yahoo_gld", "gld"), ("yahoo_usdidr", "usdidr")):
        p = os.path.join(dl, f"{name}.csv")
        _yahoo_csv(w[key], p, rng)
        man[name] = {"file": os.path.basename(p), "source": "synthetic", "sha256": sha256_file(p),
                     "rows": int(w[key].notna().sum()), "downloaded_at": now_iso()}
    for name, key, col, daily in (("fred_ust10y", "dgs10", "DGS10", True), ("fred_real10y", "dfii10", "DFII10", True),
                                  ("fred_fedfunds", "fedfunds", "FEDFUNDS", None)):
        p = os.path.join(dl, f"{name}.csv")
        _fred_csv(w[key], col, p, daily)
        man[name] = {"file": os.path.basename(p), "source": "synthetic", "sha256": sha256_file(p),
                     "rows": int(w[key].notna().sum()), "downloaded_at": now_iso()}
    from . import sources
    man["jisdor"] = sources.acquire_jisdor(None, True, log)
    man["_synthetic"] = {"seed": seed, "truth": TRUTH, "label_shift": label_shift}
    write_json(os.path.join(dl, "MANIFEST.json"), man)
    with open(os.path.join(data_dir, "SYNTHETIC_WORLD.txt"), "w", encoding="utf-8") as f:
        f.write("SYNTHETIC DATA. Generated by src/synthetic.py to test the code. Never use for results.\n")
    log("synthetic world written to " + data_dir)
    return man
