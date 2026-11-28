"""Automatic gates and integrity checks.

    data_gates            coverage, duplicates, plausibility, GC-GLD correlation (stops the run before any training)
    antam spot check      10 random dates against the official chart, filled in by the researcher
    Pilot 0 clock checks  stamp range, lead-lag of Antam against gold, JISDOR date check, GC anomalies
    birth_audit           every external value used by a design was born before the stop (and the next one was not)
    mutation_test         values born after the stop are corrupted on purpose; earlier features must not change
    placebo_alignment     design 6 contains exactly the gold of design 5 lagged by 20 Antam working days
"""
from __future__ import annotations

import copy
import os
import re

import numpy as np
import pandas as pd

from . import clock, config as C, designs as D, splits
from .common import now_iso, read_json, write_json


# ---------------------------------------------------------------------------------------------
# Data gates
# ---------------------------------------------------------------------------------------------
def _row(check, status, detail):
    return {"check": check, "status": status, "detail": detail}


def data_gates(bundle) -> pd.DataFrame:
    rows = []
    A = bundle.antam
    start, end = pd.Timestamp(C.SAMPLE_START), pd.Timestamp(C.SAMPLE_END)
    rows.append(_row("Antam: first date within 14 days of the sample start",
                     "PASS" if A.index[0] <= start + pd.Timedelta(days=14) or C.QUICK else "FAIL", f"first date {A.index[0].date()}"))
    rows.append(_row("Antam: last date within 7 days of the sample end",
                     "PASS" if A.index[-1] >= end - pd.Timedelta(days=7) or C.QUICK else "FAIL", f"last date {A.index[-1].date()}"))
    gaps = A.index.to_series().diff().dt.days.dropna()
    rows.append(_row(f"Antam: no gap longer than {C.MAX_ANTAM_GAP_DAYS} calendar days (Idul Fitri closures reach 13)",
                     "PASS" if gaps.max() <= C.MAX_ANTAM_GAP_DAYS else "FAIL", f"largest gap {int(gaps.max())} days"))
    long_gaps = gaps[gaps > 7]
    rows.append(_row("Antam: gaps longer than 7 calendar days (listed; they should fall in Idul Fitri collective-leave weeks)", "INFO",
                     "; ".join(f"{(d - pd.Timedelta(days=int(n))).date()} -> {d.date()} ({int(n)} d)" for d, n in long_gaps.items())
                     or "none"))
    rows.append(_row("Antam: unique dates", "PASS" if A.index.is_unique else "FAIL", f"{len(A)} working days"))
    p = A["p_first"].to_numpy(dtype=float)
    ok_p = np.isfinite(p).all() and (p > 0).all() and (p > 1e5).all() and (p < 2e7).all()
    rows.append(_row("Antam: prices finite, positive and plausible (IDR per gram, 1e5 to 2e7)", "PASS" if ok_p else "FAIL",
                     f"min {np.nanmin(p):,.0f}  max {np.nanmax(p):,.0f}"))
    r = np.abs(np.diff(np.log(p)))
    rows.append(_row("Antam: no daily jump above 20 %", "PASS" if r.max() < 0.20 else "FAIL",
                     f"largest daily change {100 * r.max():.2f} % ({int((r > 0.10).sum())} days above 10 %)"))
    rows.append(_row("Antam: share of days with unchanged price (reported, announced price is not a transaction price)",
                     "INFO", f"{100 * float((np.diff(p) == 0).mean()):.1f} % of days"))
    rows.append(_row("Antam: first-update stamps outside 06:30-16:00 (listed in Pilot 0)", "INFO",
                     f"{int(A['out_of_range'].sum())} days; undated share {100 * float(A['undated'].mean()):.1f} %"))
    raw = bundle.raw_levels
    positive = {"ihsg", "sp500", "dxy", "vix", "gc", "gld", "usdidr", "jisdor"}
    names = list(C.MACRO) + ["gc", "gld", "usdidr"]
    for k in names:
        df = raw[k]
        monthly = k == "fedfunds"
        need_from = max(start, pd.Timestamp(C.SERIES_FIRST_DATE.get(k, C.SAMPLE_START)))   # a series cannot cover dates before it existed
        first_ok = df["obs_date"].min() <= need_from + pd.Timedelta(days=(40 if monthly else 14))
        last_ok = df["obs_date"].max() >= end - pd.Timedelta(days=(75 if monthly else 14)) or C.QUICK
        dup = int(df["obs_date"].duplicated().sum())
        rows.append(_row(f"{k}: covers the sample" + (f" (from its start on {need_from.date()})" if need_from > start else ""),
                         "PASS" if first_ok and last_ok else "FAIL",
                         f"{df['obs_date'].min().date()} .. {df['obs_date'].max().date()} ({len(df)} rows)"))
        if df["obs_date"].min() > start + pd.Timedelta(days=60):
            rows.append(_row(f"{k}: starts after the sample start (every design shares one warm-up, so training of ALL designs "
                             f"begins after it; validation and test windows do not move)", "INFO",
                             f"first observation {df['obs_date'].min().date()}"))
        rows.append(_row(f"{k}: no duplicate dates", "PASS" if dup == 0 else "FAIL", f"{dup} duplicates"))
        v = df["value"].to_numpy(dtype=float)
        if k in positive:
            rows.append(_row(f"{k}: positive and finite", "PASS" if np.isfinite(v).all() and (v > 0).all() else "FAIL",
                             f"min {np.nanmin(v):,.4g}  max {np.nanmax(v):,.4g}"))
    jis = raw["jisdor"].sort_values("obs_date").reset_index(drop=True)
    jv = jis["value"]
    rows.append(_row("JISDOR: plausible range (5,000 to 30,000 IDR per USD)", "PASS" if jv.between(5e3, 3e4).all() else "FAIL",
                     f"min {jv.min():,.0f} max {jv.max():,.0f}"))
    jr = np.abs(np.log(jv.to_numpy(dtype=float))[1:] - np.log(jv.to_numpy(dtype=float))[:-1])
    jw = int(np.argmax(jr)) + 1
    rows.append(_row(f"JISDOR: no daily change above {100 * C.JISDOR_MAX_DAILY_CHANGE:.0f} %", "PASS" if jr.max() < C.JISDOR_MAX_DAILY_CHANGE else "FAIL",
                     f"largest daily change {100 * jr.max():.2f} % on {jis['obs_date'].iloc[jw].date()}"))
    both = jis.merge(raw["usdidr"][["obs_date", "value"]].rename(columns={"value": "yahoo"}), on="obs_date")
    if len(both) >= 200:
        rel = (both["value"] / both["yahoo"] - 1.0).abs()
        share = float((rel > C.FX_AGREE_TOL).mean())
        rows.append(_row(f"JISDOR agrees with USDIDR=X (Yahoo) in level: at most {100 * C.FX_AGREE_MAX_SHARE:.0f} % of the shared dates "
                         f"differ by more than {100 * C.FX_AGREE_TOL:.0f} % (a wrong date order shows up here)",
                         "PASS" if share <= C.FX_AGREE_MAX_SHARE else "FAIL",
                         f"{100 * share:.2f} % of {len(both)} shared dates; median difference {100 * float(rel.median()):.2f} %"))
    else:
        rows.append(_row("JISDOR agrees with USDIDR=X (Yahoo) in level", "FAIL", f"only {len(both)} shared dates (at least 200 are needed)"))
    bv = raw["bi_rate"]["value"]
    rows.append(_row("BI rate: plausible range (0 to 20 %)", "PASS" if bv.between(0, 20).all() else "FAIL",
                     f"min {bv.min():.2f} max {bv.max():.2f}"))
    corr = bundle.meta["gc_gld_corr_all"]
    rows.append(_row(f"GC vs GLD daily return correlation >= {C.GC_GLD_MIN_CORR:.2f}", "PASS" if corr >= C.GC_GLD_MIN_CORR else "FAIL",
                     f"correlation {corr:.3f}"))
    na = bundle.meta["n_gc_anomalies"]
    rows.append(_row("GC contract-roll / anomaly days (|r_GC - r_GLD| > 1.5 pp; return replaced by GLD return)",
                     "INFO" if na <= 0.05 * len(A) else "WARN", f"{na} days ({100 * na / max(1, len(A)):.2f} % of Antam days)"))
    return pd.DataFrame(rows)


def assert_gates(df: pd.DataFrame) -> None:
    bad = df[df["status"] == "FAIL"]
    if len(bad):
        raise RuntimeError("DATA GATE FAILED - nothing was trained.\n" + "\n".join(f"  - {r.check}: {r.detail}" for r in bad.itertuples()))


# ---------------------------------------------------------------------------------------------
# Antam spot check against the official chart
# ---------------------------------------------------------------------------------------------
def spot_check_path() -> str:
    return os.path.join(C.RAW_DIR, "antam_spot_check.csv")


def make_spot_check_template(bundle, n: int = C.ANTAM_SPOT_CHECK_N, seed: int = 2026) -> pd.DataFrame:
    A = bundle.antam
    rng = np.random.default_rng(seed)
    pos = np.sort(rng.choice(len(A), size=min(n, len(A)), replace=False))
    return pd.DataFrame({"date": [d.date().isoformat() for d in A.index[pos]], "dataset_first_price": A["p_first"].to_numpy()[pos],
                         "dataset_last_price": A["p_last"].to_numpy()[pos], "official_price": ""})


def parse_price(x) -> float:
    """A price typed by hand, as Indonesian pages and Excel write it: 2450000, 2.450.000, Rp 2.450.000, 2,450,000,
    2.450.000,00 and 2,450,000.00 all give 2450000.0. NaN when nothing readable is there."""
    t = re.sub(r"[^0-9.,]", "", str(x))
    if not re.search(r"\d", t):
        return float("nan")
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", t):                 # thousands separators only
        t = re.sub(r"[.,]", "", t)
    elif re.fullmatch(r"\d{1,3}(\.\d{3})+,\d+", t):             # 2.450.000,00
        t = t.replace(".", "").replace(",", ".")
    elif re.fullmatch(r"\d{1,3}(,\d{3})+\.\d+", t):             # 2,450,000.00
        t = t.replace(",", "")
    elif t.count(",") == 1 and "." not in t:                    # 2450000,5
        t = t.replace(",", ".")
    else:
        t = t.replace(",", "")
    try:
        return float(t)
    except ValueError:
        return float("nan")


def _read_manual_csv(path: str) -> pd.DataFrame:
    """A hand-edited CSV, whatever Excel did to it: comma, semicolon or tab as separator, with or without BOM."""
    with open(path, encoding="utf-8-sig", errors="replace", newline="") as f:
        head = f.readline()
    sep = ";" if head.count(";") > head.count(",") else ("\t" if head.count("\t") > head.count(",") else ",")
    return pd.read_csv(path, dtype=str, sep=sep, encoding="utf-8-sig", encoding_errors="replace")


def evaluate_spot_check(bundle) -> dict:
    """status: 'passed' | 'failed' | 'pending' (file missing or not filled in).
    The ten dates are the template dates of the current data (the same every time). A date column that Excel has
    rewritten (04/03/2020) is therefore not trusted: rows are then matched by position."""
    path = spot_check_path()
    if not os.path.exists(path):
        return {"status": "pending", "reason": f"no file {path}"}
    df = _read_manual_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "official_price" not in df.columns:
        return {"status": "pending", "reason": "the file lacks the column official_price"}
    want = make_spot_check_template(bundle)["date"].tolist()
    if len(df) != len(want):
        return {"status": "pending", "reason": f"the file must have {len(want)} rows but has {len(df)}; delete it and run "
                                               f"notebook 00 again for a fresh template"}
    have = df["date"].astype(str).str.strip().tolist() if "date" in df.columns else []
    if have and all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", h) for h in have):
        if sorted(have) != sorted(want):
            return {"status": "pending", "reason": "the dates in the file are not the template dates of the current data; "
                                                   "delete the file and run notebook 00 again for a fresh template"}
        dates = have
    else:
        dates = want
    prices = [parse_price(v) for v in df["official_price"]]
    unreadable = [d for d, p in zip(dates, prices) if not np.isfinite(p) or p <= 0]
    if unreadable:
        return {"status": "pending", "reason": "official_price is empty or unreadable for: " + ", ".join(unreadable)}
    A = bundle.antam
    rows = []
    for d, official in zip(dates, prices):
        pf, pl = float(A.loc[pd.Timestamp(d), "p_first"]), float(A.loc[pd.Timestamp(d), "p_last"])
        diff = min(abs(pf - official), abs(pl - official)) / official
        rows.append({"date": d, "official": float(official), "dataset_first": pf, "dataset_last": pl, "relative_difference": diff})
    t = pd.DataFrame(rows)
    ok = bool((t["relative_difference"] <= C.ANTAM_SPOT_CHECK_TOL).all())
    return {"status": "passed" if ok else "failed", "table": t.to_dict("records"),
            "max_relative_difference": float(t["relative_difference"].max()), "tolerance": C.ANTAM_SPOT_CHECK_TOL}


# ---------------------------------------------------------------------------------------------
# Pilot 0 clock checks (train + validation rows only)
# ---------------------------------------------------------------------------------------------
def pilot_cutoff_date(bundle) -> pd.Timestamp:
    """Last Antam origin day of the validation part (h=1 main split); later rows are never used in Pilot 0."""
    n = len(bundle.antam)
    sp = splits.main_split(n, 1, 31)
    return bundle.antam.index[sp.val[-1]]


def stamp_outliers(bundle, upto: pd.Timestamp | None = None) -> pd.DataFrame:
    """Days whose first-update stamp lies outside the accepted range (06:30-16:00); with `upto`, only days up to then."""
    A = bundle.antam
    if upto is not None:
        A = A[A.index <= pd.Timestamp(upto)]
    out = A[A["out_of_range"]][["t_first", "p_first", "n_updates"]].copy()
    out.insert(0, "date", out.index)
    return out.reset_index(drop=True)


def lead_lag_antam(bundle, upto: pd.Timestamp) -> dict:
    """Correlation of the daily Antam return with the gold (GC, cleaned) return of three US sessions around the
    first update: the session before the last born one, the last session born before the first update, and
    the session that is born after it."""
    A = bundle.antam
    gcc = bundle.gc_clean
    births = gcc["birth"].to_numpy()
    vals = gcc["value"].to_numpy(dtype=float)
    r_gc = np.r_[np.nan, np.diff(np.log(vals))]
    r_a = np.log(A["p_first"]).diff().to_numpy()
    pos0 = clock.asof_positions(births, A["t_first_eff"].to_numpy())
    keep = (A.index <= upto) & np.isfinite(r_a)
    out = {}
    for name, off in (("session_before_last_born", -1), ("last_born_session", 0), ("session_after_update", 1)):
        k = pos0 + off
        ok = keep & (k >= 1) & (k < len(vals))
        x, y = r_gc[k[ok]], r_a[ok]
        good = np.isfinite(x) & np.isfinite(y)
        out[name] = float(np.corrcoef(x[good], y[good])[0, 1]) if good.sum() > 50 else float("nan")
    best = max(out, key=lambda n_: out[n_] if np.isfinite(out[n_]) else -9)
    shift = {"session_before_last_born": -1, "last_born_session": 0, "session_after_update": 1}[best]
    return {"correlations": out, "best": best, "passes": best == "last_born_session", "suggested_shift_workdays": shift,
            "n_days": int(keep.sum()), "upto": str(pd.Timestamp(upto).date())}


def jisdor_lag_check(bundle, upto: pd.Timestamp) -> dict:
    J = bundle.raw_levels["jisdor"].rename(columns={"value": "jis"})
    Y = bundle.raw_levels["usdidr"].rename(columns={"value": "yahoo"})
    m = J.merge(Y, on="obs_date").sort_values("obs_date")
    m = m[m["obs_date"] <= upto]
    rj, ry = np.log(m["jis"]).diff(), np.log(m["yahoo"]).diff()
    out = {}
    for lag in C.LEADLAG_SESSIONS:
        out[int(lag)] = float(rj.corr(ry.shift(-lag)))
    best = max(out, key=lambda k: out[k] if np.isfinite(out[k]) else -9)
    return {"correlations": out, "best_lag": int(best), "passes": best == 0, "suggested_shift_workdays": int(best),
            "n_days": int(len(m)), "upto": str(pd.Timestamp(upto).date())}


# ---------------------------------------------------------------------------------------------
# Birth audit
# ---------------------------------------------------------------------------------------------
def birth_audit(bundle, design) -> dict:
    """For every origin day and every external series used by the design: the value used was born at least
    MARGIN_MIN before the stop, and the next observation of that series was NOT (so the rule neither leaks nor wastes)."""
    margin = pd.Timedelta(minutes=C.MARGIN_MIN)
    cut = (design.stops - margin).to_numpy()
    series = {k: bundle.ext[k] for k in design.obs_used.columns if k in bundle.ext}
    if "gc_clean" in design.obs_used.columns:
        series["gc_clean"] = bundle.gc_clean
    if "gc_raw" in design.obs_used.columns:
        series["gc_raw"] = bundle.ext["gc"]
    res = {"design": design.design_id, "checked": 0, "too_late": 0, "wasted": 0, "per_series": {}}
    for col in design.obs_used.columns:
        df = series.get(col) if col in series else None
        if df is None and col == "gld":
            df = bundle.ext["gld"]
        if df is None:
            continue
        used = design.obs_used[col].to_numpy(dtype="datetime64[ns]")
        ok = ~np.isnat(used) & ~np.isnat(cut)
        obs_dates = df["obs_date"].to_numpy(dtype="datetime64[ns]")
        births = df["birth"].to_numpy(dtype="datetime64[ns]")
        pos = np.searchsorted(obs_dates, used, side="left")
        pos = np.clip(pos, 0, len(obs_dates) - 1)
        hit = ok & (obs_dates[pos] == used)
        late = hit & (births[pos] > cut)
        nxt = np.clip(pos + 1, 0, len(obs_dates) - 1)
        has_next = hit & (pos + 1 < len(obs_dates))
        wasted = has_next & (births[nxt] <= cut)
        res["per_series"][col] = {"checked": int(hit.sum()), "too_late": int(late.sum()), "wasted": int(wasted.sum()),
                                  "not_found": int((ok & ~hit).sum())}
        res["checked"] += int(hit.sum())
        res["too_late"] += int(late.sum())
        res["wasted"] += int(wasted.sum())
    res["passed"] = res["too_late"] == 0 and res["wasted"] == 0 and all(v["not_found"] == 0 for v in res["per_series"].values())
    return res


# ---------------------------------------------------------------------------------------------
# Mutation test
# ---------------------------------------------------------------------------------------------
def _frames_equal(a: pd.DataFrame, b: pd.DataFrame, rows: slice) -> bool:
    return bool(np.array_equal(a.iloc[rows].to_numpy(dtype=float), b.iloc[rows].to_numpy(dtype=float), equal_nan=True))


def mutation_test(bundle, design_id: int, positions: list, seed: int = 11, antam_mode: str = "first") -> dict:
    """Corrupt (x1.3-1.8) every external observation born after the cut-off of origin `pos` and every Antam price after
    `pos`; the features of all origins up to `pos` must be bit-identical. Control: corrupting recent values that
    ARE allowed must change the features at `pos` (otherwise the test could not detect a leak)."""
    base = D.build_design(bundle, design_id, antam_mode)
    margin = pd.Timedelta(minutes=C.MARGIN_MIN)
    results = []
    for pos in positions:
        cut = base.stops.iloc[pos] - margin
        rng = np.random.default_rng(seed + int(pos))
        b2 = copy.deepcopy(bundle)
        n_corrupt = 0
        for name, df in list(b2.ext.items()) + [("gc_clean", b2.gc_clean)]:
            late = (df["birth"] > cut).to_numpy()
            df.loc[late, "value"] = df.loc[late, "value"].to_numpy() * rng.uniform(1.3, 1.8, size=int(late.sum()))
            n_corrupt += int(late.sum())
        A = b2.antam
        later = A.index > A.index[pos]
        for col in ("p_first", "p_last"):
            A.loc[later, col] = A.loc[later, col].to_numpy() * rng.uniform(1.3, 1.8, size=int(later.sum()))
        d2 = D.build_design(b2, design_id, antam_mode)
        upto = slice(0, pos + 1)
        same_ml, same_dl = _frames_equal(base.ml, d2.ml, upto), _frames_equal(base.dl, d2.dl, upto)
        same_struct = True if base.struct is None else _frames_equal(base.struct, d2.struct, upto)
        changed_later = not _frames_equal(base.ml, d2.ml, slice(pos + 1, None))
        # control: corrupt recent allowed values
        b3 = copy.deepcopy(bundle)
        for name, df in list(b3.ext.items()) + [("gc_clean", b3.gc_clean)]:
            recent = ((df["birth"] <= cut) & (df["birth"] > cut - pd.Timedelta(days=4))).to_numpy()
            df.loc[recent, "value"] = df.loc[recent, "value"].to_numpy() * rng.uniform(1.3, 1.8, size=int(recent.sum()))
        A3 = b3.antam
        recent_rows = (A3.index <= A3.index[pos]) & (A3.index > A3.index[max(0, pos - 5)])
        for col in ("p_first", "p_last"):
            A3.loc[recent_rows, col] = A3.loc[recent_rows, col].to_numpy() * rng.uniform(1.3, 1.8, size=int(recent_rows.sum()))
        d3 = D.build_design(b3, design_id, antam_mode)
        control_detects = not _frames_equal(base.ml, d3.ml, slice(pos, pos + 1))
        results.append({"design": design_id, "origin_position": int(pos), "origin_date": str(base.index[pos].date()),
                        "observations_corrupted": n_corrupt, "features_unchanged_up_to_origin": bool(same_ml and same_dl and same_struct),
                        "later_features_changed": bool(changed_later), "control_detects_change": bool(control_detects)})
    ok = all(r["features_unchanged_up_to_origin"] and r["later_features_changed"] and r["control_detects_change"] for r in results)
    return {"design": design_id, "passed": ok, "trials": results}


# ---------------------------------------------------------------------------------------------
# Placebo alignment
# ---------------------------------------------------------------------------------------------
def placebo_alignment(bundle, d5: D.Design, d6: D.Design) -> dict:
    lag = C.PLACEBO_LAG
    out = {}
    for col in ("gc_ret", "gld_ret"):
        exp = d5.ml[col].shift(lag).to_numpy()
        got = d6.ml[col].to_numpy()
        ok = np.isfinite(exp) & np.isfinite(got)
        out[col] = bool(np.allclose(exp[ok], got[ok], rtol=0, atol=1e-12)) and int(ok.sum()) > 0.9 * len(ok) - lag
    cut = pd.DatetimeIndex(d5.stops - pd.Timedelta(minutes=C.MARGIN_MIN))
    gc_raw, _ = clock.asof_values(bundle.ext["gc"], cut)
    jis, _ = clock.asof_values(bundle.ext["jisdor"], cut)
    exp_prem = np.log(d5.p.to_numpy()) - np.log(pd.Series(gc_raw).shift(lag).to_numpy() * jis / C.TROY_OUNCE_G)
    got_prem = d6.ml["premium"].to_numpy()
    ok = np.isfinite(exp_prem) & np.isfinite(got_prem)
    out["premium"] = bool(np.allclose(exp_prem[ok], got_prem[ok], rtol=0, atol=1e-10))
    same_non_gold = all(np.array_equal(d5.ml[c].to_numpy(), d6.ml[c].to_numpy(), equal_nan=True)
                        for c in d5.ml.columns if c not in ("gc_ret", "gld_ret", "premium"))
    out["other_features_identical_to_design5"] = bool(same_non_gold)
    out["passed"] = all(out.values())
    return out


# ---------------------------------------------------------------------------------------------
# Split table
# ---------------------------------------------------------------------------------------------
def split_table(design: D.Design, horizons=None) -> pd.DataFrame:
    rows = []
    for h in (horizons or C.HORIZONS):
        sp = splits.main_split(design.n, h, design.first_valid)
        rows.append(splits.check_split(sp, design.index))
    return pd.DataFrame(rows)


def flat_price_shares(bundle, design: D.Design) -> pd.DataFrame:
    """Share of origin days with an unchanged announced price (1 day), in the training, validation and test parts."""
    sp = splits.main_split(design.n, 1, design.first_valid)
    r = design.p.pct_change().to_numpy()
    rows = []
    for name, rows_ in (("train", sp.train), ("validation", sp.val), ("test", sp.test)):
        rows.append({"part": name, "n_days": int(len(rows_)), "share_unchanged_price": float((r[rows_] == 0).mean())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Stored-record bookkeeping
# ---------------------------------------------------------------------------------------------
def write_check_record(name: str, payload: dict) -> str:
    path = os.path.join(C.OUT_DIR, "checks", f"{name}.json")
    write_json(path, {"time": now_iso(), "protocol": C.PROTOCOL, "config_hash": C.CONFIG_HASH, **payload})
    return path


def read_check_record(name: str) -> dict | None:
    return read_json(os.path.join(C.OUT_DIR, "checks", f"{name}.json"), None)


def require_checks(ctx) -> None:
    """Called before any model is trained: Pilot 0 done with the current clock, data gates passed, design checks
    passed for the current designs, Antam spot check passed."""
    rec = read_check_record("pilot0_gates")
    if not rec or not rec.get("passed"):
        raise RuntimeError("Pilot 0 gates have not passed (notebook 01). Nothing is trained before they pass.")
    dc = read_check_record("design_checks")
    if not dc or not dc.get("passed"):
        raise RuntimeError("The design integrity checks (notebook 02) have not passed.")
    if dc.get("data_hash") != ctx.data_hash or dc.get("config_hash") != C.CONFIG_HASH:
        raise RuntimeError("The design checks were made on other data or another configuration; run notebook 02 again.")
    sc = read_check_record("antam_spot_check")
    if not sc or sc.get("status") != "passed":
        raise RuntimeError("The Antam spot check against the official chart has not passed (notebook 02).")
