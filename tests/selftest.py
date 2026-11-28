"""Self-test of the code (about one to three minutes). Run:   python tests/selftest.py

Uses the synthetic world in its own folders (data_synthetic_selftest, outputs_synthetic_quick_selftest); it never
touches data/ or outputs/. A synthetic world is a code test only, never a result.
Exit code 0 = every check passed.
"""
from __future__ import annotations

import copy
import os
import shutil
import sys
import time

os.environ["TA_SYNTHETIC"] = "1"
os.environ["TA_QUICK"] = "1"
os.environ["TA_TAG"] = "selftest"
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import numpy as np                                   # noqa: E402
import pandas as pd                                  # noqa: E402

from src import clock, config as C, explain, jisdor, prep, recompute, runner, sources, stats as S, checks   # noqa: E402

RESULTS: list = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def section(title: str) -> None:
    print(f"\n--- {title}", flush=True)


# ---------------------------------------------------------------------------------------------
def test_statistics() -> None:
    section("statistics")
    rng = np.random.default_rng(1)
    W = S.block_weights(300, 5, B=400)
    check("block-bootstrap weights: every row sums to 1", np.allclose(W.sum(axis=1), 1.0), f"shape {W.shape}")
    check("block-bootstrap weights: same call gives the same resamples", np.array_equal(W, S.block_weights(300, 5, B=400)))
    # Benjamini-Hochberg: the 15 p-values of the original 1995 paper, q = 0.05 -> 4 rejections
    p = [0.0001, 0.0004, 0.0019, 0.0095, 0.0201, 0.0278, 0.0298, 0.0344, 0.0459, 0.3240, 0.4262, 0.5719, 0.6528, 0.7590, 1.0]
    rej, _ = S.bh(p, 0.05)
    check("Benjamini-Hochberg reproduces the textbook example (4 rejections)", int(rej.sum()) == 4, f"{int(rej.sum())} rejected")
    # Diebold-Mariano-HLN: sign convention and agreement with a direct computation (h = 1)
    lb = rng.chisquare(1, 400) * 1e-4 + 1e-4
    la = 0.6 * lb
    r = S.dm_hln(la, lb, 1)
    check("DM-HLN: the clearly better model A gets a tiny one-sided p-value", r["p"] < 1e-6, f"p = {r['p']:.2e}")
    check("DM-HLN: the clearly worse model A gets p near 1", S.dm_hln(lb, la, 1)["p"] > 0.999)
    d = la - lb
    T = len(d)
    direct = (d.mean() / np.sqrt(np.var(d) / T)) * np.sqrt((T - 1) / T)
    check("DM-HLN statistic equals the direct formula at h = 1", abs(r["stat"] - direct) < 1e-9, f"{r['stat']:.6f} vs {direct:.6f}")
    # independent re-implementations agree with the library
    ok = True
    for h in (1, 5, 20):
        x, y = rng.chisquare(1, 500), rng.chisquare(1, 500) * 1.05
        a = S.dm_hln(x, y, h)
        s2, p2 = recompute.dm_hln_again(x, y, h)
        ok &= abs(a["stat"] - s2) < 1e-9 and abs(a["p"] - p2) < 1e-9
    check("independent DM-HLN re-implementation agrees (h = 1, 5, 20)", ok)
    pv = rng.uniform(size=40) ** 2
    r1, q1 = S.bh(pv, 0.05)
    r2, q2 = recompute.bh_again(pv, 0.05)
    check("independent BH re-implementation agrees", bool(np.array_equal(r1, r2) and np.allclose(q1, q2)))
    # the data fingerprint must not depend on the datetime resolution or on last-bit parser differences of a pandas version
    from src.common import hash_frame
    idx = pd.date_range("2020-01-01", periods=30, freq="B")
    fr = pd.DataFrame({"a": np.linspace(1.0, 2.0, 30)}, index=idx)
    same = hash_frame(fr) == hash_frame(fr.set_axis(idx.as_unit("us"))) == hash_frame(fr.set_axis(idx.as_unit("s")))
    check("data fingerprint is the same for nanosecond, microsecond and second date indexes", bool(same))
    from src.common import versions
    v = versions()
    missing = [k for k in ("scipy", "sklearn", "statsmodels", "lightgbm", "xgboost", "catboost", "tensorflow", "keras",
                           "matplotlib") if not v.get(k)]
    check("every required library is installed and its version can be read", not missing,
          "missing: " + ", ".join(missing) if missing else f"python {v['python']}, pandas {v['pandas']}, tensorflow {v['tensorflow']}")
    r2 = np.random.default_rng(7)                     # separate generator: the checks below keep their own random numbers
    px = pd.DataFrame({"v": 2000 + 40 * r2.standard_normal(3000)}, index=pd.date_range("2010-01-01", periods=3000, freq="B"))
    jit = px * (1 + 1e-15 * r2.standard_normal((3000, 1)))          # what two float parsers may do to the last bit
    check("data fingerprint ignores last-bit differences of the number parser", hash_frame(px) == hash_frame(jit))
    moved = px.copy()
    moved.iloc[1500, 0] += 0.01
    check("data fingerprint notices a change of 0.01 in one value", hash_frame(px) != hash_frame(moved))
    # model confidence set: one planted best model among five
    n, m = 400, 5
    Wm = S.block_weights(n, 5, B=400)
    L = rng.chisquare(1, size=(n, m)) * 1e-4 + 1e-4
    L[:, 0] *= 0.4
    res = S.mcs_tmax(L, list("abcde"), Wm, 0.10)
    check("MCS keeps only the planted best model", res["members"] == ["a"], str(res["members"]))
    m2, p2 = recompute.mcs_again(L, list("abcde"), Wm, 0.10)
    check("independent MCS re-implementation agrees", m2 == res["members"] and all(abs(p2[k] - res["pvalues"][k]) < 1e-12 for k in p2))
    Leq = rng.chisquare(1, size=(n, m)) * 1e-4 + 1e-4
    check("MCS keeps (almost) everyone when all models are equal", S.mcs_tmax(Leq, list("abcde"), Wm, 0.10)["size"] >= 4)
    # two-way ANOVA without interaction
    a = np.arange(5.0)[:, None] * 0.3
    b = np.arange(7.0)[None, :] * 0.1
    sh = S.anova_shares(a + b)
    check("ANOVA: an additive table has zero remainder", abs(sh["residual"]) < 1e-12 and abs(sh["design"] + sh["model"] - 1) < 1e-12)


def test_clock() -> None:
    section("information clock")
    ts = clock.birth_times("ihsg", ["2025-03-03"])[0]
    check("IHSG is born at 16:00 on its date", ts == pd.Timestamp("2025-03-03 16:00"), str(ts))
    ts = clock.birth_times("sp500", ["2025-03-03"])[0]
    check("US close in winter time is born at 05:00 WIB the next day", ts == pd.Timestamp("2025-03-04 05:00"), str(ts))
    ts = clock.birth_times("sp500", ["2025-07-01"])[0]
    check("US close in summer time is born at 04:00 WIB the next day", ts == pd.Timestamp("2025-07-02 04:00"), str(ts))
    ts = clock.birth_times("fedfunds", ["2025-03-01"])[0]
    check("monthly Fed funds is born on the 5th of the next month at 17:00", ts == pd.Timestamp("2025-04-05 17:00"), str(ts))
    births = np.array(["2025-03-03T10:00", "2025-03-03T16:00", "2025-03-03T20:00"], dtype="datetime64[ns]")
    pos = clock.asof_positions(births, np.array(["2025-03-03T16:00", "2025-03-03T15:59", "2025-03-03T09:00"], dtype="datetime64[ns]"))
    check("as-of rule: a value born exactly at the cut-off is usable, one minute earlier is not", list(pos) == [1, 0, -1], str(list(pos)))


def test_shapley() -> None:
    section("Shapley estimator")
    rng = np.random.default_rng(0)
    X, B = rng.normal(size=(7, 6)), rng.normal(size=(30, 6))
    groups = [[0, 1], [2], [3, 4], [5]]
    w = np.array([1.0, -2.0, 0.5, 3.0, 1.5, -1.0])
    r1 = explain.shapley_grouped(lambda A: A @ w, X, B, groups, n_perm=3, seed=1)
    check("Shapley credits add up exactly (additive model)", r1["efficiency_error"] < 1e-10, f"{r1['efficiency_error']:.1e}")
    r2 = explain.shapley_grouped(lambda A: A[:, 0] * A[:, 2] + np.sin(A[:, 3]) + A[:, 5] ** 2, X, B, groups, 3, 1)
    check("Shapley credits add up exactly (model with interactions)", r2["efficiency_error"] < 1e-10, f"{r2['efficiency_error']:.1e}")
    # an additive model: each group's credit is its own linear term, whatever the order
    phi = r1["phi"]
    base = r1["base"]
    check("Shapley: credits sum to f(x) - f(reference) for every row", np.allclose(phi.sum(axis=1), r1["fx"] - base, atol=1e-10))


# ---------------------------------------------------------------------------------------------
def test_fred_files() -> None:
    """The FRED answer reader and the folder for files saved by hand (data/raw/fred). No network is used."""
    import tempfile
    section("FRED reader and hand-saved files")
    days = pd.bdate_range("2009-09-01", "2026-09-30")
    vals = np.round(3 + np.cumsum(np.random.default_rng(5).normal(0, 0.03, len(days))), 2)
    gap = [i % 29 == 0 for i in range(len(days))]
    new = "observation_date,DGS10\r\n" + "".join(f"{d:%Y-%m-%d},{'' if g else v}\r\n" for d, v, g in zip(days, vals, gap))
    old = "DATE,DGS10\n" + "".join(f"{d:%Y-%m-%d},{'.' if g else v}\n" for d, v, g in zip(days, vals, gap))
    txt = ("Title:               Ten-year yield, test\nSeries ID:           DGS10\nFrequency:           Daily\n\n"
           "DATE       VALUE\n" + "".join(f"{d:%Y-%m-%d} {'.' if g else v}\n" for d, v, g in zip(days, vals, gap)))
    keep = ~np.array(gap)
    lo, hi = pd.Timestamp(sources.DOWNLOAD_START), pd.Timestamp(sources.DOWNLOAD_END)
    sel = keep & (days >= lo) & (days <= hi)
    want_dates, want_vals = [f"{d:%Y-%m-%d}" for d in days[sel]], vals[sel]

    def same(df) -> bool:
        return list(df["obs_date"].dt.strftime("%Y-%m-%d")) == want_dates and bool(np.allclose(df["value"], want_vals))

    full = [sources.parse_fred_text(t, "DGS10", strict=True) for t in (new, old, txt)]
    check("FRED reader: site CSV (new and old header; '.' or empty for missing) and text list are all read",
          all(len(f) == int(keep.sum()) and bool(np.allclose(f["value"], vals[keep])) for f in full))
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as d2:
        def put(name: str, text: str) -> None:
            with open(os.path.join(d, name), "w", newline="", encoding="utf-8") as fh:
                fh.write(text)
        put("fredgraph.csv", new)
        put("fredgraph (1).csv", old.replace("DGS10", "DFII10"))
        put("README.txt", "note")
        log: list = []
        res = sources.scan_manual_fred(d, ["DGS10", "DFII10", "FEDFUNDS"], log=log.append)
        check("files saved by hand are recognised by their content, cut to the sample window, whatever the file name",
              sorted(res) == ["DFII10", "DGS10"] and same(res["DGS10"][1]) and same(res["DFII10"][1]) and not log, str(log))
        stored = []
        for k, text in enumerate((new, old, txt)):
            df = sources._fred_window(sources.parse_fred_text(text, "DGS10", strict=True), sources.DOWNLOAD_START,
                                      sources.DOWNLOAD_END)
            p = os.path.join(d2, f"stored_{k}.csv")
            sources._write_fred_csv(df, "DGS10", p)
            with open(p, "rb") as fh:
                stored.append(fh.read())
        check("the stored file is the same whichever way the data were obtained", stored[0] == stored[1] == stored[2])
        put("saved_in_excel.csv", new.replace(",", ";").replace("-", "/"))
        log = []
        res = sources.scan_manual_fred(d, ["DGS10", "DFII10", "FEDFUNDS"], log=log.append)
        check("a file saved again in Excel is skipped with the reason, nothing else is disturbed",
              sorted(res) == ["DFII10", "DGS10"] and any("saved_in_excel.csv" in x and "YYYY-MM-DD" in x for x in log), str(log))
        os.remove(os.path.join(d, "saved_in_excel.csv"))
        os.remove(os.path.join(d, "fredgraph.csv"))
        put("short.csv", "observation_date,DGS10\n" + "".join(f"{x:%Y-%m-%d},{v}\n" for x, v in zip(days[days >= "2013-01-01"], vals[days >= "2013-01-01"])))
        try:
            sources.scan_manual_fred(d, ["DGS10"], log=lambda *a: None)
            msg = ""
        except ValueError as e:
            msg = str(e)
        check("a file that does not cover the sample window is refused and named", "short.csv" in msg and "too late" in msg, msg)


def test_jisdor_dates() -> None:
    """The Excel file of the Bank Indonesia page writes dates as TEXT in month/day/year form ('5/20/2013 12:00:00 AM') and
    rates as text in the Indonesian number format ('9.760,00'). Read day-first, 1 July 2013 became 7 January 2013."""
    import tempfile
    import openpyxl
    section("JISDOR file reader: day/month order")
    check("order from the file: a first number above 12 means day-first", jisdor.infer_order([(20, 5, 2013), (1, 7, 2013)]) == "dmy")
    check("order from the file: a second number above 12 means month-first", jisdor.infer_order([(5, 20, 2013), (7, 1, 2013)]) == "mdy")
    check("order from the file: only ambiguous numbers -> the order that keeps the rows chronological",
          jisdor.infer_order([(5, 10, 2013), (5, 11, 2013), (5, 12, 2013), (6, 1, 2013), (6, 2, 2013), (6, 3, 2013)]) == "mdy")
    try:
        jisdor.infer_order([(25, 3, 2020), (3, 25, 2020)])
        refused = False
    except ValueError:
        refused = True
    check("a file that shows both orders is refused", refused)
    check("month names are read in Indonesian and English", jisdor.parse_date("3 Juli 2013") == pd.Timestamp("2013-07-03")
          and jisdor.parse_date("Jul 3, 2013") == pd.Timestamp("2013-07-03"))
    days = pd.bdate_range("2013-05-20", "2013-09-30")                         # contains 1-12 July and 1-12 August: ambiguous dates
    rates = 9700 + np.arange(len(days)) * 7.5

    def indonesian(v: float) -> str:
        return f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")
    with tempfile.TemporaryDirectory() as d:
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Informasi Kurs Jisdor"
        for line in (["Informasi Kurs Jisdor"], [None], ["Periode: 20/05/2013 - 30/09/2013"], [None], ["NO", "Tanggal", "Kurs"]):
            ws.append(line)
        for i, (t, v) in enumerate(zip(days, rates), 1):
            ws.append([i, f"{t.month}/{t.day}/{t.year} 12:00:00 AM", indonesian(v)])
        xlsx = os.path.join(d, "Informasi Kurs Jisdor.xlsx")
        wb.save(xlsx)
        got = jisdor.parse_file(xlsx)
        csv = os.path.join(d, "jisdor_dmy.csv")
        with open(csv, "w", encoding="utf-8") as fh:
            fh.write("Tanggal;Kurs\n" + "".join(f"{t.day:02d}/{t.month:02d}/{t.year};{indonesian(v)}\n" for t, v in zip(days, rates)))
        got_csv = jisdor.parse_file(csv)
        mixed = os.path.join(d, "mixed.csv")
        with open(mixed, "w", encoding="utf-8") as fh:
            fh.write("Tanggal;Kurs\n25/03/2020;16.300,00\n03/25/2020;16.310,00\n")
        try:
            jisdor.parse_file(mixed)
            mixed_refused = False
        except ValueError:
            mixed_refused = True
        folder = os.path.join(d, "folder")
        os.makedirs(folder)
        shutil.copy(mixed, os.path.join(folder, "mixed.csv"))
        try:
            jisdor.load_manual(folder)
            names_file = False
        except ValueError as e:
            names_file = "mixed.csv" in str(e) and "both orders" in str(e)
    same = lambda g: len(g) == len(days) and bool((g["obs_date"].to_numpy() == days.to_numpy()).all()) and np.allclose(g["value"], rates)
    check("Excel file as served by Bank Indonesia (text dates month-first, Indonesian numbers): every row on its true date", same(got),
          f"{got['obs_date'].min().date()} .. {got['obs_date'].max().date()}, {len(got)} rows")
    check("1 July 2013 stays 1 July 2013 (it was read as 7 January)", pd.Timestamp("2013-07-01") in set(got["obs_date"]))
    check("the same data written day-first (CSV, 01/07/2013) is read correctly too", same(got_csv))
    check("a file with dates in both orders is refused as a whole", mixed_refused)
    check("the refusal names the file and the fix", names_file)


def test_late_series(ctx) -> None:
    """A series that starts late (JISDOR: 20 May 2013) delays the first usable origin of every design; the first DL
    windows must hold only days on which that series exists (before this was handled, the DL cells crashed)."""
    from src import designs as D, models_dl, splits
    section("a series that starts late")
    base = ctx.designs("first")
    cut = base[2].index[400]
    late = copy.deepcopy(ctx.bundle)
    j = late.ext["jisdor"]
    late.ext["jisdor"] = j[j["obs_date"] >= cut].reset_index(drop=True)
    ds = D.build_designs(late, [1, 2, 5])
    fv = ds[2].first_valid
    check("a late-starting series moves the first usable origin of every design (shared warm-up)",
          fv > base[2].first_valid + 300 and ds[1].first_valid == fv == ds[5].first_valid, f"{base[2].first_valid} -> {fv}")
    window = ds[5].dl.iloc[fv - C.SEQ_LEN + 1: fv + 1].to_numpy(dtype=float)
    check("the first DL window holds only finite values", bool(np.isfinite(window).all()), f"window of {C.SEQ_LEN} days ends at row {fv}")
    try:
        out = models_dl.prepare_dl(ds[5], splits.main_split(ds[5].n, 5, fv), 5)
        ok = bool(np.isfinite(out["Xtr"]).all() and out["Xtr"].shape[0] > 100)
    except ValueError as e:
        ok = False
        print("   ", e)
    check("DL windows can be built for the late-starting series", ok)


def test_data_gates(bundle) -> None:
    """The gates that were adjusted after the first run on the real files: Idul Fitri closures, JISDOR start, date order."""
    section("data gates: Idul Fitri gap, JISDOR start, wrong date order")

    def row(g, text):
        r = g[g["check"].str.startswith(text)]
        return (r["status"].iloc[0], r["detail"].iloc[0]) if len(r) else ("missing", "")
    base = checks.data_gates(bundle)
    A = bundle.antam
    t0 = A.index[len(A) // 2]
    for days, expect in ((11, "PASS"), (20, "FAIL")):           # the next working day after 11 days is at most 13 days away
        cut = copy.deepcopy(bundle)
        cut.antam = A[(A.index <= t0) | (A.index >= t0 + pd.Timedelta(days=days))]
        st, detail = row(checks.data_gates(cut), "Antam: no gap longer")
        check(f"Antam: a closure of about {days} days (Idul Fitri reaches 13) gives {expect}", st == expect, detail)
    check("Antam: gaps above 7 days are listed for the reader", row(base, "Antam: gaps longer than 7")[0] == "INFO")
    # JISDOR exists from 20 May 2013: starting on that day passes, starting a year later does not
    for first, expect in (("2013-05-20", "PASS"), ("2014-06-02", "FAIL")):
        b = copy.deepcopy(bundle)
        b.raw_levels = dict(b.raw_levels)
        r = b.raw_levels["jisdor"].copy()
        r["obs_date"] = pd.bdate_range(first, periods=len(r))
        b.raw_levels["jisdor"] = r
        check(f"JISDOR starting {first}: the coverage gate gives {expect}", row(checks.data_gates(b), "jisdor: covers the sample")[0] == expect)
    # a wrong day/month order must trip the level agreement with USDIDR=X (own data: a volatile path, as the rupiah is)
    rng = np.random.default_rng(5)
    dd = pd.bdate_range("2013-05-20", "2026-08-03")
    level = 9700 * np.exp(np.cumsum(rng.normal(0.00005, 0.006, len(dd))))
    good = pd.DataFrame({"obs_date": dd, "value": level * np.exp(rng.normal(0, 0.002, len(dd)))})
    fx = pd.DataFrame({"obs_date": dd, "value": level * np.exp(rng.normal(0, 0.004, len(dd)))})
    swapped = good.copy()
    swap = swapped["obs_date"].dt.day <= 12
    swapped.loc[swap, "obs_date"] = [pd.Timestamp(year=t.year, month=t.day, day=t.month) for t in good.loc[swap, "obs_date"]]
    swapped = swapped.drop_duplicates("obs_date", keep="last").sort_values("obs_date").reset_index(drop=True)
    res = {}
    for name, frame in (("right order", good), ("day and month swapped", swapped)):
        b = copy.deepcopy(bundle)
        b.raw_levels = dict(b.raw_levels)
        b.raw_levels["jisdor"], b.raw_levels["usdidr"] = frame, fx
        res[name] = row(checks.data_gates(b), "JISDOR agrees with USDIDR=X")
    check("JISDOR in the right order agrees with USDIDR=X in level", res["right order"][0] == "PASS", res["right order"][1])
    check("JISDOR with day and month swapped is caught by the level agreement with USDIDR=X", res["day and month swapped"][0] == "FAIL",
          res["day and month swapped"][1])


def _start_clean() -> None:
    """Every self-test run starts from nothing, so cells stored by an earlier run cannot make a check pass or fail.
    Only folders whose name ends in _selftest are touched; data/ and outputs/ are never reachable from here."""
    for d in (C.DATA_DIR, C.OUT_DIR):
        if os.path.basename(d).endswith("_selftest") and os.path.isdir(d):
            shutil.rmtree(d)


def test_pipeline() -> None:
    section("synthetic data -> freeze -> designs -> integrity checks")
    t0 = time.time()
    _start_clean()
    sources.acquire_all(log=lambda *a: None)
    bundle = sources.build_bundle(frozen=False)
    gates = checks.data_gates(bundle)
    check("data gates pass on the synthetic world", not (gates["status"] == "FAIL").any(), f"{len(gates)} gates")
    sources.freeze(log=lambda *a: None)
    ctx = runner.Ctx()
    check("six designs are built", sorted(ctx.designs("first").keys()) == [1, 2, 3, 4, 5, 6], f"{time.time() - t0:.0f} s")
    prep.prepare_spot_check(ctx.bundle, log=lambda *a: None)
    sc = prep.run_spot_check(ctx, log=lambda *a: None)
    check("spot check (auto-filled in synthetic mode)", sc["status"] == "passed")
    # the hand-filled file: every common number format, a CSV that Excel re-saved, a wrong price, a missing price
    sc_path = checks.spot_check_path()
    with open(sc_path, encoding="utf-8") as fh:
        sc_original = fh.read()
    try:
        formats = [("2450000", 2450000.0), ("2.450.000", 2450000.0), ("Rp 2.450.000", 2450000.0), ("2,450,000", 2450000.0),
                   ("2.450.000,00", 2450000.0), ("2,450,000.00", 2450000.0), ("2450000.00", 2450000.0), ("2450000,0", 2450000.0)]
        ok = all(np.isclose(checks.parse_price(s), v) for s, v in formats)
        check("typed prices are read in every common format", bool(ok and np.isnan(checks.parse_price("")) and np.isnan(checks.parse_price("abc"))))
        t = pd.read_csv(sc_path)
        first = t["dataset_first_price"].astype(float).round(0)
        excel = pd.DataFrame({"date": pd.to_datetime(t["date"]).dt.strftime("%d/%m/%Y"), "dataset_first_price": t["dataset_first_price"],
                              "dataset_last_price": t["dataset_last_price"],
                              "official_price": ["Rp " + f"{v:,.0f}".replace(",", ".") for v in first]})
        with open(sc_path, "w", encoding="utf-8-sig", newline="") as fh:
            excel.to_csv(fh, sep=";", index=False)
        check("spot check passes on a file that Excel re-saved (semicolons, 04/03/2020 dates, Rp 2.450.000)",
              checks.evaluate_spot_check(ctx.bundle)["status"] == "passed")
        wrong = t.copy()
        wrong["official_price"] = first
        wrong.loc[3, "official_price"] = first[3] * 1.05
        wrong.to_csv(sc_path, index=False)
        check("spot check fails when one price is 5 % off", checks.evaluate_spot_check(ctx.bundle)["status"] == "failed")
        gap = t.copy()
        gap["official_price"] = first
        gap["official_price"] = gap["official_price"].astype(object)
        gap.loc[2, "official_price"] = ""
        gap.to_csv(sc_path, index=False)
        r_gap = checks.evaluate_spot_check(ctx.bundle)
        check("spot check stays pending when one price is missing and names that date",
              r_gap["status"] == "pending" and str(t.loc[2, "date"]) in r_gap["reason"], r_gap["reason"][:80])
    finally:
        with open(sc_path, "w", encoding="utf-8", newline="") as fh:
            fh.write(sc_original)
    out = prep.run_design_checks(ctx, log=lambda *a: None, n_positions=3)
    check("birth audit, mutation test and placebo alignment pass for all designs", out["passed"])
    test_late_series(ctx)
    test_data_gates(ctx.bundle)
    # the mutation test must be able to FAIL: feed a design whose features look at a later value
    bad = copy.deepcopy(ctx.bundle)
    d5 = ctx.design(5)
    pos = int(d5.first_valid + 50)
    bad.antam.loc[bad.antam.index > bad.antam.index[pos], "p_first"] *= 1.5
    from src import designs as D
    d_bad = D.build_design(bad, 5)
    leaked = not np.allclose(d5.ml.iloc[: pos + 1].to_numpy(dtype=float), d_bad.ml.iloc[: pos + 1].to_numpy(dtype=float),
                             equal_nan=True)
    check("changing FUTURE Antam prices leaves the features of earlier origins untouched", not leaked)
    checks_ok = runner.is_current  # noqa: F841 (documentation of the API used below)
    section("cells: train, store, resume, detect stale")
    cells = [runner.Cell("main", 5, "elasticnet", 1), runner.Cell("main", 5, C.STRUCTURAL, 1), runner.Cell("main", 5, "gru", 1)]
    r = runner.run_cells(cells, ctx, log=lambda *a: None)
    check("three cells (ML, Structural, DL) trained without failure", not r["failed"] and r["ran"] == 3, str(r["failed"]))
    r2 = runner.run_cells(cells, ctx, log=lambda *a: None)
    check("running the same cells again does nothing (resume)", r2["ran"] == 0)
    store = runner.Store(ctx)
    a = store.get(cells[0])
    ok = (np.all(np.isfinite(a["r_hat_test"])) and len(a["r_hat_test"]) == len(a["y_test"])
          and np.allclose(a["pT_test"], a["p0_test"] * (1 + a["y_test"])))
    check("stored arrays are finite and the target equals pT / p0 - 1", bool(ok))
    sp = ctx.split(cells[0])
    check("test rows come strictly after the validation rows (embargo respected)", sp.val.max() + 1 < sp.test.min())
    old = C.CONFIG_HASH
    try:
        C.CONFIG_HASH = "changed-for-the-test"
        check("a changed configuration makes stored cells stale", not runner.is_current(cells[0], ctx))
    finally:
        C.CONFIG_HASH = old
    check("restoring the configuration makes them current again", runner.is_current(cells[0], ctx))


def main() -> int:
    t0 = time.time()
    print(f"self-test, protocol {C.PROTOCOL}, configuration {C.CONFIG_HASH}")
    test_statistics()
    test_clock()
    test_shapley()
    test_fred_files()
    test_jisdor_dates()
    test_pipeline()
    bad = [n for n, ok, _ in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)} of {len(RESULTS)} checks passed in {time.time() - t0:.0f} s")
    if bad:
        print("FAILED:", *bad, sep="\n  - ")
        return 1
    print("SELF-TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
