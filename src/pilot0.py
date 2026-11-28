"""Pilot 0: lock the information clocks, then measure the size of the time-and-content effect.

Only training and validation rows are used (the test rows are never read here). Order, fixed in advance:

  1. Clock checks on the data as built:
       - Antam dates against the US gold (GC) sessions: the Antam daily return must correlate best with the
         last session born before the first update of that day;
       - JISDOR dates against Yahoo USD/IDR: best correlation at lag 0;
       - first-update stamps outside 06:30-16:00 (days up to the end of validation) are listed; their share of the
         dated days must not exceed 10 %.
  2. If a check fails and a shift of ONE working day explains it, the shift is written to clock_fix.json and the
     checks are repeated. If they still fail, the run stops (the cause is not understood; nothing is trained).
  3. Ratio of design 5 to design 2 (median over ElasticNet, LightGBM, HistGB; h = 1; validation rows; 95 %
     moving-block bootstrap interval of the median).
  4. The clocks are frozen (clock_fix.json gets locked = true). Changing them after the ratio has been seen is
     refused; to start over, delete the folder outputs/pilot0 (and write the reason in the log).
  5. The upper bound of the ratio's interval sets the target venue of the manuscript. The tier is a plan, not a
     promise.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import checks, config as C, models_ml, runner, sources, splits, stats as S
from .common import combine_hashes, ensure_dir, now_iso, read_json, write_json


def pilot_dir() -> str:
    return os.path.join(C.OUT_DIR, "pilot0")


def pilot_path() -> str:
    return os.path.join(pilot_dir(), "pilot0.json")


# ---------------------------------------------------------------------------------------------
# 1. Clock checks
# ---------------------------------------------------------------------------------------------
def clock_checks(bundle) -> dict:
    upto = checks.pilot_cutoff_date(bundle)
    ll = checks.lead_lag_antam(bundle, upto)
    jl = checks.jisdor_lag_check(bundle, upto)
    outliers = checks.stamp_outliers(bundle, upto)          # train + validation days only, like every Pilot 0 number
    A = bundle.antam
    A = A[A.index <= upto]
    n_dated = int((~A["undated"]).sum())
    share = float(len(outliers)) / max(1, n_dated)
    stamps = {"n_out_of_range": int(len(outliers)), "n_dated": n_dated, "share": share,
              "max_share": C.PILOT_STAMP_MAX_SHARE, "passes": bool(share <= C.PILOT_STAMP_MAX_SHARE)}
    return {"cutoff_date": str(upto.date()), "lead_lag": ll, "jisdor_lag": jl, "stamps": stamps,
            "all_pass": bool(ll["passes"] and jl["passes"] and stamps["passes"]), "_outliers": outliers}


def _plain(chk: dict) -> dict:
    return {k: v for k, v in chk.items() if not k.startswith("_")}


def _describe(chk: dict) -> str:
    ll, jl, st = chk["lead_lag"], chk["jisdor_lag"], chk["stamps"]
    return (f"Antam vs gold sessions: best = {ll['best']} ({'PASS' if ll['passes'] else 'FAIL'}; "
            + ", ".join(f"{k} {v:.3f}" for k, v in ll["correlations"].items()) + ")\n"
            f"JISDOR vs Yahoo USD/IDR: best lag = {jl['best_lag']:+d} ({'PASS' if jl['passes'] else 'FAIL'}; "
            + ", ".join(f"lag {int(k):+d}: {v:.3f}" for k, v in jl["correlations"].items()) + ")\n"
            f"first-update stamps outside 06:30-16:00 (days up to the end of validation): {st['n_out_of_range']} of {st['n_dated']} dated days "
            f"({100 * st['share']:.1f} %, limit {100 * st['max_share']:.0f} %) -> {'PASS' if st['passes'] else 'FAIL'}")


# ---------------------------------------------------------------------------------------------
# 2. Settle the clocks
# ---------------------------------------------------------------------------------------------
def _fix_of(rec: dict) -> dict:
    return {"antam_shift_workdays": int(rec.get("antam_shift_workdays", 0)),
            "jisdor_shift_workdays": int(rec.get("jisdor_shift_workdays", 0))}


def settle_clocks(log=print) -> tuple[dict, list]:
    """Returns (clock_fix, history). Raises if the checks cannot be passed with a one-working-day shift."""
    locked = read_json(runner.clock_fix_path(), None)
    if locked and locked.get("locked"):
        fx = _fix_of(locked)
        chk = clock_checks(sources.build_bundle(frozen=True, clock_fix=fx))
        log("clocks are LOCKED from an earlier run: " + str(fx))
        log(_describe(chk))
        if not chk["all_pass"]:
            raise RuntimeError("The locked clocks do not pass their checks any more (the data changed?). "
                               "Clocks are frozen once the ratio has been seen. To start over on purpose, delete the "
                               f"folder {pilot_dir()} and run notebook 01 again; note the reason in your log.")
        return fx, [{"attempt": 0, "clock_fix": fx, "note": "locked earlier", **_plain(chk)}]
    fx = {"antam_shift_workdays": 0, "jisdor_shift_workdays": 0}
    history = []
    for attempt in (1, 2):
        chk = clock_checks(sources.build_bundle(frozen=True, clock_fix=fx))
        history.append({"attempt": attempt, "clock_fix": dict(fx), **_plain(chk)})
        log(f"clock check, attempt {attempt}, shifts {fx}:")
        log(_describe(chk))
        if chk["all_pass"]:
            return fx, history
        if not chk["stamps"]["passes"]:
            raise RuntimeError("PILOT 0 STOPPED: too many Antam first-update stamps fall outside 06:30-16:00. A time-zone "
                               "problem in the Antam file is the likely cause; a date shift cannot explain it. Check the "
                               "file (stamps are read as WIB wall-clock) before anything else.")
        new = dict(fx)
        if not chk["lead_lag"]["passes"]:
            new["antam_shift_workdays"] += int(chk["lead_lag"]["suggested_shift_workdays"])
        if not chk["jisdor_lag"]["passes"]:
            new["jisdor_shift_workdays"] += int(chk["jisdor_lag"]["suggested_shift_workdays"])
        if attempt == 2 or new == fx or max(abs(v) for v in new.values()) > 1:
            raise RuntimeError("PILOT 0 STOPPED: the dates of the series do not line up with the sessions even after a "
                               "one-working-day shift, so the cause is not understood. Nothing was trained. "
                               f"History: {history}")
        log(f"  -> a shift of one working day is proposed: {new}")
        fx = new
    raise RuntimeError("unreachable")


# ---------------------------------------------------------------------------------------------
# 3. Ratio of design 5 to design 2 (training + validation rows only)
# ---------------------------------------------------------------------------------------------
def pilot_ratio(ctx, h: int = 1, models: list | None = None, log=print) -> dict:
    models = list(models or C.PILOT_MODELS)
    d2, d5 = ctx.design(2), ctx.design(5)
    if d2.first_valid != d5.first_valid or d2.n != d5.n:
        raise AssertionError("designs 2 and 5 must share the same rows")
    sp = splits.main_split(d2.n, h, d2.first_valid)
    splits.check_split(sp, d2.index)
    keep = int(sp.bounds["test_start"])                    # first test origin: nothing from here on is kept
    L = {}
    detail = {m: {} for m in models}
    for d in (2, 5):
        dr = ctx.design(d).restrict(keep)                  # a copy that physically contains no test row
        assert dr.n == keep and sp.val.max() + h < dr.n
        X = dr.ml.to_numpy(dtype=float)
        y = dr.targets(h)
        Xtr, ytr, Xva, yva = X[sp.train], y[sp.train], X[sp.val], y[sp.val]
        if not (np.isfinite(Xtr).all() and np.isfinite(ytr).all() and np.isfinite(Xva).all() and np.isfinite(yva).all()):
            raise ValueError(f"non-finite values in the Pilot 0 rows of design {d}")
        for m in models:
            model = models_ml.fit_ml(m, Xtr, ytr, Xva, yva, C.SEED)
            pred = np.asarray(model.predict(Xva), dtype=float).ravel()
            L[(d, m)] = (yva - pred) ** 2
            detail[m][f"mse_design{d}"] = float(L[(d, m)].mean())
        log(f"  design {d}: fitted {', '.join(models)}")
    for m in models:
        detail[m]["ratio_5_vs_2"] = detail[m]["mse_design5"] / detail[m]["mse_design2"]
    L2 = np.column_stack([L[(2, m)] for m in models])
    L5 = np.column_stack([L[(5, m)] for m in models])
    W = S.block_weights(len(sp.val), S.block_len(h))
    out = S.median_ratio_with_ci(L5, L2, W)
    idx = d2.index
    out.update({"h": h, "models": models, "per_model": detail, "n_validation": int(len(sp.val)),
                "block_length": int(S.block_len(h)), "bootstrap_B": int(W.shape[0]),
                "rows_used": {"train": f"{idx[sp.train[0]].date()}..{idx[sp.train[-1]].date()}",
                              "validation": f"{idx[sp.val[0]].date()}..{idx[sp.val[-1]].date()}",
                              "last_row_in_data_copy": str(idx[keep - 1].date()), "test_rows_in_data_copy": 0}})
    return out


def tier_of(upper: float) -> dict:
    if upper <= C.PILOT_TIERS["q2_max_upper"]:
        t = {"target": "Scopus Q2", "backup": "Scopus Q3, then SINTA 2",
             "reading": "the effect is large; a Q2 paper is a realistic aim (a plan, not a promise)"}
    elif upper <= C.PILOT_TIERS["q3_max_upper"]:
        t = {"target": "Scopus Q3", "backup": "SINTA 2",
             "reading": "the effect is moderate; aim at Q3 with SINTA 2 as the safe route"}
    else:
        t = {"target": "SINTA 2", "backup": "Scopus Q3 if the negative result is written strongly",
             "reading": "the effect is small or absent in validation; write the paper as a careful negative result"}
    t["upper_bound"] = float(upper)
    t["thresholds"] = dict(C.PILOT_TIERS)
    return t


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------
def run_pilot0(log=print, force_ratio: bool = False) -> dict:
    ensure_dir(pilot_dir())
    fx, history = settle_clocks(log)
    ctx = runner.Ctx(clock_fix=fx)
    outliers = checks.stamp_outliers(ctx.bundle)            # the whole file, for information
    outliers["in_pilot_window"] = outliers["date"] <= checks.pilot_cutoff_date(ctx.bundle)
    outliers.to_csv(os.path.join(pilot_dir(), "stamp_outliers.csv"), index=False)
    ident = {"protocol": C.PROTOCOL, "config_hash": C.CONFIG_HASH, "data_hash": ctx.data_hash, "clock_fix": fx}
    prev = read_json(pilot_path(), None)
    if prev and not force_ratio and all(prev.get(k) == v for k, v in ident.items()):
        log("Pilot 0 ratio already computed with these clocks and this data; reading it back")
        res = prev
    else:
        log("Pilot 0 ratio, design 5 vs 2 (validation rows only):")
        ratio = pilot_ratio(ctx, log=log)
        tier = tier_of(ratio["hi"])
        res = {**ident, "created": now_iso(), "history": history, "lead_lag": history[-1]["lead_lag"],
               "jisdor_lag": history[-1]["jisdor_lag"], "stamps": history[-1]["stamps"], "ratio": ratio, "tier": tier,
               "stamp_outlier_file": os.path.join("pilot0", "stamp_outliers.csv")}
        write_json(pilot_path(), res)
    log(f"median MSE ratio design 5 vs 2 = {res['ratio']['median_ratio']:.3f} "
        f"(95 % CI {res['ratio']['lo']:.3f} .. {res['ratio']['hi']:.3f}); target venue: {res['tier']['target']} "
        f"(backup: {res['tier']['backup']})")
    # freeze the clocks now that the ratio has been seen
    rec = read_json(runner.clock_fix_path(), None)
    if not (rec and rec.get("locked")):
        write_json(runner.clock_fix_path(), {**fx, "locked": True, "locked_at": now_iso(),
                                             "clock_hash": combine_hashes([str(sorted(fx.items()))]), "history": history})
        log("clocks are now frozen: " + str(fx))
    gates_ok = bool(history[-1]["lead_lag"]["passes"] and history[-1]["jisdor_lag"]["passes"]
                    and history[-1]["stamps"]["passes"] and np.isfinite(res["ratio"]["median_ratio"]))
    checks.write_check_record("pilot0_gates", {"passed": gates_ok, "clock_fix": fx, "data_hash": ctx.data_hash,
                                                "tier": res["tier"]["target"], "ratio_upper_bound": res["ratio"]["hi"]})
    res["gates_passed"] = gates_ok
    return res
