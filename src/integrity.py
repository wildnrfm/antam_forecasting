"""Final integrity checks (last notebook).

Everything that can be verified mechanically is verified here, from the files on disk:
  * records and hashes (Pilot 0, spot check, design checks, locked clocks, MOSSA) agree with the current data and
    configuration, and Pilot 0 never saw a test row;
  * every kind of cell (main, seed, sensitivity, walk-forward) is complete, current and free of failures;
  * all main cells of one horizon share identical test dates and targets;
  * the main tables are recomputed independently from the raw predictions (src/recompute.py), zero differences;
  * every table and figure of the plan exists, table headers are English-only ASCII, and no table mentions a method
    that is not part of the experiment;
  * the Shapley refits reproduce the stored test predictions.
One FAIL means the results must not be used until the cause is found. INFO rows are reported, never failed.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np
import pandas as pd

from . import checks, config as C, recompute, robustness, runner
from .analysis import save_table
from .common import combine_hashes, ensure_dir, now_iso, read_json, versions, write_json

SHAP_REFIT_TOL = 1e-4          # largest tolerated |refit - stored| of a Shapley refit, in return units

REQUIRED_TABLES = [
    "table_main_metrics.csv", "table_rankings.csv", "table_champions.csv", "table_average_rank.csv",
    "table_spearman_mse_vs_mae.csv", "table_view_agreement.csv", "table_family_share_top.csv",
    "table_rank_change_4_to_5.csv", "table_mcs_membership.csv", "table_mcs_sizes.csv", "table_effects_by_model.csv",
    "table_effects_summary.csv", "table_variance_shares.csv", "table_placebo.csv", "table_structural_vs_models.csv",
    "table_decisions.csv", "table_design_overview.csv", "table_birth_audit.csv", "table_mutation_test.csv",
    "table_splits.csv", "table_flat_price_share.csv", "table_walk_forward_ml.csv", "table_walk_forward_pairs.csv",
    "table_walk_forward_summary.csv", "table_walk_forward_representatives.csv", "table_seed_runs.csv",
    "table_seed_summary.csv", "table_sensitivity_last_update.csv", "table_subperiods.csv",
    "table_shapley_importance.csv", "table_shapley_blocks.csv", "table_representatives_validation.csv",
]
REQUIRED_JSON = ["decisions.json", "representatives.json", "seed_rule.json"]
# names of methods that are not part of the experiment (assembled from pieces so that this file does not contain them)
FORBIDDEN_IN_TABLES = re.compile(r"\b(" + "dri" + "ft|na" + "[iï]" + "ve)\\b", re.IGNORECASE)


def required_figures() -> list:
    hs = [h for h in (1, 5) if h in C.HORIZONS]
    f = ["fig01_information_timeline.png", "fig02_effect_vs_horizon.png", "fig04_variance_shares.png",
         "fig08_placebo.png", "fig10_walk_forward.png", "fig11_seed_robustness_h1.png", "fig12_subperiods.png",
         "fig13_sensitivity_last_update.png", "fig15_mossa_search.png", "fig16_pilot0.png",
         "fig17_ratio_heatmap_4_vs_2.png", "fig17_ratio_heatmap_5_vs_4.png", "fig18_mse_by_horizon.png",
         "fig19_shapley_importance.png"]
    for h in hs:
        f += [f"fig03_ratio_by_model_h{h}.png", f"fig05_mse_heatmap_h{h}.png", f"fig06_rank_views_h{h}.png",
              f"fig07_rank_change_4_to_5_h{h}.png", f"fig09_structural_h{h}.png"]
    return f


class _Rows:
    def __init__(self):
        self.rows: list = []

    def add(self, group: str, check: str, ok: bool, observed, expected="", info: bool = False) -> bool:
        status = "INFO" if info else ("PASS" if ok else "FAIL")
        self.rows.append({"group": group, "check": check, "status": status, "observed": str(observed),
                          "expected": str(expected)})
        return bool(ok) or info

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    @property
    def n_fail(self) -> int:
        return sum(r["status"] == "FAIL" for r in self.rows)


def _records(R: _Rows, ctx) -> None:
    g = "records"
    sc = checks.read_check_record("antam_spot_check")
    R.add(g, "Antam spot check against the official chart passed on the current data",
          bool(sc and sc.get("status") == "passed" and sc.get("data_hash") == ctx.data_hash),
          f"status={sc.get('status') if sc else 'missing'}", "passed, same data hash")
    dc = checks.read_check_record("design_checks")
    cur = {str(d): ctx.design(d).hash() for d in C.ML_DESIGNS}
    R.add(g, "design integrity checks passed on the current data, configuration and designs",
          bool(dc and dc.get("passed") and dc.get("data_hash") == ctx.data_hash and dc.get("config_hash") == C.CONFIG_HASH
               and dc.get("design_hashes") == cur),
          "ok" if dc and dc.get("design_hashes") == cur else "missing or other hashes", "passed, identical hashes")
    pg = checks.read_check_record("pilot0_gates")
    R.add(g, "Pilot 0 gates passed with the current clocks",
          bool(pg and pg.get("passed") and pg.get("data_hash") == ctx.data_hash and pg.get("config_hash") == C.CONFIG_HASH
               and pg.get("clock_fix") == ctx.clock_fix),
          f"passed={pg.get('passed') if pg else 'missing'}, clock_fix={pg.get('clock_fix') if pg else None}",
          f"passed, clock_fix={ctx.clock_fix}")
    cf = read_json(runner.clock_fix_path(), None)
    want = combine_hashes([str(sorted(ctx.clock_fix.items()))])
    R.add(g, "clocks are locked and the lock matches the clocks in use",
          bool(cf and cf.get("locked") and cf.get("clock_hash") == want),
          f"locked={cf.get('locked') if cf else 'missing'}", f"locked, clock hash {want}")
    p0 = read_json(os.path.join(C.OUT_DIR, "pilot0", "pilot0.json"), None)
    ok = False
    obs = "pilot0.json missing"
    if p0:
        ru = p0["ratio"]["rows_used"]
        d5 = ctx.design(5)
        sp = ctx.split(runner.Cell("main", 5, "elasticnet", p0["ratio"]["h"]))
        first_test = d5.index[int(sp.bounds["test_start"])]
        ok = bool(ru["test_rows_in_data_copy"] == 0 and pd.Timestamp(ru["last_row_in_data_copy"]) < first_test)
        obs = f"test rows in the Pilot 0 data copy = {ru['test_rows_in_data_copy']}; last row {ru['last_row_in_data_copy']}; " \
              f"first test origin {first_test.date()}"
    R.add(g, "Pilot 0 used no test row", ok, obs, "0 test rows; last row before the first test origin")
    for d in C.MOSSA_DESIGNS:
        rec = read_json(runner.mossa_path(d), None)
        design = ctx.design(d)
        ok = bool(rec and rec.get("protocol") == C.PROTOCOL and rec.get("config_hash") == C.CONFIG_HASH
                  and rec.get("data_hash") == ctx.data_hash and rec.get("design_hash") == design.hash())
        R.add(g, f"MOSSA result of design {d} is current", ok,
              "ok" if ok else ("missing" if rec is None else "other protocol, configuration, data or design"),
              "same protocol, configuration, data and design hash")
    sd = read_json(robustness.seed_decision_path(), None)
    R.add(g, "seed decision was written before the seed cells", bool(sd and sd.get("config_hash") == C.CONFIG_HASH),
          f"extra seeds {sd['seeds_extra']} ({sd['reason']})" if sd else "missing", "written once, current configuration")


def _cells(R: _Rows, ctx) -> dict:
    g = "cells"
    reps = robustness.load_representatives()
    R.add(g, "representatives file present", reps is not None, reps, "three models")
    seeds = robustness.active_extra_seeds()
    plan = {"main": runner.main_cells(), "seed": runner.seed_cells(seeds), "sens": runner.sens_cells(),
            "wf": runner.wf_cells(reps)}
    if not C.QUICK:
        locked = {"main": 585, "sens": 100, "wf": 276, "seed": 60 * len(seeds)}
        for k, v in locked.items():
            R.add(g, f"planned {k} cells equal the locked design", len(plan[k]) == v, len(plan[k]), v)
        R.add(g, "planned cells in total (585 + 240 + 100 + 276 = 1,201 with four extra seeds)",
              sum(len(v) for v in plan.values()) == sum(locked.values()),
              sum(len(v) for v in plan.values()), sum(locked.values()))
    else:
        R.add(g, "QUICK plan size", True, {k: len(v) for k, v in plan.items()}, "reduced plan", info=True)
    stats = {}
    for kind, cells in plan.items():
        current = [c for c in cells if runner.is_current(c, ctx)]
        stats[kind] = (len(current), len(cells))
        R.add(g, f"all {kind} cells stored and current", len(current) == len(cells), f"{len(current)} of {len(cells)}",
              f"{len(cells)} of {len(cells)}")
    failed = runner.failed_cells()
    R.add(g, "no failed cells", not failed, f"{len(failed)}: {failed[:5]}", "0")
    ids = {c.id for cells in plan.values() for c in cells}
    orphans = []
    for kind in plan:
        folder = os.path.join(C.OUT_DIR, "cells", kind)
        if os.path.isdir(folder):
            orphans += [f[:-5] for f in os.listdir(folder) if f.endswith(".json") and f[:-5] not in ids]
    R.add(g, "stored cells that are not part of the current plan (kept on disk, never used)", True, len(orphans),
          "0 expected unless the representatives changed", info=True)
    t = runner.cells_table("main")
    if len(t):
        ok = bool(all(grp["n_test"].nunique() == 1 and grp["test"].nunique() == 1 for _, grp in t.groupby("h")))
        R.add(g, "all main cells of one horizon share the same test origins", ok,
              {int(h): f"n_test={int(grp['n_test'].iloc[0])}, test={grp['test'].iloc[0]}" for h, grp in t.groupby("h")},
              "one test window per horizon")
        dl = t[t.family == "DL"]
        R.add(g, "mean seconds per main cell (DL / ML)", True,
              f"DL {dl['seconds'].mean():.0f} s over {len(dl)} cells; ML {t[t.family == 'ML']['seconds'].mean():.1f} s",
              "", info=True)
    libs = set()
    for kind in plan:
        folder = os.path.join(C.OUT_DIR, "cells", kind)
        if os.path.isdir(folder):
            for fn in os.listdir(folder):
                if fn.endswith(".json"):
                    rec = read_json(os.path.join(folder, fn), {})
                    libs.add(json.dumps(rec.get("libs", {}), sort_keys=True))
    R.add(g, "library versions are identical in every stored cell", len(libs) <= 1, f"{len(libs)} distinct sets",
          "1 (if more, the run spanned a library update; results stay valid but report both)")
    const = []
    for cell in plan["main"]:
        p = runner.cell_npz_path(cell)
        if os.path.exists(p):
            with np.load(p) as z:
                if float(np.std(z["r_hat_test"])) < 1e-9:
                    const.append({"design": cell.design, "model": cell.model, "horizon": cell.h})
    if const:
        save_table(pd.DataFrame(const), "table_constant_forecasts.csv")
    R.add(g, "main cells whose test forecasts are constant (reported, see table_constant_forecasts.csv)", True, len(const),
          "0 is normal", info=True)
    return {"plan": plan, "stats": stats, "seeds": seeds, "reps": reps}


def _recompute(R: _Rows) -> pd.DataFrame | None:
    g = "recomputation"
    try:
        df = recompute.recompute_and_compare(log=lambda *a: None)
    except Exception as e:                                          # noqa: BLE001
        R.add(g, "independent recomputation of the main tables ran", False, f"{type(e).__name__}: {e}", "no error")
        return None
    save_table(df, "table_recompute_check.csv")
    bad = df[~df["passed"]]
    R.add(g, "independent recomputation: metrics, ratios, DM-HLN, Clark-West, BH, MCS, ranks, variance shares, placebo, "
             "Structural", bad.empty, f"{len(df)} comparisons, {len(bad)} differ", "0 differ (relative tolerance 1e-9)")
    return df


def _outputs(R: _Rows) -> None:
    g = "outputs"
    tdir, fdir = os.path.join(C.OUT_DIR, "tables"), os.path.join(C.OUT_DIR, "figures")
    miss_t = [t for t in REQUIRED_TABLES if not os.path.exists(os.path.join(tdir, t))
              or os.path.getsize(os.path.join(tdir, t)) == 0]
    miss_j = [t for t in REQUIRED_JSON if not os.path.exists(os.path.join(tdir, t))]
    R.add(g, "every planned table exists", not miss_t and not miss_j, f"missing {miss_t + miss_j}", "none missing")
    figs = required_figures()
    miss_f = [f for f in figs if not os.path.exists(os.path.join(fdir, f)) or os.path.getsize(os.path.join(fdir, f)) == 0]
    has14 = os.path.isdir(fdir) and any(f.startswith("fig14_forecast_example_") for f in os.listdir(fdir))
    R.add(g, "every planned figure exists", not miss_f and has14, f"missing {miss_f}{'' if has14 else ' + fig14'}",
          "none missing")
    non_ascii, banned = [], []
    if os.path.isdir(tdir):
        for fn in sorted(os.listdir(tdir)):
            if not fn.endswith(".csv"):
                continue
            with open(os.path.join(tdir, fn), encoding="utf-8") as f:
                head = f.readline()
                body = f.read()
            if not head.isascii():
                non_ascii.append(fn)
            if FORBIDDEN_IN_TABLES.search(head + body):
                banned.append(fn)
    R.add(g, "table headers are ASCII (English-only column names)", not non_ascii, non_ascii, "none")
    R.add(g, "no table mentions a method that is not part of the experiment", not banned, banned, "none")


def _shapley(R: _Rows) -> None:
    g = "shapley"
    p = os.path.join(C.OUT_DIR, "tables", "table_shapley_importance.csv")
    if not os.path.exists(p):
        R.add(g, "Shapley table present", False, "missing", "present")
        return
    t = pd.read_csv(p)
    d = t["refit_max_abs_diff_vs_stored"].dropna()
    if d.empty:
        R.add(g, "refit of every explained model reproduces its stored test forecasts", False, "no stored forecasts to compare",
              f"<= {SHAP_REFIT_TOL}")
    else:
        worst = t.loc[d.idxmax(), ["model", "horizon"]].tolist()
        R.add(g, "refit of every explained model reproduces its stored test forecasts",
              bool(d.max() <= SHAP_REFIT_TOL), f"largest difference {d.max():.2e} ({worst[0]}, h={worst[1]})",
              f"<= {SHAP_REFIT_TOL} (return units)")
    share = t.groupby(["model", "horizon"])["share_of_total"].sum()
    R.add(g, "variable shares add to one for every model and horizon", bool(np.allclose(share, 1.0, atol=1e-9)),
          f"min {share.min():.12f}, max {share.max():.12f}", "1")


def run_final_integrity(ctx, log=print) -> dict:
    R = _Rows()
    _records(R, ctx)
    info = _cells(R, ctx)
    _recompute(R)
    _outputs(R)
    _shapley(R)
    tab = R.frame()
    save_table(tab, "table_final_integrity.csv")
    passed = R.n_fail == 0
    v = versions()
    manifest = {"finished": now_iso(), "passed": passed, "n_fail": R.n_fail, "protocol": C.PROTOCOL,
                "config_hash": C.CONFIG_HASH, "data_hash": ctx.data_hash, "clock_fix": ctx.clock_fix,
                "design_hashes": {str(d): ctx.design(d).hash() for d in C.ML_DESIGNS},
                "cells_current_of_planned": {k: f"{a} of {b}" for k, (a, b) in info["stats"].items()},
                "extra_seeds": info["seeds"], "representatives": info["reps"], "libraries": v,
                "quick": C.QUICK, "synthetic": C.SYNTHETIC}
    ensure_dir(C.OUT_DIR)
    write_json(os.path.join(C.OUT_DIR, "FINAL_INTEGRITY.json"), {"manifest": manifest, "checks": tab.to_dict("records")})
    for r in tab.itertuples():
        log(f"[{r.status:<4s}] {r.group:<13s} {r.check} -> {r.observed}")
    log("FINAL INTEGRITY " + ("PASSED" if passed else f"FAILED ({R.n_fail} checks)"))
    return {"passed": passed, "table": tab, "manifest": manifest}
