"""Results summary (English) and one Excel workbook with every table, both written from the stored tables.

The summary states numbers and the outcomes of the locked rules, nothing else: it never reads a result into a claim
beyond what the rules say. If the run was QUICK or SYNTHETIC the first line of the summary says so.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import config as C
from .common import now_iso, read_json


def _t(name: str) -> pd.DataFrame | None:
    p = os.path.join(C.OUT_DIR, "tables", name)
    return pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 0 else None


def _fmt(v, f="{:.3f}"):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "-"
        return f.format(v)
    return str(v)


def _md(df: pd.DataFrame, fmts: dict | None = None) -> str:
    fmts = fmts or {}
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c], fmts.get(c, "{:.3f}")) for c in cols) + " |")
    return "\n".join(lines)


def _hs() -> list:
    return [h for h in (1, 5) if h in C.HORIZONS]


def build_summary() -> str:
    L: list = []
    flags = []
    if C.SYNTHETIC:
        flags.append("SYNTHETIC DATA - code test, NOT results")
    if C.QUICK:
        flags.append("QUICK mode - reduced budgets, NOT results")
    if flags:
        L.append("> " + " | ".join(flags))
        L.append("")
    L += ["# Results summary", "", f"Protocol `{C.PROTOCOL}`, configuration `{C.CONFIG_HASH}`, written {now_iso()}.",
          "Numbers come from outputs/tables. MSE is the mean squared error of the h-day return; every test and every "
          "ranking uses it. Price-space errors (MAE, RMSE, sMAPE, MAPE) are descriptive.", ""]

    p0 = read_json(os.path.join(C.OUT_DIR, "pilot0", "pilot0.json"), None)
    if p0:
        r, tier = p0["ratio"], p0["tier"]
        L += ["## Pilot 0 (training and validation rows only)", "",
              f"- Median MSE ratio, design 5 vs design 2, h = {r['h']}: {r['median_ratio']:.3f} "
              f"(95 % interval {r['lo']:.3f} to {r['hi']:.3f}; {r['n_validation']} validation origins).",
              f"- Target venue set by the locked thresholds: {tier['target']} (backup: {tier['backup']}). This is a plan, "
              f"not a promise.", ""]

    dec = read_json(os.path.join(C.OUT_DIR, "tables", "decisions.json"), None)
    if dec:
        q1, q2, q3, pl = dec["Q1_time"], dec["Q2_content"], dec["Q3_model"], dec["placebo"]
        L += ["## Locked decisions", "", "Rules are listed in tables/decisions.json (`locked_rules`).", ""]
        rows = []
        for k, v in q1["pairs"].items():
            rows.append({"question": "Q1 time", "comparison": k, "median MSE ratio": v["median_ratio"],
                         "95 % CI": f"{v['ci'][0]:.3f} to {v['ci'][1]:.3f}", "models passing BH": v["models_pass_bh"],
                         "result": "pass" if v["passes"] else "fail"})
        v = q2["5 vs 4"]
        rows.append({"question": "Q2 content", "comparison": "5 vs 4", "median MSE ratio": v["median_ratio"],
                     "95 % CI": f"{v['ci'][0]:.3f} to {v['ci'][1]:.3f}", "models passing BH": v["models_pass_bh"],
                     "result": "pass" if v["passes"] else "fail"})
        v = q2["3 vs 2"]
        rows.append({"question": "Q2 content", "comparison": "3 vs 2 (W1 part)", "median MSE ratio": v["median_ratio"],
                     "95 % CI": f"{v['ci'][0]:.3f} to {v['ci'][1]:.3f}", "models passing BH": v["models_pass_bh"],
                     "result": "W1 part " + ("supported" if q2.get("w1_part_supported") else "not supported")})
        L += [_md(pd.DataFrame(rows), {"models passing BH": "{:.0f}"}), "",
              f"- Q1 (time): {'supported' if q1['supported'] else 'not supported'}.",
              f"- Q2 (content): {'supported' if q2['supported'] else 'not supported'}.",
              f"- Q3 (Structural formula): {q3['verdict']}.",
              f"- Placebo (design 6 vs 4, median of 10 ML models, h = 1): {pl['median_ratio_6_vs_4']:.3f} "
              f"(95 % CI {pl['ci'][0]:.3f} to {pl['ci'][1]:.3f}); {pl['verdict']}", ""]

    es = _t("table_effects_summary.csv")
    if es is not None:
        L += ["## Median MSE ratios by design pair", "", "Ratio below 1: the first design of the pair forecasts better. "
              "Medians are over the 21 models; intervals are moving-block bootstrap.", ""]
        sub = es[es.horizon.isin(_hs())][["pair", "comparison", "horizon", "median_mse_ratio", "median_ci_low",
                                          "median_ci_high", "models_ratio_below_1", "models_pass_bh", "independent_obs"]]
        L += [_md(sub, {"horizon": "{:.0f}", "models_ratio_below_1": "{:.0f}", "models_pass_bh": "{:.0f}",
                        "independent_obs": "{:.1f}"}), ""]

    ch = _t("table_champions.csv")
    fs = _t("table_family_share_top.csv")
    if ch is not None:
        L += ["## Rankings: pooled (21 models), DL only (11) and ML only (10)", "",
              "Champion = lowest MSE of the return within each view.", ""]
        sub = ch[ch.horizon.isin(_hs()) & ch.design.isin([4, 5])].copy()
        sub = sub.pivot_table(index=["design", "horizon"], columns="view", values="champion", aggfunc="first").reset_index()
        L += [_md(sub, {"design": "{:.0f}", "horizon": "{:.0f}"}), ""]
    if fs is not None:
        sub = fs[fs.horizon.isin(_hs()) & fs.design.isin([4, 5])]
        L += ["DL models among the top 5 and top 10 of the pooled ranking:", "",
              _md(sub, {"design": "{:.0f}", "horizon": "{:.0f}", "dl_in_top5": "{:.0f}", "dl_in_top10": "{:.0f}",
                        "best_dl_pooled_rank": "{:.0f}", "best_ml_pooled_rank": "{:.0f}"}), ""]
    ms = _t("table_mcs_sizes.csv")
    if ms is not None:
        sub = ms[ms.horizon.isin(_hs()) & ms.design.isin([4, 5])][["design", "horizon", "view", "n_models", "mcs_size"]]
        L += [f"Model confidence set sizes (alpha = {C.MCS_ALPHA}, Tmax statistic):", "",
              _md(sub, {"design": "{:.0f}", "horizon": "{:.0f}", "n_models": "{:.0f}", "mcs_size": "{:.0f}"}), ""]

    vs = _t("table_variance_shares.csv")
    if vs is not None:
        L += ["## Variance of log MSE across the 105 cells (design x model)", "",
              "Two-way decomposition without interaction; the remainder holds the interaction and noise.", "",
              _md(vs[["horizon", "source", "share", "ci_low", "ci_high"]], {"horizon": "{:.0f}"}), ""]

    wf = _t("table_walk_forward_summary.csv")
    if wf is not None:
        L += ["## Walk-forward (expanding window, refit in every fold)", "", _md(wf, {
            "folds_median_ratio_below_1": "{:.0f}", "n_folds": "{:.0f}"}), ""]
    sr = read_json(os.path.join(C.OUT_DIR, "tables", "seed_rule.json"), None)
    if sr:
        L += ["## Seed robustness (six DL models, designs 4 and 5)", "",
              f"- Rule: {sr['rule']}.",
              f"- Result at h = 1: {'robust' if sr['content_effect_robust_to_seed_h1'] else 'not robust'} "
              f"({sr['by_horizon'].get('1', {}).get('models_all_seeds_below_1', '-')} of "
              f"{sr['by_horizon'].get('1', {}).get('n_models', '-')} models below 1 on every seed; "
              f"{sr['by_horizon'].get('1', {}).get('n_seeds', '-')} seeds per model).", ""]
    se = _t("table_sensitivity_last_update.csv")
    if se is not None:
        sub = se[(se.model == "MEDIAN OF 10 ML") & se.horizon.isin(_hs())][[
            "horizon", "ratio_5_vs_4_first_update", "ratio_5_vs_4_last_update", "ci_low_last", "ci_high_last"]]
        L += ["## Sensitivity: last Antam update of the day instead of the first", "",
              "Median over the 10 ML models of MSE(design 5) / MSE(design 4).", "", _md(sub, {"horizon": "{:.0f}"}), ""]
    sp = _t("table_subperiods.csv")
    if sp is not None and len(sp):
        sub = sp[sp.pair.isin(["4 vs 2", "5 vs 4"])][["subsample", "pair", "n_obs", "median_mse_ratio", "ci_low", "ci_high",
                                                      "models_pass_bh"]]
        L += ["## Sub-periods at h = 1", "", _md(sub, {"n_obs": "{:.0f}", "models_pass_bh": "{:.0f}"}), ""]

    sh = _t("table_shapley_importance.csv")
    sb = _t("table_shapley_blocks.csv")
    if sh is not None:
        L += ["## Shapley attribution (design 5, representatives, grouped variables)", "",
              "Share of the mean absolute Shapley value; top three variables per model and horizon.", ""]
        rows = []
        for (m, h), g in sh.groupby(["model", "horizon"], sort=False):
            top = g.sort_values("rank").head(3)
            rows.append({"model": m, "family": g["family"].iloc[0], "horizon": h,
                         "top 3 variables (share)": "; ".join(f"{r.variable} ({100 * r.share_of_total:.1f} %)"
                                                             for r in top.itertuples())})
        L += [_md(pd.DataFrame(rows), {"horizon": "{:.0f}"}), ""]
        if sb is not None:
            piv = sb.pivot_table(index=["model", "family", "horizon"], columns="block", values="share_of_total").reset_index()
            L += ["Share by block:", "", _md(piv, {"horizon": "{:.0f}"}), ""]

    fi = read_json(os.path.join(C.OUT_DIR, "FINAL_INTEGRITY.json"), None)
    if fi:
        m = fi["manifest"]
        L += ["## Final integrity", "", f"- Status: {'PASSED' if m['passed'] else 'FAILED'} ({m['n_fail']} failed checks); "
              f"finished {m['finished']}.",
              f"- Cells current of planned: {m['cells_current_of_planned']}.", f"- Data hash {m['data_hash']}; "
              f"configuration hash {m['config_hash']}.", ""]
    return "\n".join(L)


def write_summary(log=print) -> str:
    txt = build_summary()
    path = os.path.join(C.OUT_DIR, "RESULTS_SUMMARY.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(txt)
    log(f"summary written: {path} ({len(txt.splitlines())} lines)")
    return path


def write_workbook(log=print) -> str | None:
    """One .xlsx with every CSV table (one sheet each; names shortened to the 31 characters Excel allows)."""
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        log("openpyxl is not installed: the Excel workbook was skipped (pip install openpyxl)")
        return None
    folder = os.path.join(C.OUT_DIR, "tables")
    path = os.path.join(C.OUT_DIR, "all_tables.xlsx")
    names = sorted(f for f in os.listdir(folder) if f.endswith(".csv"))
    used = set()
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        idx = []
        for fn in names:
            base = fn[len("table_"):-4] if fn.startswith("table_") else fn[:-4]
            sheet = base[:31]
            k = 1
            while sheet in used:
                k += 1
                sheet = base[:28] + f"_{k}"
            used.add(sheet)
            df = pd.read_csv(os.path.join(folder, fn))
            df.to_excel(xw, sheet_name=sheet, index=False)
            idx.append({"sheet": sheet, "file": fn, "rows": len(df), "columns": len(df.columns)})
        pd.DataFrame(idx).to_excel(xw, sheet_name="index", index=False)
    log(f"workbook written: {path} ({len(names)} tables)")
    return path
