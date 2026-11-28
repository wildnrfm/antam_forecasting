"""Robustness analyses: representative models, walk-forward, seeds, last-update sensitivity, sub-periods.

All are computed from stored predictions; the loss is the squared h-day return error (as everywhere else).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import config as C
from . import stats as S
from .analysis import EFFECT_PAIRS, pair_name, save_table
from .common import now_iso, read_json, write_json
from .runner import Cell, Store


def _mse(a: dict, split: str = "test") -> float:
    return float(np.mean((a[f"y_{split}"] - a[f"r_hat_{split}"]) ** 2))


# ---------------------------------------------------------------------------------------------
# Representative models (chosen on the VALIDATION rows only)
# ---------------------------------------------------------------------------------------------
def representatives_path() -> str:
    return os.path.join(C.OUT_DIR, "tables", "representatives.json")


def select_representatives(store: Store, horizons=None) -> tuple[dict, pd.DataFrame]:
    """DPformer, the best DL model other than DPformer and the best ML model, on design 5, by the mean over
    horizons of the within-family rank of the VALIDATION MSE of the return (test rows are never read)."""
    hs = horizons or C.HORIZONS
    rows = [{"horizon": h, "model": m, "family": C.FAMILY[m], "validation_mse_return": _mse(store.get(Cell("main", 5, m, h)), "val")}
            for h in hs for m in C.ALL_MODELS]
    df = pd.DataFrame(rows)
    dl_other = [m for m in C.DL_MODELS if m != "dpformer"]

    def mean_rank(models):
        sub = df[df.model.isin(models)].copy()
        sub["rank_in_group"] = sub.groupby("horizon")["validation_mse_return"].rank(method="average")
        return sub.groupby("model")["rank_in_group"].mean().sort_values()

    r_dl, r_ml = mean_rank(dl_other), mean_rank(C.ML_MODELS)
    sel = {"representatives": ["dpformer", r_dl.index[0], r_ml.index[0]],
           "rule": "design 5; mean over horizons of the within-group rank of validation MSE of the return; "
                   "DPformer fixed, best DL other than DPformer, best ML",
           "mean_validation_rank_dl_other": r_dl.round(3).to_dict(), "mean_validation_rank_ml": r_ml.round(3).to_dict(),
           "created": now_iso(), "protocol": C.PROTOCOL, "config_hash": C.CONFIG_HASH}
    table = df.groupby(["model", "family"], as_index=False)["validation_mse_return"].mean()
    table["mean_rank_in_group"] = table["model"].map({**r_dl.to_dict(), **r_ml.to_dict()})
    return sel, table


def load_representatives() -> list | None:
    rec = read_json(representatives_path(), None)
    return None if rec is None else list(rec["representatives"])


def ensure_representatives(store: Store, log=print) -> list:
    """Select the representatives from the stored validation losses (cheap, deterministic) and write them. The file
    is rewritten only when the choice changes; a changed choice is reported (walk-forward cells of the earlier choice
    stay on disk but are no longer used)."""
    sel, table = select_representatives(store)
    old = read_json(representatives_path(), None)
    if old is not None and list(old["representatives"]) == list(sel["representatives"]) \
            and old.get("config_hash") == C.CONFIG_HASH:
        log(f"representatives (unchanged): {sel['representatives']}")
    else:
        if old is not None and list(old["representatives"]) != list(sel["representatives"]):
            log(f"representatives CHANGED from {old['representatives']} to {sel['representatives']}")
        write_json(representatives_path(), sel)
        log(f"representatives written: {sel['representatives']}")
    save_table(table, "table_representatives_validation.csv")
    return list(sel["representatives"])


# ---------------------------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------------------------
WF_PAIRS = [(4, 2, C.RQ_TIME_MEDIAN, "Q1 time, no gold"), (5, 3, C.RQ_TIME_MEDIAN, "Q1 time, with gold"),
            (5, 4, C.RQ_CONTENT_MEDIAN, "Q2 content (W2)"), (3, 2, None, "gold effect, W1 (descriptive)")]


def walk_forward_tables(store: Store, reps: list | None, log=print) -> dict:
    folds = range(1, C.WF_N_FOLDS + 1)
    rows = []
    for k in folds:
        for d in (2, 3, 4, 5):
            for m in C.ML_MODELS:
                a = store.get(Cell("wf", d, m, C.WF_ML_H, fold=k))
                rows.append({"fold": k, "design": d, "model": m, "horizon": C.WF_ML_H, "mse_return": _mse(a),
                             "n_test": len(a["y_test"]), "test_first_origin": str(a["date_test"][0]),
                             "test_last_origin": str(a["date_test"][-1])})
    ml = pd.DataFrame(rows)
    pr, fs = [], []
    for a_, b_, thr, label in WF_PAIRS:
        med_by_fold = []
        for k in folds:
            g = ml[ml.fold == k]
            ra = g[g.design == a_].set_index("model")["mse_return"]
            rb = g[g.design == b_].set_index("model")["mse_return"].loc[ra.index]
            r = ra / rb
            med_by_fold.append(float(np.median(r)))
            pr.append({"pair": pair_name(a_, b_), "comparison": label, "fold": k, "median_mse_ratio": float(np.median(r)),
                       "models_ratio_below_1": int((r < 1).sum()), "n_models": len(r)})
        below = int(sum(v < 1 for v in med_by_fold))
        med = float(np.median(med_by_fold))
        rule = None if thr is None else bool(below >= C.WF_MIN_FOLDS and med < thr)
        fs.append({"pair": pair_name(a_, b_), "comparison": label, "folds_median_ratio_below_1": below,
                   "n_folds": len(med_by_fold), "median_of_fold_medians": med, "threshold": thr,
                   "meets_walk_forward_rule": rule})
    out = {"walk_forward_ml": ml, "walk_forward_pairs": pd.DataFrame(pr), "walk_forward_summary": pd.DataFrame(fs)}
    if reps:
        dr = []
        for k in folds:
            for h in C.WF_REP_H:
                for m in reps:
                    a = store.get(Cell("wf", 5, m, h, fold=k))
                    dr.append({"fold": k, "horizon": h, "model": m, "family": C.FAMILY[m], "design": 5, "mse_return": _mse(a),
                               "n_test": len(a["y_test"]), "independent_obs": round(len(a["y_test"]) / h, 1)})
        rep = pd.DataFrame(dr)
        rep["rank_among_representatives"] = rep.groupby(["fold", "horizon"])["mse_return"].rank()
        out["walk_forward_representatives"] = rep
    return out


# ---------------------------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------------------------
def seed_decision_path() -> str:
    return os.path.join(C.OUT_DIR, "logs", "seed_decision.json")


def active_extra_seeds() -> list:
    rec = read_json(seed_decision_path(), None)
    return list(rec["seeds_extra"]) if rec else list(C.SEEDS_EXTRA)


def decide_seeds(log=print) -> dict:
    """Locked seed rule, written ONCE and BEFORE any seed cell is trained (the decision cannot depend on the seed
    results). SEED_BUDGET_HOURS = None: every planned extra seed is run. A number: the hours of the planned seed cells
    are estimated as (mean seconds of the stored main DL cells of the multi-seed models on designs 4 and 5) x (number of
    planned seed cells); above the budget the fallback seeds are used."""
    from . import runner
    path = seed_decision_path()
    rec = read_json(path, None)
    if rec is not None and rec.get("config_hash") == C.CONFIG_HASH and rec.get("protocol") == C.PROTOCOL:
        log(f"seed decision (already written {rec['created']}): extra seeds {rec['seeds_extra']} - {rec['reason']}")
        return rec
    planned = list(C.SEEDS_EXTRA)
    n_planned = len(runner.seed_cells(planned))
    est_hours, mean_sec = None, None
    if C.SEED_BUDGET_HOURS is None:
        seeds, reason = planned, "no time budget set: every planned extra seed is run"
    else:
        t = runner.cells_table("main")
        t = t[(t.family == "DL") & (t.model.isin(C.MODELS_MULTISEED)) & (t.design.isin([4, 5]))]
        if t.empty:
            raise RuntimeError("seed decision needs the main DL cells of designs 4 and 5 (their mean time); run notebook "
                               "05 first or set SEED_BUDGET_HOURS = None")
        mean_sec = float(t["seconds"].mean())
        est_hours = mean_sec * n_planned / 3600.0
        fallback = [s for s in C.SEEDS_FALLBACK if s in planned] or planned
        if est_hours <= C.SEED_BUDGET_HOURS:
            seeds, reason = planned, f"estimated {est_hours:.1f} h <= budget {C.SEED_BUDGET_HOURS} h"
        else:
            seeds, reason = fallback, f"estimated {est_hours:.1f} h > budget {C.SEED_BUDGET_HOURS} h: fallback seeds"
    rec = {"seeds_extra": seeds, "planned_seeds": planned, "n_planned_cells": n_planned, "budget_hours": C.SEED_BUDGET_HOURS,
           "mean_dl_cell_seconds": mean_sec, "estimated_hours": est_hours, "reason": reason, "created": now_iso(),
           "protocol": C.PROTOCOL, "config_hash": C.CONFIG_HASH}
    write_json(path, rec)
    log(f"seed decision written: extra seeds {seeds} - {reason}")
    return rec


def seed_tables(store: Store, seeds_extra: list | None = None, horizons=None) -> dict:
    seeds = [C.SEED] + list(active_extra_seeds() if seeds_extra is None else seeds_extra)
    hs = horizons or C.HORIZONS
    rows = []
    for s in seeds:
        kind = "main" if s == C.SEED else "seed"
        for m in C.MODELS_MULTISEED:
            for h in hs:
                a4 = store.get(Cell(kind, 4, m, h, seed=s))
                a5 = store.get(Cell(kind, 5, m, h, seed=s))
                m4, m5 = _mse(a4), _mse(a5)
                rows.append({"model": m, "horizon": h, "seed": s, "mse_design4": m4, "mse_design5": m5,
                             "mse_ratio_5_vs_4": m5 / m4})
    df = pd.DataFrame(rows)
    g = df.groupby(["horizon", "model"])
    summ = g.agg(n_seeds=("seed", "nunique"), ratio_min=("mse_ratio_5_vs_4", "min"), ratio_max=("mse_ratio_5_vs_4", "max"),
                 ratio_mean=("mse_ratio_5_vs_4", "mean"), ratio_sd=("mse_ratio_5_vs_4", "std"),
                 mse4_mean=("mse_design4", "mean"), mse4_sd=("mse_design4", "std"),
                 mse5_mean=("mse_design5", "mean"), mse5_sd=("mse_design5", "std")).reset_index()
    summ["all_seeds_below_1"] = summ["ratio_max"] < 1.0
    dec = {}
    for h in hs:
        s_h = summ[summ.horizon == h]
        dec[h] = {"models_all_seeds_below_1": int(s_h["all_seeds_below_1"].sum()), "n_models": int(len(s_h)),
                  "n_seeds": int(s_h["n_seeds"].min())}
    h1 = dec.get(1)
    robust = None if h1 is None else bool(h1["models_all_seeds_below_1"] >= C.SEED_MIN_MODELS)
    return {"seed_runs": df, "seed_summary": summ, "seed_rule": {"by_horizon": dec, "content_effect_robust_to_seed_h1": robust,
                                                                 "rule": f"ratio 5 vs 4 < 1 on every seed for >= {C.SEED_MIN_MODELS} of {len(C.MODELS_MULTISEED)} DL models (h=1)"}}


# ---------------------------------------------------------------------------------------------
# Last Antam update of the day instead of the first (10 ML models, designs 4 and 5)
# ---------------------------------------------------------------------------------------------
def sensitivity_table(store: Store, LS: dict, horizons=None) -> pd.DataFrame:
    rows = []
    for h in (horizons or C.HORIZONS):
        ls = LS[h]
        ratios_first, ratios_last = [], []
        L4l, L5l = [], []
        for m in C.ML_MODELS:
            a4 = store.get(Cell("sens", 4, m, h, mode="last"))
            a5 = store.get(Cell("sens", 5, m, h, mode="last"))
            if not np.array_equal(a4["date_test"], ls.dates):
                raise ValueError("sensitivity cells use other test dates than the main cells")
            l4, l5 = (a4["y_test"] - a4["r_hat_test"]) ** 2, (a5["y_test"] - a5["r_hat_test"]) ** 2
            L4l.append(l4)
            L5l.append(l5)
            r_last = float(l5.mean() / l4.mean())
            r_first = float(ls.loss(5, m).mean() / ls.loss(4, m).mean())
            ratios_first.append(r_first)
            ratios_last.append(r_last)
            rows.append({"horizon": h, "model": m, "ratio_5_vs_4_first_update": r_first, "ratio_5_vs_4_last_update": r_last,
                         "ci_low_last": np.nan, "ci_high_last": np.nan})
        med = S.median_ratio_with_ci(np.column_stack(L5l), np.column_stack(L4l), ls.W)
        rows.append({"horizon": h, "model": "MEDIAN OF 10 ML", "ratio_5_vs_4_first_update": float(np.median(ratios_first)),
                     "ratio_5_vs_4_last_update": med["median_ratio"], "ci_low_last": med["lo"], "ci_high_last": med["hi"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Sub-periods at h = 1
# ---------------------------------------------------------------------------------------------
def volatility_series(p: pd.Series) -> pd.Series:
    """Standard deviation of the daily Antam return over the 20 days ending on the origin day."""
    return p.pct_change().rolling(C.VOL_WINDOW).std()


def subperiod_table(LS: dict, ctx, h: int = 1) -> pd.DataFrame:
    if h not in LS:
        return pd.DataFrame()
    ls = LS[h]
    n = ls.n
    design = ctx.design(5)
    sp = ctx.split(Cell("main", 5, "elasticnet", h))
    vol = volatility_series(design.p)
    thr = float(np.nanpercentile(vol.iloc[sp.train].to_numpy(), C.VOL_PERCENTILE))
    v_test = vol.iloc[sp.test].to_numpy()
    half = n // 2
    masks = {"test, first half": np.arange(n) < half, "test, second half": np.arange(n) >= half,
             f"calm days (20-day volatility <= P{C.VOL_PERCENTILE} of training)": v_test <= thr,
             f"volatile days (20-day volatility > P{C.VOL_PERCENTILE} of training)": v_test > thr}
    rows = []
    for name, mask in masks.items():
        k = int(mask.sum())
        if k < 30:
            continue
        Wk = S.block_weights(k, S.block_len(h))
        for a, b, label in EFFECT_PAIRS:
            La, Lb = ls.mat(a, C.ALL_MODELS)[mask], ls.mat(b, C.ALL_MODELS)[mask]
            med = S.median_ratio_with_ci(La, Lb, Wk)
            pv = np.array([S.dm_hln(La[:, j], Lb[:, j], h)["p"] for j in range(La.shape[1])])
            rej, _ = S.bh(pv, C.BH_Q)
            rows.append({"subsample": name, "pair": pair_name(a, b), "comparison": label, "horizon": h, "n_obs": k,
                         "first_origin": str(ls.dates[mask][0]), "last_origin": str(ls.dates[mask][-1]),
                         "volatility_threshold": thr, "median_mse_ratio": med["median_ratio"], "ci_low": med["lo"],
                         "ci_high": med["hi"], "models_ratio_below_1": int((La.mean(0) / Lb.mean(0) < 1).sum()),
                         "models_pass_bh": int(rej.sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------
def run_robustness(store: Store, LS: dict, ctx, log=print, parts=("walk_forward", "seeds", "sensitivity", "subperiods")) -> dict:
    res = {}
    if "walk_forward" in parts:
        reps = load_representatives()
        log(f"walk-forward tables (representatives: {reps})")
        res.update(walk_forward_tables(store, reps, log))
    if "seeds" in parts:
        log("seed tables")
        res.update(seed_tables(store))
    if "sensitivity" in parts:
        log("last-update sensitivity")
        res["sensitivity_last_update"] = sensitivity_table(store, LS)
    if "subperiods" in parts:
        log("sub-periods")
        res["subperiods"] = subperiod_table(LS, ctx)
    names = {"walk_forward_ml": "table_walk_forward_ml.csv", "walk_forward_pairs": "table_walk_forward_pairs.csv",
             "walk_forward_summary": "table_walk_forward_summary.csv",
             "walk_forward_representatives": "table_walk_forward_representatives.csv", "seed_runs": "table_seed_runs.csv",
             "seed_summary": "table_seed_summary.csv", "sensitivity_last_update": "table_sensitivity_last_update.csv",
             "subperiods": "table_subperiods.csv"}
    for k, fn in names.items():
        if k in res:
            save_table(res[k], fn)
    if "seed_rule" in res:
        write_json(os.path.join(C.OUT_DIR, "tables", "seed_rule.json"), res["seed_rule"])
    return res
