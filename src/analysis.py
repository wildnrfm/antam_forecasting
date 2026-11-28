"""Main-result tables and the decisions of the three research questions (all from the stored raw predictions).

Loss everywhere: squared h-day return error. Output tables have English column names.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import config as C
from . import stats as S
from .common import ensure_dir, now_iso, write_json
from .runner import Cell, Store

DESIGN_LABEL = {1: "W1/I0", 2: "W1/I1", 3: "W1/I2", 4: "W2/I1", 5: "W2/I2", 6: "W2/I2 placebo"}
VIEWS = {"pooled": C.ALL_MODELS, "DL": C.DL_MODELS, "ML": C.ML_MODELS}

# (information-richer design, comparison design, question it serves)
EFFECT_PAIRS = [(2, 1, "macro effect, W1 (descriptive)"), (3, 2, "gold effect, W1"),
                (4, 2, "time effect, no gold (Q1)"), (5, 3, "time effect, with gold (Q1)"),
                (5, 4, "content effect, W2 (Q2)"), (5, 2, "time and content combined (target tier)")]


def pair_name(a: int, b: int) -> str:
    return f"{a} vs {b}"


# ---------------------------------------------------------------------------------------------
# Losses of every main cell at one horizon
# ---------------------------------------------------------------------------------------------
class LossSet:
    """Squared return errors of all main cells at horizon h, on identical test dates."""

    def __init__(self, store: Store, h: int, include_placebo: bool = True):
        self.h = h
        keys = [(d, m) for d in C.MAIN_DESIGNS for m in C.ALL_MODELS]
        keys += [(d, C.STRUCTURAL) for d in C.STRUCT_DESIGNS]
        if include_placebo:
            keys += [(6, m) for m in C.ML_MODELS]
        self.keys = keys
        self.col = {k: i for i, k in enumerate(keys)}
        R, ref = [], None
        for d, m in keys:
            a = store.get(Cell("main", d, m, h))
            if ref is None:
                ref = a
            else:
                if not (np.array_equal(a["date_test"], ref["date_test"]) and np.allclose(a["y_test"], ref["y_test"])):
                    raise ValueError(f"test dates / targets differ between cells at h={h}: {d},{m}")
            R.append(a["r_hat_test"])
        self.y = ref["y_test"]
        self.dates = ref["date_test"]
        self.p0 = ref["p0_test"]
        self.pT = ref["pT_test"]
        self.R = np.column_stack(R)
        self.L = (self.y[:, None] - self.R) ** 2
        self.n = len(self.y)
        self.W = S.block_weights(self.n, S.block_len(h))
        self.Mb = self.W @ self.L                          # B x K bootstrap MSEs
        self.mse = self.L.mean(axis=0)

    def i(self, d: int, m: str) -> int:
        return self.col[(d, m)]

    def loss(self, d: int, m: str) -> np.ndarray:
        return self.L[:, self.col[(d, m)]]

    def pred(self, d: int, m: str) -> np.ndarray:
        return self.R[:, self.col[(d, m)]]

    def mat(self, d: int, models: list) -> np.ndarray:
        return self.L[:, [self.col[(d, m)] for m in models]]


def load_losssets(store: Store, horizons=None, log=print) -> dict:
    out = {}
    for h in (horizons or C.HORIZONS):
        out[h] = LossSet(store, h)
        log(f"  h={h:>2d}: {out[h].n} test dates, {len(out[h].keys)} cells, block length {S.block_len(h)}")
    return out


# ---------------------------------------------------------------------------------------------
# Main metrics and rankings
# ---------------------------------------------------------------------------------------------
def main_metrics(LS: dict) -> pd.DataFrame:
    rows = []
    for h, ls in LS.items():
        for (d, m), j in ls.col.items():
            pm = S.price_metrics(ls.p0, ls.pT, ls.R[:, j])
            rows.append({"design": d, "design_label": DESIGN_LABEL[d], "model": m, "model_label": C.MODEL_LABEL[m],
                         "family": C.FAMILY[m], "horizon": h, "mse_return": float(ls.mse[j]), **{k.lower(): v for k, v in pm.items()},
                         "n_test": ls.n, "independent_obs": round(ls.n / h, 1)})
    return pd.DataFrame(rows)


def rankings(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    base = metrics[(metrics.design.isin(C.MAIN_DESIGNS)) & (metrics.model != C.STRUCTURAL)]
    for (d, h), g in base.groupby(["design", "horizon"]):
        g = g.set_index("model")
        for view, models in VIEWS.items():
            sub = g.loc[models]
            r_mse, r_mae = S.ranks(sub["mse_return"]), S.ranks(sub["mae"])
            for m in models:
                rows.append({"design": d, "horizon": h, "view": view, "model": m, "family": C.FAMILY[m],
                             "mse_return": sub.loc[m, "mse_return"], "rank_mse_return": r_mse[m],
                             "mae_price": sub.loc[m, "mae"], "rank_mae_price": r_mae[m]})
    return pd.DataFrame(rows)


def ranking_summaries(rk: pd.DataFrame) -> dict:
    out = {}
    champ = (rk.loc[rk.groupby(["design", "horizon", "view"])["rank_mse_return"].idxmin()]
             [["design", "horizon", "view", "model", "mse_return"]].rename(columns={"model": "champion"}))
    out["champions"] = champ.reset_index(drop=True)
    avg = rk.groupby(["design", "view", "model", "family"], as_index=False)["rank_mse_return"].mean()
    out["average_rank"] = avg.rename(columns={"rank_mse_return": "mean_rank_over_horizons"})
    sp = []
    for (d, h, v), g in rk.groupby(["design", "horizon", "view"]):
        sp.append({"design": d, "horizon": h, "view": v, "spearman_rank_mse_vs_rank_mae": S.spearman(g["rank_mse_return"], g["rank_mae_price"])})
    out["spearman_mse_vs_mae"] = pd.DataFrame(sp)
    ag, share = [], []
    for d, g in rk.groupby("design"):
        pooled = g[g.view == "pooled"].groupby("model")["rank_mse_return"].mean()
        for fam in ("DL", "ML"):
            within = g[g.view == fam].groupby("model")["rank_mse_return"].mean()
            ag.append({"design": d, "family": fam, "spearman_pooled_vs_within_mean_rank": S.spearman(pooled.loc[within.index], within)})
    for (d, h), g in rk[rk.view == "pooled"].groupby(["design", "horizon"]):
        top = g.sort_values("rank_mse_return")
        share.append({"design": d, "horizon": h, "dl_in_top5": int((top.head(5)["family"] == "DL").sum()),
                      "dl_in_top10": int((top.head(10)["family"] == "DL").sum()),
                      "best_dl_pooled_rank": float(top[top.family == "DL"]["rank_mse_return"].min()),
                      "best_ml_pooled_rank": float(top[top.family == "ML"]["rank_mse_return"].min())})
    out["view_agreement"] = pd.DataFrame(ag)
    out["family_share_top"] = pd.DataFrame(share)
    ch = []
    for (h, v), g in rk[rk.design.isin([4, 5])].groupby(["horizon", "view"]):
        a = g[g.design == 4].set_index("model")["rank_mse_return"]
        b = g[g.design == 5].set_index("model")["rank_mse_return"].loc[a.index]
        for m in a.index:
            ch.append({"horizon": h, "view": v, "model": m, "rank_design4": a[m], "rank_design5": b[m],
                       "rank_improvement_4_to_5": a[m] - b[m], "spearman_rank4_vs_rank5": S.spearman(a, b)})
    out["rank_change_4_to_5"] = pd.DataFrame(ch)
    return out


# ---------------------------------------------------------------------------------------------
# MCS
# ---------------------------------------------------------------------------------------------
def mcs_tables(LS: dict, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MCS 90 % (Tmax) in every view of every design and horizon, plus the 22-model set (with Structural)
    for designs 3 and 5. Returns (membership table, size summary)."""
    rows, sizes = [], []
    for h, ls in LS.items():
        for d in C.MAIN_DESIGNS:
            views = dict(VIEWS)
            if d in C.STRUCT_DESIGNS:
                views["pooled+Structural"] = C.ALL_MODELS + [C.STRUCTURAL]
            for view, models in views.items():
                res = S.mcs_tmax(ls.mat(d, models), models, ls.W, C.MCS_ALPHA)
                for m in models:
                    rows.append({"design": d, "horizon": h, "view": view, "model": m,
                                 "in_mcs": m in res["members"], "mcs_p_value": res["pvalues"][m]})
                sizes.append({"design": d, "horizon": h, "view": view, "n_models": len(models),
                              "mcs_size": res["size"], "members": ";".join(res["members"])})
    return pd.DataFrame(rows), pd.DataFrame(sizes)


# ---------------------------------------------------------------------------------------------
# Time and content effects
# ---------------------------------------------------------------------------------------------
def effects_tables(LS: dict, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per pair, model and horizon: MSE ratio with 95 % interval, DM-HLN (one-sided: richer design better), BH per
    (pair, horizon) over the 21 models, Clark-West as supplementary check. Second table: one row per pair and horizon."""
    rows, summ = [], []
    for h, ls in LS.items():
        for a, b, label in EFFECT_PAIRS:
            recs = []
            for m in C.ALL_MODELS:
                la, lb = ls.loss(a, m), ls.loss(b, m)
                ia, ib = ls.i(a, m), ls.i(b, m)
                ratio = float(la.mean() / lb.mean())
                bs = ls.Mb[:, ia] / ls.Mb[:, ib]
                lo, hi = S.percentile_ci(bs)
                dm = S.dm_hln(la, lb, h)
                cw = S.clark_west(ls.y, ls.pred(b, m), ls.pred(a, m), h)
                recs.append({"pair": pair_name(a, b), "design_a": a, "design_b": b, "comparison": label, "horizon": h,
                             "model": m, "family": C.FAMILY[m], "mse_a": float(la.mean()), "mse_b": float(lb.mean()),
                             "mse_ratio": ratio, "ratio_ci_low": lo, "ratio_ci_high": hi, "dm_hln_stat": dm["stat"],
                             "dm_hln_p": dm["p"], "clark_west_stat": cw["stat"], "clark_west_p": cw["p"],
                             "n_test": ls.n, "independent_obs": round(ls.n / h, 1)})
            df = pd.DataFrame(recs)
            rej, q = S.bh(df["dm_hln_p"].to_numpy(), C.BH_Q)
            df["dm_bh_q"], df["dm_bh_reject"] = q, rej
            rej_cw, q_cw = S.bh(df["clark_west_p"].to_numpy(), C.BH_Q)
            df["cw_bh_q"], df["cw_bh_reject"] = q_cw, rej_cw
            rows.append(df)
            L_a = ls.mat(a, C.ALL_MODELS)
            L_b = ls.mat(b, C.ALL_MODELS)
            med = S.median_ratio_with_ci(L_a, L_b, ls.W)
            summ.append({"pair": pair_name(a, b), "design_a": a, "design_b": b, "comparison": label, "horizon": h,
                         "median_mse_ratio": med["median_ratio"], "median_ci_low": med["lo"], "median_ci_high": med["hi"],
                         "models_ratio_below_1": int((df["mse_ratio"] < 1).sum()),
                         "models_pass_bh": int(df["dm_bh_reject"].sum()),
                         "models_clark_west_pass_bh": int(df["cw_bh_reject"].sum()),
                         "n_models": len(df), "n_test": ls.n, "independent_obs": round(ls.n / h, 1),
                         "median_ratio_dl": float(np.median(df[df.family == "DL"]["mse_ratio"])),
                         "median_ratio_ml": float(np.median(df[df.family == "ML"]["mse_ratio"]))})
    eff = pd.concat(rows, ignore_index=True)
    # BH over all horizons of one pair (stricter supplementary family: 21 x number of horizons)
    eff["dm_bh_reject_all_horizons"] = False
    for pair, idx in eff.groupby("pair").groups.items():
        rej, _ = S.bh(eff.loc[idx, "dm_hln_p"].to_numpy(), C.BH_Q)
        eff.loc[idx, "dm_bh_reject_all_horizons"] = rej
    return eff, pd.DataFrame(summ)


# ---------------------------------------------------------------------------------------------
# Variance shares
# ---------------------------------------------------------------------------------------------
def variance_shares(LS: dict) -> pd.DataFrame:
    rows = []
    for h in C.DECISION_H["model"]:
        if h not in LS:
            continue
        ls = LS[h]
        L = np.column_stack([ls.loss(d, m) for d in C.MAIN_DESIGNS for m in C.ALL_MODELS])
        res = S.anova_shares_ci(L, len(C.MAIN_DESIGNS), len(C.ALL_MODELS), ls.W)
        for k, v in res.items():
            rows.append({"horizon": h, "source": {"design": "design (time and content)", "model": "model",
                                                 "residual": "remainder (design x model + noise)"}[k],
                         "share": v["share"], "ci_low": v["lo"], "ci_high": v["hi"], "n_cells": L.shape[1],
                         "independent_obs": round(ls.n / h, 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Placebo
# ---------------------------------------------------------------------------------------------
def placebo_table(LS: dict) -> pd.DataFrame:
    h = 1
    if h not in LS:
        return pd.DataFrame()
    ls = LS[h]
    rows = []
    for m in C.ML_MODELS:
        i6, i4, i5 = ls.i(6, m), ls.i(4, m), ls.i(5, m)
        r64 = ls.Mb[:, i6] / ls.Mb[:, i4]
        lo, hi = S.percentile_ci(r64)
        rows.append({"model": m, "mse_design6": float(ls.mse[i6]), "mse_design4": float(ls.mse[i4]),
                     "mse_design5": float(ls.mse[i5]), "ratio_6_vs_4": float(ls.mse[i6] / ls.mse[i4]),
                     "ratio_ci_low": lo, "ratio_ci_high": hi, "ratio_6_vs_5": float(ls.mse[i6] / ls.mse[i5])})
    df = pd.DataFrame(rows)
    L6, L4 = ls.mat(6, C.ML_MODELS), ls.mat(4, C.ML_MODELS)
    L5 = ls.mat(5, C.ML_MODELS)
    med = S.median_ratio_with_ci(L6, L4, ls.W)
    med65 = S.median_ratio_with_ci(L6, L5, ls.W)
    if med["hi"] < 1:
        verdict = "FAIL: stale gold improves the forecast; check the time alignment before reading other results"
    elif med["lo"] > 1:
        verdict = "PASS: stale gold does not help (it adds feature cost: the whole interval is above 1)"
    else:
        verdict = "PASS: the upper bound of the interval is not below 1 (stale gold does not improve the forecast)"
    summ = pd.DataFrame([{"model": "MEDIAN OF 10 ML", "mse_design6": np.nan, "mse_design4": np.nan, "mse_design5": np.nan,
                          "ratio_6_vs_4": med["median_ratio"], "ratio_ci_low": med["lo"], "ratio_ci_high": med["hi"],
                          "ratio_6_vs_5": med65["median_ratio"]}])
    out = pd.concat([df, summ], ignore_index=True)
    out["verdict"] = ""
    out.loc[out.index[-1], "verdict"] = verdict
    return out


# ---------------------------------------------------------------------------------------------
# Structural formula against the complex models (designs 3 and 5)
# ---------------------------------------------------------------------------------------------
def structural_table(LS: dict) -> pd.DataFrame:
    rows = []
    for h, ls in LS.items():
        for d in C.STRUCT_DESIGNS:
            names = C.ALL_MODELS + [C.STRUCTURAL]
            mse = pd.Series({m: ls.mse[ls.i(d, m)] for m in names})
            best_all = mse.drop(C.STRUCTURAL).idxmin()
            best_dl = mse[C.DL_MODELS].idxmin()
            best_ml = mse[C.ML_MODELS].idxmin()
            res = S.mcs_tmax(ls.mat(d, names), names, ls.W, C.MCS_ALPHA)
            js, jb = ls.i(d, C.STRUCTURAL), ls.i(d, best_all)
            diff_b = ls.Mb[:, js] - ls.Mb[:, jb]
            ratio_b = ls.Mb[:, js] / ls.Mb[:, jb]
            dlo, dhi = S.percentile_ci(diff_b)
            rlo, rhi = S.percentile_ci(ratio_b)
            dm = S.dm_hln(ls.loss(d, best_all), ls.loss(d, C.STRUCTURAL), h)   # H1: the best model beats Structural
            rows.append({"design": d, "horizon": h, "mse_structural": float(mse[C.STRUCTURAL]),
                         "best_model": best_all, "mse_best_model": float(mse[best_all]),
                         "best_dl": best_dl, "mse_best_dl": float(mse[best_dl]),
                         "best_ml": best_ml, "mse_best_ml": float(mse[best_ml]),
                         "structural_rank_of_22": float(mse.rank().loc[C.STRUCTURAL]),
                         "mse_difference_vs_best": float(mse[C.STRUCTURAL] - mse[best_all]),
                         "difference_ci_low": dlo, "difference_ci_high": dhi,
                         "ratio_vs_best": float(mse[C.STRUCTURAL] / mse[best_all]), "ratio_ci_low": rlo, "ratio_ci_high": rhi,
                         "dm_hln_p_best_beats_structural": dm["p"],
                         "structural_in_mcs90": C.STRUCTURAL in res["members"], "structural_mcs_p": res["pvalues"][C.STRUCTURAL],
                         "mcs_size_of_22": res["size"], "independent_obs": round(ls.n / h, 1)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------------------------
def decisions(summ: pd.DataFrame, struct: pd.DataFrame, placebo: pd.DataFrame, n_models: int = len(C.ALL_MODELS)) -> dict:
    """The three questions with the locked rules (h = 1 for questions 1 and 2; h = 1 and 5 for question 3)."""
    def row(a, b, h=1):
        r = summ[(summ.design_a == a) & (summ.design_b == b) & (summ.horizon == h)]
        if r.empty:
            raise KeyError(f"summary row {a} vs {b} at h={h} is missing")
        return r.iloc[0]

    out = {"locked_rules": {"Q1": "4 vs 2 and 5 vs 3: median MSE ratio < %.2f at h=1 and >= %d of %d models pass BH"
                                  % (C.RQ_TIME_MEDIAN, C.RQ_MIN_MODELS, n_models),
                            "Q2": "5 vs 4: median MSE ratio < %.2f at h=1 and >= %d of %d models pass BH; W1 part: "
                                  "(1 - median 3 vs 2) < half of (1 - median 5 vs 4)" % (C.RQ_CONTENT_MEDIAN, C.RQ_MIN_MODELS, n_models),
                            "Q3": "Structural in the 90%% MCS of design 5 at h=1 and h=5 and the MCS has <= %d of 22 models "
                                  "(more -> unanswered)" % C.RQ3_MCS_MAX}}
    q1 = {}
    for a, b in ((4, 2), (5, 3)):
        r = row(a, b)
        q1[pair_name(a, b)] = {"median_ratio": float(r.median_mse_ratio), "ci": [float(r.median_ci_low), float(r.median_ci_high)],
                               "models_pass_bh": int(r.models_pass_bh),
                               "passes": bool(r.median_mse_ratio < C.RQ_TIME_MEDIAN and r.models_pass_bh >= C.RQ_MIN_MODELS)}
    out["Q1_time"] = {"pairs": q1, "supported": all(v["passes"] for v in q1.values())}
    r54, r32 = row(5, 4), row(3, 2)
    main_ok = bool(r54.median_mse_ratio < C.RQ_CONTENT_MEDIAN and r54.models_pass_bh >= C.RQ_MIN_MODELS)
    gain54, gain32 = 1.0 - float(r54.median_mse_ratio), 1.0 - float(r32.median_mse_ratio)
    w1_ok = bool(gain32 < 0.5 * gain54) if gain54 > 0 else None
    out["Q2_content"] = {"5 vs 4": {"median_ratio": float(r54.median_mse_ratio),
                                    "ci": [float(r54.median_ci_low), float(r54.median_ci_high)],
                                    "models_pass_bh": int(r54.models_pass_bh), "passes": main_ok},
                         "3 vs 2": {"median_ratio": float(r32.median_mse_ratio),
                                    "ci": [float(r32.median_ci_low), float(r32.median_ci_high)],
                                    "models_pass_bh": int(r32.models_pass_bh)},
                         "gain_5v4": gain54, "gain_3v2": gain32,
                         "w1_part_supported": w1_ok if main_ok else None,
                         "w1_part_note": ("not evaluated: main effect not supported" if not main_ok else
                                          ("not evaluable: no gain at W2" if w1_ok is None else "evaluated")),
                         "supported": main_ok}
    q3 = {}
    for h in C.RQ3_H:
        r = struct[(struct.design == 5) & (struct.horizon == h)]
        if r.empty:
            q3[f"h={h}"] = None
            continue
        r = r.iloc[0]
        q3[f"h={h}"] = {"structural_in_mcs": bool(r.structural_in_mcs90), "mcs_size": int(r.mcs_size_of_22),
                        "mcs_p": float(r.structural_mcs_p), "ratio_vs_best": float(r.ratio_vs_best),
                        "ratio_ci": [float(r.ratio_ci_low), float(r.ratio_ci_high)]}
    if any(v is None for v in q3.values()):
        verdict = "not evaluated (horizon missing)"
    elif not all(v["structural_in_mcs"] for v in q3.values()):
        verdict = "not supported (Structural is excluded from the 90% MCS at a horizon: some model is shown to be better)"
    elif any(v["mcs_size"] > C.RQ3_MCS_MAX for v in q3.values()):
        verdict = "unanswered (Structural is inside an MCS that is too large to separate the models)"
    else:
        verdict = "supported (Structural is inside a small MCS at both horizons: not shown to be worse)"
    out["Q3_model"] = {"design5": q3, "verdict": verdict, "supported": verdict.startswith("supported"),
                       "rule_applied": "supported = inside the MCS at h=1 and h=5 and each MCS has <= %d of 22 models; "
                                       "unanswered = inside, but an MCS has more than %d models; not supported = excluded "
                                       "at either horizon" % (C.RQ3_MCS_MAX, C.RQ3_MCS_MAX)}
    pl = placebo[placebo.model == "MEDIAN OF 10 ML"] if len(placebo) else placebo
    if len(pl):
        p = pl.iloc[0]
        out["placebo"] = {"median_ratio_6_vs_4": float(p.ratio_6_vs_4), "ci": [float(p.ratio_ci_low), float(p.ratio_ci_high)],
                          "passes": bool(p.ratio_ci_high >= 1.0), "verdict": p.verdict}
    return out


def decision_table(dec: dict) -> pd.DataFrame:
    rows = []
    q1 = dec["Q1_time"]
    for pair, v in q1["pairs"].items():
        rows.append({"question": "Q1 time", "item": pair, "median_ratio": v["median_ratio"], "models_pass_bh": v["models_pass_bh"],
                     "result": "pass" if v["passes"] else "fail"})
    rows.append({"question": "Q1 time", "item": "overall", "median_ratio": np.nan, "models_pass_bh": np.nan,
                 "result": "supported" if q1["supported"] else "not supported"})
    q2 = dec["Q2_content"]
    rows.append({"question": "Q2 content", "item": "5 vs 4", "median_ratio": q2["5 vs 4"]["median_ratio"],
                 "models_pass_bh": q2["5 vs 4"]["models_pass_bh"], "result": "pass" if q2["5 vs 4"]["passes"] else "fail"})
    rows.append({"question": "Q2 content", "item": "3 vs 2 (W1 comparison)", "median_ratio": q2["3 vs 2"]["median_ratio"],
                 "models_pass_bh": q2["3 vs 2"]["models_pass_bh"],
                 "result": {True: "supported", False: "not supported", None: q2["w1_part_note"]}[q2["w1_part_supported"]]})
    rows.append({"question": "Q2 content", "item": "overall", "median_ratio": np.nan, "models_pass_bh": np.nan,
                 "result": "supported" if q2["supported"] else "not supported"})
    q3 = dec["Q3_model"]
    for hk, v in q3["design5"].items():
        if v:
            rows.append({"question": "Q3 model", "item": f"Structural in MCS ({hk}; MCS size {v['mcs_size']} of 22; MSE ratio to the best model {v['ratio_vs_best']:.3f})",
                         "median_ratio": np.nan, "models_pass_bh": np.nan,
                         "result": "in MCS" if v["structural_in_mcs"] else "excluded"})
    rows.append({"question": "Q3 model", "item": "overall", "median_ratio": np.nan, "models_pass_bh": np.nan, "result": q3["verdict"]})
    if "placebo" in dec:
        rows.append({"question": "Placebo", "item": "6 vs 4, median of 10 ML, h=1", "median_ratio": dec["placebo"]["median_ratio_6_vs_4"],
                     "models_pass_bh": np.nan, "result": dec["placebo"]["verdict"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------
def save_table(df: pd.DataFrame, name: str, log=print) -> str:
    path = os.path.join(C.OUT_DIR, "tables", name)
    ensure_dir(os.path.dirname(path))
    df.to_csv(path, index=False, encoding="utf-8")
    return path


def run_main_analysis(store: Store, horizons=None, log=print) -> dict:
    """Everything in the main-result part of the plan. Writes outputs/tables/*.csv and decisions.json."""
    log("loading predictions ...")
    LS = load_losssets(store, horizons, log)
    res = {"LS": LS}
    log("main metrics, rankings ...")
    res["metrics"] = main_metrics(LS)
    res["rankings"] = rankings(res["metrics"])
    res.update(ranking_summaries(res["rankings"]))
    log("MCS ...")
    res["mcs"], res["mcs_sizes"] = mcs_tables(LS)
    log("time and content effects (DM-HLN, BH, Clark-West, bootstrap intervals) ...")
    res["effects"], res["effects_summary"] = effects_tables(LS)
    log("variance shares, placebo, Structural ...")
    res["variance_shares"] = variance_shares(LS)
    res["placebo"] = placebo_table(LS)
    res["structural"] = structural_table(LS)
    res["decisions"] = decisions(res["effects_summary"], res["structural"], res["placebo"])
    res["decision_table"] = decision_table(res["decisions"])
    names = {"metrics": "table_main_metrics.csv", "rankings": "table_rankings.csv", "champions": "table_champions.csv",
             "average_rank": "table_average_rank.csv", "spearman_mse_vs_mae": "table_spearman_mse_vs_mae.csv",
             "view_agreement": "table_view_agreement.csv", "family_share_top": "table_family_share_top.csv",
             "rank_change_4_to_5": "table_rank_change_4_to_5.csv", "mcs": "table_mcs_membership.csv",
             "mcs_sizes": "table_mcs_sizes.csv", "effects": "table_effects_by_model.csv",
             "effects_summary": "table_effects_summary.csv", "variance_shares": "table_variance_shares.csv",
             "placebo": "table_placebo.csv", "structural": "table_structural_vs_models.csv",
             "decision_table": "table_decisions.csv"}
    for k, fn in names.items():
        save_table(res[k], fn)
    write_json(os.path.join(C.OUT_DIR, "tables", "decisions.json"), {**res["decisions"], "created": now_iso(),
                                                                     "protocol": C.PROTOCOL, "config_hash": C.CONFIG_HASH})
    log(f"tables written to {os.path.join(C.OUT_DIR, 'tables')}")
    return res
