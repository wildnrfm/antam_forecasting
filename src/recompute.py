"""Independent recomputation of the main tables from the raw stored predictions.

Nothing here calls analysis.py or the statistics functions of stats.py. Losses, ratios, intervals, the
Diebold-Mariano-HLN test, Benjamini-Hochberg, the model confidence set, the rankings and the variance shares are written
again with separate loops and compared with the tables the analysis wrote. Only the bootstrap weight matrix is shared
(stats.block_weights), because the intervals and the confidence sets must use the same resamples. Every difference must
be zero (relative tolerance 1e-9); any other result is a bug in one of the two implementations.
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import config as C
from . import runner
from .stats import block_len, block_weights          # shared resamples only
from .analysis import EFFECT_PAIRS

TOL = 1e-9


def _raw(design: int, model: str, h: int) -> dict:
    cell = runner.Cell("main", design, model, h)
    with np.load(runner.cell_npz_path(cell)) as z:
        return {k: z[k] for k in ("y_test", "r_hat_test", "p0_test", "pT_test", "date_test")}


class Raw:
    """Raw predictions of every main cell at one horizon, read straight from the .npz files."""

    def __init__(self, h: int):
        self.h = h
        keys = [(d, m) for d in C.MAIN_DESIGNS for m in C.ALL_MODELS] + [(d, C.STRUCTURAL) for d in C.STRUCT_DESIGNS]
        keys += [(6, m) for m in C.ML_MODELS]
        self.data = {k: _raw(k[0], k[1], h) for k in keys}
        first = self.data[keys[0]]
        for k, v in self.data.items():
            assert np.array_equal(v["date_test"], first["date_test"]), f"test dates differ in {k}"
            assert np.allclose(v["y_test"], first["y_test"], rtol=0, atol=0), f"targets differ in {k}"
        self.n = len(first["y_test"])
        self.W = block_weights(self.n, block_len(h))

    def err2(self, d, m):
        v = self.data[(d, m)]
        return (v["y_test"] - v["r_hat_test"]) ** 2


# ---------------------------------------------------------------------------------------------
# Re-implementations
# ---------------------------------------------------------------------------------------------
def dm_hln_again(la: np.ndarray, lb: np.ndarray, h: int):
    d = la - lb
    T = d.size
    dbar = sum(d) / T
    dc = d - dbar
    gamma = [sum(dc[k] * dc[k - lag] for k in range(lag, T)) / T for lag in range(h)]
    var = gamma[0] + 2.0 * sum(gamma[1:])
    if var <= 0:                                                    # Bartlett fallback, same rule as the locked plan
        var = gamma[0] + 2.0 * sum((1.0 - lag / h) * gamma[lag] for lag in range(1, h))
    if not var > 0:
        return float("nan"), float("nan")
    dm = dbar / math.sqrt(var / T)
    stat = dm * math.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return stat, float(sps.t.cdf(stat, T - 1))


def cw_again(y, small, large, h: int):
    f = (y - small) ** 2 - (y - large) ** 2 + (small - large) ** 2
    T = f.size
    fbar = f.sum() / T
    fc = f - fbar
    gamma = [sum(fc[k] * fc[k - lag] for k in range(lag, T)) / T for lag in range(h)]
    var = gamma[0] + 2.0 * sum(gamma[1:])
    if var <= 0:
        var = gamma[0] + 2.0 * sum((1.0 - lag / h) * gamma[lag] for lag in range(1, h))
    if not var > 0:
        return float("nan"), float("nan")
    stat = fbar / math.sqrt(var / T)
    return stat, float(1.0 - sps.norm.cdf(stat))


def bh_again(pvals, q: float):
    """Step-up from the largest p-value downwards (different loop than the library version)."""
    p = [1.0 if not math.isfinite(x) else float(x) for x in pvals]
    m = len(p)
    order = sorted(range(m), key=lambda i: (p[i], i))
    adj = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        running = min(running, p[i] * m / rank)
        adj[i] = min(running, 1.0)
    cutoff = 0
    for rank in range(1, m + 1):
        if p[order[rank - 1]] <= q * rank / m:
            cutoff = rank
    rej = [False] * m
    for rank in range(1, cutoff + 1):
        rej[order[rank - 1]] = True
    return rej, adj


def mcs_again(L: np.ndarray, names: list, W: np.ndarray, alpha: float):
    n, m = L.shape
    means = [float(L[:, j].mean()) for j in range(m)]
    boot = W @ L
    alive = list(range(m))
    running = 0.0
    pval = {}
    while True:
        k = len(alive)
        if k == 1:
            pval[alive[0]] = 1.0
            break
        avg = sum(means[j] for j in alive) / k
        dev = np.array([means[j] - avg for j in alive])
        bavg = boot[:, alive].mean(axis=1)
        bdev = np.stack([boot[:, j] - bavg for j in alive], axis=1)
        sd = bdev.std(axis=0, ddof=1)
        sd = np.where(sd < 1e-300, 1e-300, sd)
        t_obs = dev / sd
        t_max = float(t_obs.max())
        t_boot = ((bdev - dev) / sd).max(axis=1)
        p = float((t_boot >= t_max).mean())
        running = max(running, p)
        if p < alpha:
            worst = alive[int(np.argmax(t_obs))]
            pval[worst] = running
            alive.remove(worst)
        else:
            for j in alive:
                pval[j] = running
            break
    return [names[j] for j in alive], {names[j]: pval[j] for j in range(m)}


def rank_again(values: list) -> list:
    """Average ranks, 1 = smallest."""
    idx = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and values[idx[j + 1]] == values[idx[i]]:
            j += 1
        for k in range(i, j + 1):
            out[idx[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return out


# ---------------------------------------------------------------------------------------------
# Comparison with the written tables
# ---------------------------------------------------------------------------------------------
def _row(table, quantity, a, b) -> dict:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.where(both_nan, 0.0, np.abs(a - b))
    scale = np.maximum(np.abs(b), 1e-300)
    rel = np.where(both_nan, 0.0, diff / scale)
    ok = bool(np.all((rel <= TOL) | (diff <= 1e-14)))
    return {"table": table, "quantity": quantity, "n_compared": int(a.size), "max_abs_diff": float(diff.max()) if a.size else 0.0,
            "max_rel_diff": float(rel.max()) if a.size else 0.0, "passed": ok}


def _row_exact(table, quantity, a, b) -> dict:
    a, b = np.asarray(a), np.asarray(b)
    bad = int((a != b).sum())
    return {"table": table, "quantity": quantity, "n_compared": int(a.size), "max_abs_diff": float(bad), "max_rel_diff": float(bad),
            "passed": bad == 0}


def recompute_and_compare(horizons=None, log=print) -> pd.DataFrame:
    tdir = os.path.join(C.OUT_DIR, "tables")
    hs = horizons or C.HORIZONS
    out = []
    raw = {h: Raw(h) for h in hs}
    # --- (1) metrics -----------------------------------------------------------------------
    T = pd.read_csv(os.path.join(tdir, "table_main_metrics.csv"))
    mine = {k: [] for k in ("mse_return", "mae", "rmse", "smape", "mape")}
    for r in T.itertuples():
        v = raw[r.horizon].data[(r.design, r.model)]
        pred = v["p0_test"] * (1.0 + v["r_hat_test"])
        e = v["pT_test"] - pred
        mine["mse_return"].append(sum((v["y_test"] - v["r_hat_test"]) ** 2) / len(e))
        mine["mae"].append(sum(abs(e)) / len(e))
        mine["rmse"].append(math.sqrt(sum(e * e) / len(e)))
        mine["smape"].append(100.0 * sum(2.0 * abs(e) / (abs(v["pT_test"]) + abs(pred))) / len(e))
        mine["mape"].append(100.0 * sum(abs(e) / abs(v["pT_test"])) / len(e))
    for k, v in mine.items():
        out.append(_row("table_main_metrics", k, v, T[k]))
    # --- (2) effects by model --------------------------------------------------------------
    E = pd.read_csv(os.path.join(tdir, "table_effects_by_model.csv"))
    rows = []
    for (pair, h), g in E.groupby(["pair", "horizon"], sort=False):
        a, b = int(g["design_a"].iloc[0]), int(g["design_b"].iloc[0])
        R = raw[h]
        recs = []
        for m in g["model"]:
            la, lb = R.err2(a, m), R.err2(b, m)
            ratio = float(la.mean() / lb.mean())
            bs = (R.W @ la) / (R.W @ lb)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            dm, pdm = dm_hln_again(la, lb, h)
            cw, pcw = cw_again(R.data[(a, m)]["y_test"], R.data[(b, m)]["r_hat_test"], R.data[(a, m)]["r_hat_test"], h)
            recs.append([ratio, lo, hi, dm, pdm, cw, pcw])
        recs = np.array(recs)
        rej, q = bh_again(recs[:, 4], C.BH_Q)
        rej_cw, q_cw = bh_again(recs[:, 6], C.BH_Q)
        rows.append(pd.DataFrame({"idx": g.index, "ratio": recs[:, 0], "lo": recs[:, 1], "hi": recs[:, 2], "dm": recs[:, 3],
                                  "pdm": recs[:, 4], "cw": recs[:, 5], "pcw": recs[:, 6], "bh": rej, "bhq": q,
                                  "cwbh": rej_cw, "cwq": q_cw}).set_index("idx"))
    M = pd.concat(rows).loc[E.index]
    for mine_k, col in (("ratio", "mse_ratio"), ("lo", "ratio_ci_low"), ("hi", "ratio_ci_high"), ("dm", "dm_hln_stat"),
                        ("pdm", "dm_hln_p"), ("cw", "clark_west_stat"), ("pcw", "clark_west_p"), ("bhq", "dm_bh_q"),
                        ("cwq", "cw_bh_q")):
        out.append(_row("table_effects_by_model", col, M[mine_k], E[col]))
    out.append(_row_exact("table_effects_by_model", "dm_bh_reject", M["bh"].astype(bool), E["dm_bh_reject"].astype(bool)))
    out.append(_row_exact("table_effects_by_model", "cw_bh_reject", M["cwbh"].astype(bool), E["cw_bh_reject"].astype(bool)))
    # --- (3) effects summary: medians of the 21 ratios and their bootstrap interval ---------
    Sm = pd.read_csv(os.path.join(tdir, "table_effects_summary.csv"))
    med, lo, hi, nb, nr = [], [], [], [], []
    for r in Sm.itertuples():
        R = raw[r.horizon]
        La = np.column_stack([R.err2(r.design_a, m) for m in C.ALL_MODELS])
        Lb = np.column_stack([R.err2(r.design_b, m) for m in C.ALL_MODELS])
        med.append(float(np.median(La.mean(axis=0) / Lb.mean(axis=0))))
        bsm = np.median((R.W @ La) / (R.W @ Lb), axis=1)
        a_, b_ = np.percentile(bsm, [2.5, 97.5])
        lo.append(a_)
        hi.append(b_)
        sub = E[(E.pair == r.pair) & (E.horizon == r.horizon)]
        nb.append(int(sub["dm_bh_reject"].sum()))
        nr.append(int((sub["mse_ratio"] < 1).sum()))
    out.append(_row("table_effects_summary", "median_mse_ratio", med, Sm["median_mse_ratio"]))
    out.append(_row("table_effects_summary", "median_ci_low", lo, Sm["median_ci_low"]))
    out.append(_row("table_effects_summary", "median_ci_high", hi, Sm["median_ci_high"]))
    out.append(_row_exact("table_effects_summary", "models_pass_bh", nb, Sm["models_pass_bh"]))
    out.append(_row_exact("table_effects_summary", "models_ratio_below_1", nr, Sm["models_ratio_below_1"]))
    # --- (4) model confidence sets ---------------------------------------------------------
    Mm = pd.read_csv(os.path.join(tdir, "table_mcs_membership.csv"))
    views = {"pooled": C.ALL_MODELS, "DL": C.DL_MODELS, "ML": C.ML_MODELS, "pooled+Structural": C.ALL_MODELS + [C.STRUCTURAL]}
    in_mine, p_mine, in_tab, p_tab = [], [], [], []
    for (d, h, view), g in Mm.groupby(["design", "horizon", "view"], sort=False):
        names = views[view]
        R = raw[h]
        L = np.column_stack([R.err2(d, m) for m in names])
        members, pv = mcs_again(L, names, R.W, C.MCS_ALPHA)
        gi = g.set_index("model")
        for m in names:
            in_mine.append(m in members)
            p_mine.append(pv[m])
            in_tab.append(bool(gi.loc[m, "in_mcs"]))
            p_tab.append(float(gi.loc[m, "mcs_p_value"]))
    out.append(_row_exact("table_mcs_membership", "in_mcs", in_mine, in_tab))
    out.append(_row("table_mcs_membership", "mcs_p_value", p_mine, p_tab))
    # --- (5) rankings by MSE of the return -------------------------------------------------
    Rk = pd.read_csv(os.path.join(tdir, "table_rankings.csv"))
    mine_rank, tab_rank = [], []
    for (d, h, view), g in Rk.groupby(["design", "horizon", "view"], sort=False):
        vals = [float(raw[h].err2(d, m).mean()) for m in g["model"]]
        mine_rank += rank_again(vals)
        tab_rank += list(g["rank_mse_return"])
    out.append(_row("table_rankings", "rank_mse_return", mine_rank, tab_rank))
    # --- (6) variance shares (two-way ANOVA without interaction on log MSE) ----------------
    V = pd.read_csv(os.path.join(tdir, "table_variance_shares.csv"))
    label = {"design": "design (time and content)", "model": "model", "residual": "remainder (design x model + noise)"}

    def shares_of(Y):
        a, b = len(Y), len(Y[0])
        grand = sum(sum(r) for r in Y) / (a * b)
        ss_d = b * sum((sum(Y[i]) / b - grand) ** 2 for i in range(a))
        ss_m = a * sum((sum(Y[i][j] for i in range(a)) / a - grand) ** 2 for j in range(b))
        ss_t = sum((Y[i][j] - grand) ** 2 for i in range(a) for j in range(b))
        return {"design": ss_d / ss_t, "model": ss_m / ss_t, "residual": 1.0 - (ss_d + ss_m) / ss_t}

    sh_mine, sh_tab, lo_mine, lo_tab, hi_mine, hi_tab = [], [], [], [], [], []
    for h, g in V.groupby("horizon"):
        R = raw[h]
        a, b = len(C.MAIN_DESIGNS), len(C.ALL_MODELS)
        L = np.column_stack([R.err2(d, m) for d in C.MAIN_DESIGNS for m in C.ALL_MODELS])
        Y = [[math.log(float(L[:, i * b + j].mean())) for j in range(b)] for i in range(a)]
        point = shares_of(Y)
        Mb = np.log(R.W @ L)
        boots = {"design": [], "model": [], "residual": []}
        for t in range(Mb.shape[0]):
            s_t = shares_of([[float(Mb[t, i * b + j]) for j in range(b)] for i in range(a)])
            for k in boots:
                boots[k].append(s_t[k])
        for r in g.itertuples():
            key = [k for k, v in label.items() if v == r.source][0]
            sh_mine.append(point[key])
            sh_tab.append(r.share)
            lo_mine.append(float(np.percentile(boots[key], 2.5)))
            hi_mine.append(float(np.percentile(boots[key], 97.5)))
            lo_tab.append(r.ci_low)
            hi_tab.append(r.ci_high)
    out.append(_row("table_variance_shares", "share", sh_mine, sh_tab))
    out.append(_row("table_variance_shares", "ci_low", lo_mine, lo_tab))
    out.append(_row("table_variance_shares", "ci_high", hi_mine, hi_tab))
    # --- (7) placebo: design 6 against design 4 (10 ML models, h = 1) ----------------------
    if 1 in raw:
        R = raw[1]
        Pt = pd.read_csv(os.path.join(tdir, "table_placebo.csv"))
        Pm = Pt[Pt["model"] != "MEDIAN OF 10 ML"]
        r64, lo64, hi64, r65 = [], [], [], []
        for m in Pm["model"]:
            l6, l4, l5 = R.err2(6, m), R.err2(4, m), R.err2(5, m)
            bs = (R.W @ l6) / (R.W @ l4)
            r64.append(float(l6.mean() / l4.mean()))
            r65.append(float(l6.mean() / l5.mean()))
            lo64.append(float(np.percentile(bs, 2.5)))
            hi64.append(float(np.percentile(bs, 97.5)))
        out.append(_row("table_placebo", "ratio_6_vs_4", r64, Pm["ratio_6_vs_4"]))
        out.append(_row("table_placebo", "ratio_ci_low", lo64, Pm["ratio_ci_low"]))
        out.append(_row("table_placebo", "ratio_ci_high", hi64, Pm["ratio_ci_high"]))
        out.append(_row("table_placebo", "ratio_6_vs_5", r65, Pm["ratio_6_vs_5"]))
        L6 = np.column_stack([R.err2(6, m) for m in C.ML_MODELS])
        L4 = np.column_stack([R.err2(4, m) for m in C.ML_MODELS])
        L5 = np.column_stack([R.err2(5, m) for m in C.ML_MODELS])
        med = float(np.median(L6.mean(axis=0) / L4.mean(axis=0)))
        bm = np.median((R.W @ L6) / (R.W @ L4), axis=1)
        med65 = float(np.median(L6.mean(axis=0) / L5.mean(axis=0)))
        row = Pt[Pt["model"] == "MEDIAN OF 10 ML"].iloc[0]
        out.append(_row("table_placebo", "median_ratio_6_vs_4", [med], [row["ratio_6_vs_4"]]))
        out.append(_row("table_placebo", "median_ci_low", [float(np.percentile(bm, 2.5))], [row["ratio_ci_low"]]))
        out.append(_row("table_placebo", "median_ci_high", [float(np.percentile(bm, 97.5))], [row["ratio_ci_high"]]))
        out.append(_row("table_placebo", "median_ratio_6_vs_5", [med65], [row["ratio_6_vs_5"]]))
    # --- (8) Structural formula against the 21 models (designs 3 and 5) --------------------
    St = pd.read_csv(os.path.join(tdir, "table_structural_vs_models.csv"))
    cols = {k: [] for k in ("mse_structural", "mse_best_model", "structural_rank_of_22", "ratio_vs_best", "ratio_ci_low",
                            "ratio_ci_high", "difference_ci_low", "difference_ci_high", "dm_hln_p_best_beats_structural",
                            "structural_mcs_p", "mcs_size_of_22")}
    inmcs = []
    for r in St.itertuples():
        R = raw[r.horizon]
        names = C.ALL_MODELS + [C.STRUCTURAL]
        L = np.column_stack([R.err2(r.design, m) for m in names])
        mse = L.mean(axis=0)
        jb = int(np.argmin(mse[:-1]))
        js = len(names) - 1
        Mb = R.W @ L
        cols["mse_structural"].append(float(mse[js]))
        cols["mse_best_model"].append(float(mse[jb]))
        cols["structural_rank_of_22"].append(rank_again(list(mse))[js])
        cols["ratio_vs_best"].append(float(mse[js] / mse[jb]))
        rb = Mb[:, js] / Mb[:, jb]
        db = Mb[:, js] - Mb[:, jb]
        cols["ratio_ci_low"].append(float(np.percentile(rb, 2.5)))
        cols["ratio_ci_high"].append(float(np.percentile(rb, 97.5)))
        cols["difference_ci_low"].append(float(np.percentile(db, 2.5)))
        cols["difference_ci_high"].append(float(np.percentile(db, 97.5)))
        cols["dm_hln_p_best_beats_structural"].append(dm_hln_again(L[:, jb], L[:, js], r.horizon)[1])
        members, pv = mcs_again(L, names, R.W, C.MCS_ALPHA)
        cols["structural_mcs_p"].append(pv[C.STRUCTURAL])
        cols["mcs_size_of_22"].append(len(members))
        inmcs.append(C.STRUCTURAL in members)
    for k, v in cols.items():
        out.append(_row("table_structural_vs_models", k, v, St[k]))
    out.append(_row_exact("table_structural_vs_models", "structural_in_mcs90", inmcs, St["structural_in_mcs90"].astype(bool)))
    df = pd.DataFrame(out)
    log(f"recomputation: {len(df)} comparisons, {int((~df['passed']).sum())} differ")
    return df
