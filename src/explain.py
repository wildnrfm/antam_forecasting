"""Shapley-value attribution of the three representative models on design 5, grouped by variable.

Estimator: permutation sampling with an interventional background (the estimator behind SHAP's PermutationExplainer,
written directly so that it works identically for the ten ML models and the eleven Keras models).
For one explained test row x and one random training row b (the reference row) a random order of the 13 variable groups
is drawn; starting from b, the groups are switched to the values of x one at a time and the change of the model's
prediction at each switch is credited to the group that was switched. Each order is also run in reverse
(antithetic pairs). For every explained row the credits add up exactly to f(x) - f(b), which is checked.

Groups (13 variables): Antam history (all Antam lags and rolling statistics for the ML models, the Antam return
channel for the DL models), nine macro variables, gold futures (GC), gold ETF (GLD) and the Antam premium.
Attributions are in units of the h-day return (not standardised).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import config as C
from . import designs as D
from . import models_dl, models_ml, runner, splits
from .analysis import save_table
from .common import ensure_dir, now_iso, write_json

BLOCK = {"Antam history": "Antam history", "Gold futures (GC)": "Gold", "Gold ETF (GLD)": "Gold", "Antam premium": "Gold"}


def block_of(variable: str) -> str:
    return BLOCK.get(variable, "Macro")


def shapley_grouped(predict, X: np.ndarray, B: np.ndarray, groups: list, n_perm: int, seed: int) -> dict:
    """predict(A) -> 1-d array; X: (m, ...) rows to explain; B: (b, ...) pool of reference rows; groups: list of index lists
    on the LAST axis. Returns phi (m, G), the value at the reference row and the value at x per row, and the largest violation
    of the efficiency property (sum of credits = f(x) - f(reference)), averaged per row over its paths."""
    rng = np.random.default_rng(seed)
    m, G = len(X), len(groups)
    n_paths = m * n_perm * 2
    steps = G + 1
    H = np.empty((n_paths, steps) + X.shape[1:], dtype=X.dtype)
    meta = []
    k = 0
    for i in range(m):
        for _ in range(n_perm):
            order = rng.permutation(G)
            base = B[rng.integers(len(B))]
            for o in (order, order[::-1]):
                cur = base.copy()
                H[k, 0] = cur
                for s, g in enumerate(o, start=1):
                    cur[..., groups[g]] = X[i][..., groups[g]]
                    H[k, s] = cur
                meta.append((i, o))
                k += 1
    f = np.asarray(predict(H.reshape((-1,) + X.shape[1:])), dtype=float).reshape(n_paths, steps)
    delta = np.diff(f, axis=1)
    phi = np.zeros((m, G))
    f_base = np.zeros(m)
    f_x = np.zeros(m)
    cnt = np.zeros(m)
    for p, (i, o) in enumerate(meta):
        phi[i, o] += delta[p]
        f_base[i] += f[p, 0]
        f_x[i] += f[p, -1]
        cnt[i] += 1
    phi /= (2 * n_perm)
    f_base /= cnt
    f_x /= cnt
    err = float(np.max(np.abs(phi.sum(axis=1) - (f_x - f_base))))
    return {"phi": phi, "base": f_base, "fx": f_x, "efficiency_error": err}


def _group_index(names: list) -> tuple[list, list]:
    order = list(dict.fromkeys(names))
    return order, [[j for j, nm in enumerate(names) if nm == g] for g in order]


def explain_one(ctx, name: str, h: int, log=print) -> dict:
    """Refit `name` on design 5 exactly as the main cell did, then attribute its test predictions."""
    d5 = ctx.design(5)
    sp = ctx.split(runner.Cell("main", 5, name, h))
    rng = np.random.default_rng(C.SEED + 17 * h)
    n_exp = min(C.SHAP_N_EXPLAIN, len(sp.test))
    pick = np.sort(rng.choice(len(sp.test), size=n_exp, replace=False))
    stored = None
    npz = runner.cell_npz_path(runner.Cell("main", 5, name, h))
    if os.path.exists(npz):
        with np.load(npz) as z:
            stored = z["r_hat_test"]
    if C.FAMILY[name] == "ML":
        out = models_ml.fit_predict_ml(name, d5, sp, h, seed=C.SEED)
        model = out["model"]
        Xall = d5.ml.to_numpy(dtype=float)
        rows_test = sp.test[pick]
        pool = rng.choice(sp.train, size=min(C.SHAP_N_BACKGROUND, len(sp.train)), replace=False)
        X, B = Xall[rows_test], Xall[pool]
        names, groups = _group_index([D.feature_groups(d5)[c] for c in d5.ml.columns])
        res = shapley_grouped(lambda A: np.asarray(model.predict(A), dtype=float).ravel(), X, B, groups, C.SHAP_N_PERM,
                              C.SEED + h)
        scale = 1.0
    else:
        from . import models_dl as MD
        hyper = runner.hyper_for(runner.Cell("main", 5, name, h), ctx)
        out = MD.fit_predict_dl(name, d5, sp, h, seed=C.SEED, lr=hyper["lr"], wd=hyper["wd"], keep_model=True)
        model, data = out["model"], out["data"]
        rows_test = sp.test[pick]
        Xte = data["Xte"][pick]
        pool = rng.choice(len(data["Xtr"]), size=min(C.SHAP_N_BACKGROUND, len(data["Xtr"])), replace=False)
        B = data["Xtr"][pool]
        names, groups = _group_index(D.channel_groups(d5))
        res = shapley_grouped(lambda A: model.predict(A, batch_size=2048, verbose=0).reshape(-1).astype(float), Xte, B,
                              groups, C.SHAP_N_PERM, C.SEED + h)
        scale = float(data["ysd"])
        import keras
        del model
        keras.backend.clear_session()
    phi = res["phi"] * scale
    refit_diff = None
    if stored is not None:
        refit_diff = float(np.max(np.abs(np.asarray(out["test"], dtype=float) - stored)))
    if res["efficiency_error"] * scale > 1e-6 * max(1.0, float(np.abs(res["fx"] * scale).max())):
        raise AssertionError(f"Shapley credits of {name} h={h} do not add up (error {res['efficiency_error'] * scale:.3e})")
    folder = ensure_dir(os.path.join(C.OUT_DIR, "shapley"))
    np.savez_compressed(os.path.join(folder, f"{name}_h{h}.npz"), rows=rows_test, dates=np.asarray(
        d5.index[rows_test].strftime("%Y-%m-%d"), dtype="U10"), phi=phi, groups=np.asarray(names, dtype="U40"))
    mean_abs = np.abs(phi).mean(axis=0)
    total = float(mean_abs.sum())
    tab = pd.DataFrame({"model": name, "family": C.FAMILY[name], "horizon": h, "variable": names,
                        "block": [block_of(v) for v in names], "mean_abs_shapley": mean_abs,
                        "share_of_total": mean_abs / total, "mean_signed_shapley": phi.mean(axis=0)})
    tab["rank"] = tab["mean_abs_shapley"].rank(ascending=False, method="first").astype(int)
    log(f"  {C.MODEL_LABEL[name]:<16s} h={h}: {n_exp} rows, {C.SHAP_N_PERM} orders each (x2 reversed); "
        f"efficiency error {res['efficiency_error'] * scale:.1e}; refit vs stored test predictions: max |diff| = "
        f"{'n/a' if refit_diff is None else format(refit_diff, '.2e')}")
    tab["refit_max_abs_diff_vs_stored"] = refit_diff
    return {"table": tab, "refit_diff": refit_diff, "efficiency_error": res["efficiency_error"] * scale}


def run_explain(ctx, representatives: list, log=print) -> pd.DataFrame:
    tabs = []
    for h in C.SHAP_H:
        if h not in C.HORIZONS:
            continue
        for m in representatives:
            tabs.append(explain_one(ctx, m, h, log)["table"])
    allt = pd.concat(tabs, ignore_index=True)
    save_table(allt, "table_shapley_importance.csv")
    blk = allt.groupby(["model", "family", "horizon", "block"], as_index=False)["share_of_total"].sum()
    save_table(blk, "table_shapley_blocks.csv")
    write_json(os.path.join(C.OUT_DIR, "shapley", "SHAPLEY_RUN.json"),
               {"representatives": representatives, "horizons": [h for h in C.SHAP_H if h in C.HORIZONS],
                "n_explain": C.SHAP_N_EXPLAIN, "n_background_pool": C.SHAP_N_BACKGROUND, "n_orders": C.SHAP_N_PERM,
                "created": now_iso(), "protocol": C.PROTOCOL, "config_hash": C.CONFIG_HASH, "data_hash": ctx.data_hash})
    return allt
