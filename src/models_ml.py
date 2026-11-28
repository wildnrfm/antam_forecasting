"""Ten machine-learning models and the Structural benchmark.

Every model maps the tabular features of origin day d to the h-day Antam return p[d+h]/p[d]-1.
Rules (identical for all models, all designs):
  * fit on the training rows only; the embargoed validation rows are used only for early stopping
    (LightGBM, XGBoost, CatBoost); the test rows are touched once, at prediction time;
  * hyper-parameters are fixed in config.ML_PARAMS and are never tuned on test data;
  * the scaler of SVR / ElasticNet is fitted on the training rows only.
"""
from __future__ import annotations

import numpy as np

from . import config as C


def _xy(design, split, h):
    X = design.ml.to_numpy(dtype=float)
    y = design.targets(h)
    parts = {}
    for name, rows in (("train", split.train), ("val", split.val), ("test", split.test)):
        parts[name] = (X[rows], y[rows], rows)
    for name in ("train", "val"):
        if not np.isfinite(parts[name][0]).all() or not np.isfinite(parts[name][1]).all():
            raise ValueError(f"non-finite values in the {name} rows of design {design.design_id} (h={h})")
    if not np.isfinite(parts["test"][0]).all():
        raise ValueError(f"non-finite features in the test rows of design {design.design_id}")
    return parts


def fit_ml(name: str, Xtr, ytr, Xva, yva, seed: int = C.SEED):
    """Return a fitted model (callable via .predict)."""
    P = dict(C.ML_PARAMS[name])
    if name == "lightgbm":
        import lightgbm as lgb
        rounds = P.pop("num_boost_round")
        early = P.pop("early_stopping_rounds")
        params = {"objective": "regression", "metric": "l2", "verbose": -1, "seed": seed,
                  "deterministic": True, "force_row_wise": True, **P}
        dtr = lgb.Dataset(Xtr, label=ytr)
        dva = lgb.Dataset(Xva, label=yva, reference=dtr)
        model = lgb.train(params, dtr, num_boost_round=rounds, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(early, verbose=False), lgb.log_evaluation(0)])
        return model
    if name == "xgboost":
        from xgboost import XGBRegressor
        model = XGBRegressor(random_state=seed, verbosity=0, tree_method="hist", **P)
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
        return model
    if name == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(random_state=seed, n_jobs=-1, **P).fit(Xtr, ytr)
    if name == "catboost":
        from catboost import CatBoostRegressor
        model = CatBoostRegressor(random_seed=seed, verbose=0, allow_writing_files=False, **P)
        model.fit(Xtr, ytr, eval_set=(Xva, yva), use_best_model=True)
        return model
    if name == "gbm":
        from sklearn.ensemble import GradientBoostingRegressor
        return GradientBoostingRegressor(random_state=seed, **P).fit(Xtr, ytr)
    if name == "svr":
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVR
        model = TransformedTargetRegressor(
            regressor=Pipeline([("scaler", StandardScaler()), ("model", SVR(**P))]),
            transformer=StandardScaler())
        return model.fit(Xtr, ytr)
    if name == "extra_trees":
        from sklearn.ensemble import ExtraTreesRegressor
        return ExtraTreesRegressor(random_state=seed, n_jobs=-1, **P).fit(Xtr, ytr)
    if name == "hist_gbm":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(early_stopping=False, random_state=seed, **P).fit(Xtr, ytr)
    if name == "adaboost":
        from sklearn.ensemble import AdaBoostRegressor
        return AdaBoostRegressor(random_state=seed, **P).fit(Xtr, ytr)
    if name == "elasticnet":
        from sklearn.linear_model import ElasticNet
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        return Pipeline([("scaler", StandardScaler()), ("model", ElasticNet(random_state=seed, **P))]).fit(Xtr, ytr)
    raise ValueError(f"unknown ML model {name!r}")


def fit_predict_ml(name: str, design, split, h: int, seed: int = C.SEED) -> dict:
    parts = _xy(design, split, h)
    (Xtr, ytr, _), (Xva, yva, _), (Xte, _, _) = parts["train"], parts["val"], parts["test"]
    model = fit_ml(name, Xtr, ytr, Xva, yva, seed)
    info = {}
    if name in ("lightgbm",):
        info["best_iteration"] = int(model.best_iteration or 0)
    elif name in ("xgboost",):
        info["best_iteration"] = int(getattr(model, "best_iteration", 0) or 0)
    elif name in ("catboost",):
        info["best_iteration"] = int(model.get_best_iteration() or 0)
    return {"val": np.asarray(model.predict(Xva), dtype=float).ravel(),
            "test": np.asarray(model.predict(Xte), dtype=float).ravel(), "info": info, "model": model}


def fit_predict_struct(design, split, h: int) -> dict:
    """Structural benchmark: OLS of the h-day return on [1, latest GC return, latest JISDOR return,
    premium - training mean of the premium]. Defined only for the designs that contain gold (3 and 5)."""
    if design.struct is None:
        raise ValueError(f"design {design.design_id} has no gold information; Structural is not defined")
    S = design.struct.to_numpy(dtype=float)
    y = design.targets(h)
    mu = float(S[split.train, 2].mean())

    def X(rows):
        return np.column_stack([np.ones(len(rows)), S[rows, 0], S[rows, 1], S[rows, 2] - mu])

    Xtr = X(split.train)
    if not np.isfinite(Xtr).all():
        raise ValueError("non-finite regressors in the Structural training rows")
    beta = np.linalg.lstsq(Xtr, y[split.train], rcond=None)[0]
    info = {"beta": dict(zip(["const", "gc_ret", "fx_ret", "premium_dev"], map(float, beta))),
            "premium_train_mean": mu}
    return {"val": X(split.val) @ beta, "test": X(split.test) @ beta, "info": info, "model": None}
