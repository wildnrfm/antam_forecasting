"""Design builder: time (W1/W2) x content (I0/I1/I2) -> feature frames for ML, DL and the Structural model.

Everything an origin day d may use is decided here, through the information clock:
    stop(d)   W1: first Antam update of day d + 30 min      W2: 06:00 on the next Antam working day
    usable    external value with birth + 30 min <= stop(d), latest-born value (as-of)
Features are returns / differences of the as-of levels between consecutive origins (never raw levels),
except the premium, which is a level: ln(Antam) - ln(GC x JISDOR / 31.1035).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import clock, config as C
from .common import hash_frame
from .sources import Bundle

LAG_NAMES = [f"lag_{k}" for k in (0,) + tuple(C.LAGS)]
ROLL_NAMES = [f"roll_{s}_{w}" for w in C.WINDOWS for s in ("mean", "std")]
ANTAM_FEATURES = LAG_NAMES + ROLL_NAMES


@dataclass
class Design:
    design_id: int
    time: str
    content: str
    antam_mode: str
    index: pd.DatetimeIndex
    p: pd.Series
    ml: pd.DataFrame
    dl: pd.DataFrame
    struct: pd.DataFrame | None
    stops: pd.Series
    obs_used: pd.DataFrame
    first_valid: int
    meta: dict = field(default_factory=dict)
    _hash: str | None = field(default=None, repr=False, compare=False)

    @property
    def n(self) -> int:
        return len(self.index)

    def targets(self, h: int) -> np.ndarray:
        """h-day return of the Antam price: p[i+h] / p[i] - 1 (NaN where no target exists)."""
        p = self.p.to_numpy(dtype=float)
        out = np.full(len(p), np.nan)
        out[: len(p) - h] = p[h:] / p[: len(p) - h] - 1.0
        return out

    def hash(self) -> str:
        if self._hash is None:
            from .common import combine_hashes
            self._hash = combine_hashes([hash_frame(self.ml), hash_frame(self.dl), hash_frame(self.p),
                                         str(self.antam_mode), str(self.first_valid)])
        return self._hash

    def restrict(self, n_keep: int) -> "Design":
        """Copy that contains only the first n_keep origins (used by Pilot 0 so later data cannot be touched)."""
        k = slice(0, n_keep)
        return Design(self.design_id, self.time, self.content, self.antam_mode, self.index[k], self.p.iloc[k],
                      self.ml.iloc[k], self.dl.iloc[k], None if self.struct is None else self.struct.iloc[k],
                      self.stops.iloc[k], self.obs_used.iloc[k], self.first_valid, dict(self.meta))


def _transform(level: np.ndarray, how: str) -> np.ndarray:
    s = pd.Series(level)
    if how == "logret":
        return np.log(s).diff().to_numpy()
    if how == "diff":
        return s.diff().to_numpy()
    raise ValueError(how)


def antam_features(p: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    r = p.pct_change()
    f = {f"lag_{k}": r.shift(k) for k in (0,) + tuple(C.LAGS)}
    for w in C.WINDOWS:
        f[f"roll_mean_{w}"] = r.rolling(w).mean()
        f[f"roll_std_{w}"] = r.rolling(w).std()
    return r, pd.DataFrame(f, index=p.index)


def build_design(bundle: Bundle, design_id: int, antam_mode: str = "first") -> Design:
    spec = C.DESIGNS[design_id]
    A = bundle.antam
    idx = A.index
    p = A["p_first" if antam_mode == "first" else "p_last"].astype(float)
    stops = clock.design_stops(spec["time"], A["t_first_eff"])
    cutoffs = pd.DatetimeIndex(stops - pd.Timedelta(minutes=C.MARGIN_MIN))
    r_antam, F_antam = antam_features(p)

    need_macro = spec["content"] in ("I1", "I2")
    need_gold = spec["content"] == "I2"
    chan, obs = {}, {}
    if need_macro:
        for k in C.MACRO_ORDER:
            lvl, ob = clock.asof_values(bundle.ext[k], cutoffs)
            name = f"{k}_ret" if C.MACRO[k][1] == "logret" else f"{k}_diff"
            chan[name] = _transform(lvl, C.MACRO[k][1])
            obs[k] = ob
            if k == "jisdor":
                jis_lvl = lvl
    if need_gold:
        gcc_lvl, ob_gcc = clock.asof_values(bundle.gc_clean, cutoffs)
        gc_raw, ob_gc = clock.asof_values(bundle.ext["gc"], cutoffs)
        gld_lvl, ob_gld = clock.asof_values(bundle.ext["gld"], cutoffs)
        if not need_macro:
            raise ValueError("content I2 contains I1")
        gc_ret = _transform(gcc_lvl, "logret")
        gld_ret = _transform(gld_lvl, "logret")
        lag = C.PLACEBO_LAG if spec.get("placebo") else 0
        if lag:
            gc_ret = pd.Series(gc_ret).shift(lag).to_numpy()
            gld_ret = pd.Series(gld_ret).shift(lag).to_numpy()
            gc_for_prem = pd.Series(gc_raw).shift(lag).to_numpy()
        else:
            gc_for_prem = gc_raw
        prem = np.log(p.to_numpy()) - np.log(gc_for_prem * jis_lvl / C.TROY_OUNCE_G)
        chan["gc_ret"], chan["gld_ret"], chan["premium"] = gc_ret, gld_ret, prem
        obs["gc_raw"], obs["gc_clean"], obs["gld"] = ob_gc, ob_gcc, ob_gld
    X_ext = pd.DataFrame(chan, index=idx)
    ml = pd.concat([F_antam, X_ext], axis=1)
    dl = pd.concat([r_antam.rename("antam_ret"), X_ext], axis=1)
    struct = None
    if design_id in C.STRUCT_DESIGNS:
        struct = pd.DataFrame({"gc_ret": X_ext["gc_ret"], "fx_ret": X_ext["jisdor_ret"],
                               "premium": X_ext["premium"]}, index=idx)
    ml_ok = np.isfinite(ml.to_numpy(dtype=float)).all(axis=1)
    dl_ok = np.isfinite(dl.to_numpy(dtype=float)).all(axis=1)
    ml_ok[-1] = dl_ok[-1] = True  # the last origin has no h-day target and is never used (W2 has no stop there)
    # A DL window holds the SEQ_LEN origin days that END at the origin, so a series that starts late (JISDOR: 20 May 2013)
    # delays the first usable origin by SEQ_LEN - 1 further days. Without this the first training windows reach into
    # rows where that series does not exist yet.
    window_ok = np.convolve(dl_ok.astype(int), np.ones(C.SEQ_LEN, dtype=int))[:len(dl_ok)] >= C.SEQ_LEN
    finite = ml_ok & window_ok
    first_valid = int(np.argmax(finite)) if finite.any() else len(idx)
    if not finite[first_valid:].all():
        bad = ml.columns[~np.isfinite(ml.iloc[first_valid:-1].to_numpy(dtype=float)).all(axis=0)].tolist()
        bad += dl.columns[~np.isfinite(dl.iloc[first_valid - C.SEQ_LEN + 1:-1].to_numpy(dtype=float)).all(axis=0)].tolist()
        raise ValueError(f"design {design_id}: non-finite feature values after warm-up in {sorted(set(bad))}")
    obs_used = pd.DataFrame({k: pd.Series(v, index=idx) for k, v in obs.items()}, index=idx)
    return Design(design_id, spec["time"], spec["content"], antam_mode, idx, p, ml, dl, struct, stops,
                  obs_used, first_valid, {"n_ml_features": ml.shape[1], "n_dl_channels": dl.shape[1],
                                          "placebo": bool(spec.get("placebo"))})


def build_designs(bundle: Bundle, ids=None, antam_mode: str = "first") -> dict:
    """All requested designs with one shared warm-up, so every design uses exactly the same rows."""
    ids = list(ids or C.ML_DESIGNS)
    ds = {i: build_design(bundle, i, antam_mode) for i in ids}
    fv = max(d.first_valid for d in ds.values())
    for d in ds.values():
        d.first_valid = fv
    return ds


def feature_groups(design: Design) -> dict:
    """Group every ML feature column under a variable name (used by SHAP and the tables)."""
    g = {}
    for c in design.ml.columns:
        if c in ANTAM_FEATURES:
            g[c] = "Antam history"
        else:
            g[c] = {"ihsg_ret": "IHSG", "jisdor_ret": "JISDOR", "bi_rate_diff": "BI rate", "sp500_ret": "S&P 500",
                    "dxy_ret": "DXY", "vix_ret": "VIX", "ust10y_diff": "UST 10Y", "real10y_diff": "Real yield 10Y",
                    "fedfunds_diff": "Fed funds", "gc_ret": "Gold futures (GC)", "gld_ret": "Gold ETF (GLD)",
                    "premium": "Antam premium"}[c]
    return g


def channel_groups(design: Design) -> list:
    names = {"antam_ret": "Antam history", "ihsg_ret": "IHSG", "jisdor_ret": "JISDOR", "bi_rate_diff": "BI rate",
             "sp500_ret": "S&P 500", "dxy_ret": "DXY", "vix_ret": "VIX", "ust10y_diff": "UST 10Y",
             "real10y_diff": "Real yield 10Y", "fedfunds_diff": "Fed funds", "gc_ret": "Gold futures (GC)",
             "gld_ret": "Gold ETF (GLD)", "premium": "Antam premium"}
    return [names[c] for c in design.dl.columns]
