"""Information clock: birth times of every external value and the as-of rule.

All times are WIB (Asia/Jakarta) wall-clock, stored as timezone-unaware datetime64.

Rule (locked): an external value may be used by a design only if
        birth + MARGIN_MIN <= design stop time.
The value used is the latest-born value that satisfies this (as-of), so holidays are handled
automatically. Birth times:
    IHSG        16:00 on the trading date
    JISDOR      16:15 on the date (conservative, used for the whole period)
    BI rate     17:00 on the date recorded in the BIS file
    US series   assumed close 17:00 America/New_York of the observation date, converted to WIB
                (05:00 WIB next day in US winter time, 04:00 in summer time); this covers
                S&P 500, DXY, VIX, GC, GLD and the FRED yields (copies of the H.15 release)
    Fed funds   monthly average: day 5 of the following month, 17:00 WIB
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

US_SERIES = {"sp500", "dxy", "vix", "ust10y", "real10y", "gc", "gld", "usdidr"}


def _hhmm(t):
    return pd.Timedelta(hours=t[0], minutes=t[1])


def birth_times(name: str, obs_dates) -> pd.DatetimeIndex:
    """Birth time (timezone-unaware WIB) for each observation date of series `name`."""
    d = pd.DatetimeIndex(pd.to_datetime(obs_dates)).normalize()
    if name in C.LOCAL_BIRTH_HHMM:
        return pd.DatetimeIndex(d + _hhmm(C.LOCAL_BIRTH_HHMM[name]))
    if name in US_SERIES:
        et = (d + _hhmm(C.US_CLOSE_HHMM_ET)).tz_localize("America/New_York")
        return pd.DatetimeIndex(et.tz_convert("Asia/Jakarta").tz_localize(None))
    if name == "fedfunds":
        day, hhmm = C.FEDFUNDS_BIRTH
        first_next = (d.to_period("M") + 1).to_timestamp()
        return pd.DatetimeIndex(first_next + pd.Timedelta(days=day - 1) + _hhmm(hhmm))
    raise KeyError(f"no birth rule for series {name!r}")


def asof_positions(births: np.ndarray, cutoffs: np.ndarray) -> np.ndarray:
    """Index of the latest observation with birth <= cutoff (-1 if none). `births` must be sorted."""
    b = np.asarray(births, dtype="datetime64[ns]")
    c = np.asarray(cutoffs, dtype="datetime64[ns]")
    return np.searchsorted(b, c, side="right") - 1


def asof_values(series: pd.DataFrame, cutoffs: pd.DatetimeIndex):
    """series: DataFrame sorted by birth with columns obs_date, value, birth.
    Returns (values, obs_dates) aligned with `cutoffs` (NaN / NaT where nothing is born yet)."""
    cut = pd.DatetimeIndex(cutoffs)
    pos = asof_positions(series["birth"].to_numpy(), cut.to_numpy())
    ok = (pos >= 0) & ~np.asarray(cut.isna())        # no stop time (last origin) -> nothing is usable
    vals = np.full(len(pos), np.nan)
    obs = np.full(len(pos), np.datetime64("NaT"), dtype="datetime64[ns]")
    vals[ok] = series["value"].to_numpy(dtype=float)[pos[ok]]
    obs[ok] = series["obs_date"].to_numpy(dtype="datetime64[ns]")[pos[ok]]
    return vals, pd.DatetimeIndex(obs)


def make_series(name: str, obs_dates, values) -> pd.DataFrame:
    """Attach birth times; drop missing values; sort by birth."""
    df = pd.DataFrame({"obs_date": pd.DatetimeIndex(pd.to_datetime(obs_dates)).normalize(),
                       "value": np.asarray(values, dtype=float)})
    df = df[np.isfinite(df["value"])].drop_duplicates("obs_date", keep="last")
    df["birth"] = birth_times(name, df["obs_date"])
    df = df.sort_values("birth").reset_index(drop=True)
    if not df["birth"].is_monotonic_increasing:
        raise ValueError(f"births of {name} are not monotone")
    return df


# ---------------------------------------------------------------------------------------------
# Design stop times
# ---------------------------------------------------------------------------------------------
def effective_first_update(t_first: pd.Series, undated: pd.Series) -> pd.Series:
    """Announcement time of the first update. Undated rows (00:00:00) and stamps outside the accepted
    range are assumed to be announced at the nominal time (08:30)."""
    idx = t_first.index
    day = idx.normalize()
    nominal = pd.DatetimeIndex(day + _hhmm(C.ANTAM_NOMINAL_HHMM))
    (lo_h, lo_m), (hi_h, hi_m) = C.ANTAM_FIRST_UPDATE_RANGE
    lo = pd.DatetimeIndex(day + pd.Timedelta(hours=lo_h, minutes=lo_m))
    hi = pd.DatetimeIndex(day + pd.Timedelta(hours=hi_h, minutes=hi_m))
    t = pd.DatetimeIndex(t_first.values)
    bad = undated.to_numpy(dtype=bool) | (t < lo) | (t > hi) | pd.isna(t)
    out = np.where(bad, nominal.to_numpy(), t.to_numpy())
    return pd.Series(pd.DatetimeIndex(out), index=idx)


def design_stops(time_label: str, t_first_eff: pd.Series) -> pd.Series:
    """Stop time per origin day. W1: first update + 30 min. W2: 06:00 on the next Antam working day."""
    idx = t_first_eff.index
    if time_label == "W1":
        return t_first_eff + pd.Timedelta(minutes=C.W1_AFTER_FIRST_UPDATE_MIN)
    if time_label == "W2":
        nxt = pd.Series(idx[1:].tolist() + [pd.NaT], index=idx)
        stops = pd.to_datetime(nxt) + _hhmm(C.W2_STOP_HHMM)
        return pd.Series(pd.DatetimeIndex(stops), index=idx)
    raise ValueError(time_label)
