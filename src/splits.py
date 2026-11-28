"""Chronological splits with an embargo of h working days at every boundary.

Main split: the n - h origins that have an h-day target are cut 70 / 10 / 20 in time order.
A training row is kept only if its target date still lies inside the training part; a validation row
only if its target lies inside the validation part. Test rows are never touched before the final run.
Walk-forward: expanding window, F consecutive test blocks of L origins ending at the last origin that
has a target; each fold refits on everything before its block (last 10 % of that part = validation).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class Split:
    h: int
    n: int
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    name: str = "main"
    bounds: dict | None = None

    def test_dates(self, index: pd.DatetimeIndex):
        return index[self.test]


def main_split(n: int, h: int, first_valid: int = 0) -> Split:
    valid = n - h
    n_te = int(np.floor(C.SPLIT_FRACTIONS[2] * valid))
    n_va = int(np.floor(C.SPLIT_FRACTIONS[1] * valid))
    n_tr = valid - n_te - n_va
    train = np.arange(first_valid, max(first_valid, n_tr - h))
    val = np.arange(n_tr, n_tr + n_va - h)
    test = np.arange(n_tr + n_va, valid)
    return Split(h, n, train, val, test, "main",
                 {"n_tr": n_tr, "n_va": n_va, "n_te": n_te, "val_start": n_tr, "test_start": n_tr + n_va})


def walk_forward_splits(n: int, h: int, first_valid: int = 0, n_folds: int | None = None,
                        fold_len: int | None = None) -> list[Split]:
    F = n_folds or C.WF_N_FOLDS
    L = fold_len or C.WF_FOLD_LEN
    valid = n - h
    out = []
    for k in range(1, F + 1):
        s = valid - (F - k + 1) * L
        m = s - h                                     # pre-block rows whose target is before the block
        if m <= first_valid + 200:
            raise ValueError(f"fold {k}: too little history before the test block")
        n_va = int(np.floor(0.10 * m))
        start_val = m - n_va
        train = np.arange(first_valid, max(first_valid, start_val - h))
        val = np.arange(start_val, m)
        test = np.arange(s, s + L)
        out.append(Split(h, n, train, val, test, f"wf{k}", {"fold": k, "test_start": s, "val_start": start_val}))
    return out


def check_split(sp: Split, index: pd.DatetimeIndex) -> dict:
    """Sanity numbers and hard assertions (no overlap, embargo respected, chronological order)."""
    h = sp.h
    assert sp.train.size and sp.val.size and sp.test.size
    assert sp.train.max() + h < sp.val.min(), "train targets reach the validation part"
    assert sp.val.max() + h < sp.test.min(), "validation targets reach the test part"
    assert sp.test.max() + h <= sp.n - 1, "test target beyond the sample"
    assert np.all(np.diff(sp.train) == 1) and np.all(np.diff(sp.val) == 1) and np.all(np.diff(sp.test) == 1)
    return {"name": sp.name, "h": h, "n_train": int(sp.train.size), "n_val": int(sp.val.size),
            "n_test": int(sp.test.size),
            "train": f"{index[sp.train[0]].date()}..{index[sp.train[-1]].date()}",
            "val": f"{index[sp.val[0]].date()}..{index[sp.val[-1]].date()}",
            "test": f"{index[sp.test[0]].date()}..{index[sp.test[-1]].date()}",
            "independent_obs_test": round(sp.test.size / h, 1)}
