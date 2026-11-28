"""Small shared helpers: hashing, json, logging, banners."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import sys
import time
from importlib import metadata as _metadata

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")      # before any module can load TensorFlow

import numpy as np
import pandas as pd

from . import config as C


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def sha256_file(path: str, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _label_text(x) -> str:
    """Index label as text that does not depend on the pandas datetime resolution (ns, us, s) or pandas version."""
    if isinstance(x, (pd.Timestamp, np.datetime64, _dt.date)):
        t = pd.Timestamp(x)
        return "NaT" if pd.isna(t) else t.strftime("%Y-%m-%d %H:%M:%S")
    return str(x)


_GRID_PER_UNIT = 1e6          # fingerprint resolution: 1e-6 (far finer than any real data revision)
_GRID_SHIFT = 0.123456789     # cell boundaries sit at 0.877 of a cell, away from decimal and binary fractions


def hash_frame(df: pd.DataFrame | pd.Series, n: int = 12) -> str:
    """Fingerprint of numeric content + index that does not depend on the pandas / numpy version.
    Values are put on a 1e-6 grid whose boundaries are shifted by a fixed fraction of a cell. The text parser of two
    pandas versions can differ in the last bit of a number (about 1e-13); plain rounding flips on such a difference
    whenever the number sits on a rounding boundary, the shifted grid does not. A real change of 1e-6 or more does."""
    if isinstance(df, pd.Series):
        df = df.to_frame()
    arr = df.to_numpy(dtype=float)
    nan = np.isnan(arr)
    cells = np.floor(np.where(nan, 0.0, arr) * _GRID_PER_UNIT + _GRID_SHIFT)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(cells).tobytes())
    h.update(np.ascontiguousarray(nan).tobytes())
    h.update(("|".join(map(str, df.columns)) + f"|{_label_text(df.index[0])}|{_label_text(df.index[-1])}|{len(df)}").encode())
    return h.hexdigest()[:n]


def combine_hashes(parts) -> str:
    """One short hash from several hex strings (order matters)."""
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12]


def read_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str, obj, indent: int = 1) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, default=_json_default)
    os.replace(tmp, path)               # atomic: a file is never half written


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp, _dt.datetime, _dt.date)):
        return str(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def now_iso() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log_event(kind: str, **fields) -> None:
    """Append one line to outputs/logs/run_log.jsonl (technical corrections, decisions, warnings)."""
    path = os.path.join(C.OUT_DIR, "logs", "run_log.jsonl")
    ensure_dir(os.path.dirname(path))
    rec = {"time": now_iso(), "kind": kind, "protocol": C.PROTOCOL, **fields}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=_json_default) + "\n")


# import name -> names of the installed package (TensorFlow is published under three names)
_PACKAGES = {"scipy": ("scipy",), "sklearn": ("scikit-learn",), "statsmodels": ("statsmodels",),
             "lightgbm": ("lightgbm",), "xgboost": ("xgboost",), "catboost": ("catboost",),
             "tensorflow": ("tensorflow", "tensorflow-cpu", "tensorflow-intel"), "keras": ("keras",),
             "shap": ("shap",), "yfinance": ("yfinance",), "matplotlib": ("matplotlib",)}


def versions() -> dict:
    """Library versions read from the installed package metadata. Nothing is imported, so asking for the versions
    neither loads TensorFlow (several seconds and log lines) nor changes anything in the running process."""
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__,
           "pandas": pd.__version__}
    for mod, names in _PACKAGES.items():
        out[mod] = None
        for name in names:
            try:
                out[mod] = _metadata.version(name)
                break
            except _metadata.PackageNotFoundError:
                continue
    return out


def banner() -> str:
    flags = []
    if C.SYNTHETIC:
        flags.append("SYNTHETIC DATA - code test only, NOT real results")
    if C.QUICK:
        flags.append("QUICK mode - reduced budgets, NOT real results")
    s = f"protocol={C.PROTOCOL}  config={C.CONFIG_HASH}  out={os.path.relpath(C.OUT_DIR, C.PROJECT_ROOT)}"
    return ("[" + " | ".join(flags) + "]\n" if flags else "") + s


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def lap(self) -> float:
        return round(time.time() - self.t0, 1)
