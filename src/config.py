"""Locked experiment configuration.

Everything that defines the experiment lives in this single file. Its content is
hashed (CONFIG_HASH) and stored with every result file; a result produced under a
different configuration (or different data) is detected as stale and recomputed.

Modes (environment variables, set BEFORE starting Jupyter):
    TA_QUICK=1      small-data smoke test of the whole notebook chain (own output folder)
    TA_SYNTHETIC=1  synthetic data world instead of real downloads (own data + output folders);
                    used only to test the code end to end, never for results.
    TA_TAG=name     (with TA_SYNTHETIC=1 only) separate synthetic data and output folders for one test run
"""
from __future__ import annotations

import hashlib
import json
import os

QUICK = os.environ.get("TA_QUICK") == "1"
SYNTHETIC = os.environ.get("TA_SYNTHETIC") == "1"

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
# TA_TAG (synthetic mode only) gives a test its own data and output folders (used by tests/selftest.py).
_tag = ("_" + os.environ["TA_TAG"]) if (SYNTHETIC and os.environ.get("TA_TAG")) else ""
DATA_DIR = os.path.join(PROJECT_ROOT, ("data_synthetic" + _tag) if SYNTHETIC else "data")
_out = "outputs" + ("_synthetic" if SYNTHETIC else "") + ("_quick" if QUICK else "") + _tag
OUT_DIR = os.path.join(PROJECT_ROOT, _out)

RAW_DIR = os.path.join(DATA_DIR, "raw")            # files placed by hand (Antam, BIS, optional JISDOR)
DOWNLOAD_DIR = os.path.join(DATA_DIR, "downloads")  # files written by the download scripts
FROZEN_DIR = os.path.join(DATA_DIR, "frozen")       # hashed, frozen copies used by every later step

PROTOCOL = "fiks-timing-content" + ("-QUICK" if QUICK else "") + ("-SYNTHETIC" if SYNTHETIC else "")

# ---------------------------------------------------------------------------------------------
# Sample and calendar
# ---------------------------------------------------------------------------------------------
# The sample starts on the first date of the Antam series: the official price chart on logammulia.com (tab "Harga Beli")
# begins on 2 November 2010 (data/raw/antam/README.md).
SAMPLE_START = "2010-11-02"
SAMPLE_END = "2026-08-03"
# A series cannot cover dates before it existed. Bank Indonesia published the first JISDOR rate on 20 May 2013, so the
# data gate asks for coverage of the sample from that date on. All designs share one warm-up (designs.build_designs):
# the training window of EVERY design therefore starts after the latest first usable origin; the validation and test
# windows are fixed by date and do not move.
SERIES_FIRST_DATE = {"jisdor": "2013-05-20"}
# Data-quality limits of the data gate (checks.data_gates)
MAX_ANTAM_GAP_DAYS = 14             # Idul Fitri collective-leave periods close the Antam sales points for up to 13 days (June 2018)
JISDOR_MAX_DAILY_CHANGE = 0.08      # a daily JISDOR change above 8 % is a data error (the largest in 2013-2026 is 3.6 %)
FX_AGREE_TOL = 0.03                 # JISDOR vs USDIDR=X (Yahoo): a shared date with a level difference above 3 % ...
FX_AGREE_MAX_SHARE = 0.03           # ... may be at most 3 % of the shared dates (stale Yahoo quotes exist: 0.6 % in 2013-2026)
QUICK_N_DAYS = 1300                 # QUICK: keep only the last N Antam working days
HORIZONS = [1, 5] if QUICK else [1, 5, 10, 20, 30]
DECISION_H = {"time": [1], "content": [1], "model": [1, 5]}
SPLIT_FRACTIONS = (0.70, 0.10, 0.20)   # chronological train / validation / test

# ---------------------------------------------------------------------------------------------
# Information clock (all times are WIB = Asia/Jakarta wall-clock)
# ---------------------------------------------------------------------------------------------
MARGIN_MIN = 30                     # a value is usable only if birth + margin <= design stop
W1_AFTER_FIRST_UPDATE_MIN = 30      # W1 stop = first Antam update of day d + 30 min
W2_STOP_HHMM = (6, 0)               # W2 stop = 06:00 on the next Antam working day
ANTAM_NOMINAL_HHMM = (8, 30)        # assumed announcement time of undated / out-of-range rows
ANTAM_FIRST_UPDATE_RANGE = ((6, 30), (16, 0))   # accepted range of dated first-update stamps
LOCAL_BIRTH_HHMM = {"ihsg": (16, 0), "jisdor": (16, 15), "bi_rate": (17, 0)}
US_CLOSE_HHMM_ET = (17, 0)          # US series: assumed close 17:00 America/New_York
FEDFUNDS_BIRTH = (5, (17, 0))       # monthly average: day 5 of the next month, 17:00 WIB
TROY_OUNCE_G = 31.1035
GC_GLD_ANOMALY = 0.015              # |r_GC - r_GLD| above this -> GC return replaced by GLD return
GC_GLD_MIN_CORR = 0.90
PLACEBO_LAG = 20                    # Antam working days
ANTAM_SPOT_CHECK_N = 10
ANTAM_SPOT_CHECK_TOL = 0.001

# Series registry: feature name -> (source key, transform of the as-of level between origins)
MACRO = {
    "ihsg":     ("yahoo:^JKSE",     "logret"),
    "jisdor":   ("bi:JISDOR",       "logret"),
    "bi_rate":  ("bis:policy_rate", "diff"),
    "sp500":    ("yahoo:^GSPC",     "logret"),
    "dxy":      ("yahoo:DX-Y.NYB",  "logret"),
    "vix":      ("yahoo:^VIX",      "logret"),
    "ust10y":   ("fred:DGS10",      "diff"),
    "real10y":  ("fred:DFII10",     "diff"),
    "fedfunds": ("fred:FEDFUNDS",   "diff"),
}
GOLD = {"gc": "yahoo:GC=F", "gld": "yahoo:GLD"}
FX_CHECK = "yahoo:USDIDR=X"          # used only to check JISDOR dates (never a feature)
YAHOO_TICKERS = {"ihsg": "^JKSE", "sp500": "^GSPC", "dxy": "DX-Y.NYB", "vix": "^VIX",
                 "gc": "GC=F", "gld": "GLD", "usdidr": "USDIDR=X"}
FRED_IDS = {"ust10y": "DGS10", "real10y": "DFII10", "fedfunds": "FEDFUNDS"}
MACRO_ORDER = list(MACRO.keys())
MACRO_FEATURES = [f"{k}_ret" if v[1] == "logret" else f"{k}_diff" for k, v in MACRO.items()]
GOLD_FEATURES = ["gc_ret", "gld_ret", "premium"]

# Designs: time (W1/W2) x content (I0/I1/I2)
DESIGNS = {
    1: {"time": "W1", "content": "I0"},
    2: {"time": "W1", "content": "I1"},
    3: {"time": "W1", "content": "I2"},
    4: {"time": "W2", "content": "I1"},
    5: {"time": "W2", "content": "I2"},
    6: {"time": "W2", "content": "I2", "placebo": True},
}
DL_DESIGNS = [1, 2, 3, 4, 5]
ML_DESIGNS = [1, 2, 3, 4, 5, 6]
STRUCT_DESIGNS = [3, 5]
MAIN_DESIGNS = [1, 2, 3, 4, 5]       # designs entering the 105-cell (5 x 21) analyses

# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------
DL_MODELS = ["dpformer", "lstm", "gru", "bilstm", "bigru", "transformer",
             "dlinear", "nlinear", "patchtst", "lstm_att", "gru_att"]
ML_MODELS = ["lightgbm", "xgboost", "rf", "catboost", "gbm",
             "svr", "extra_trees", "hist_gbm", "adaboost", "elasticnet"]
ALL_MODELS = DL_MODELS + ML_MODELS
STRUCTURAL = "structural"
assert len(DL_MODELS) == 11 and len(ML_MODELS) == 10 and len(ALL_MODELS) == 21

MODEL_LABEL = {
    "dpformer": "DPformer", "lstm": "LSTM", "gru": "GRU", "bilstm": "BiLSTM", "bigru": "BiGRU",
    "transformer": "Transformer", "dlinear": "DLinear", "nlinear": "NLinear", "patchtst": "PatchTST",
    "lstm_att": "LSTM-Attention", "gru_att": "GRU-Attention",
    "lightgbm": "LightGBM", "xgboost": "XGBoost", "rf": "Random Forest", "catboost": "CatBoost",
    "gbm": "GBM", "svr": "SVR", "extra_trees": "ExtraTrees", "hist_gbm": "HistGB",
    "adaboost": "AdaBoost", "elasticnet": "ElasticNet", "structural": "Structural",
}
FAMILY = {**{m: "DL" for m in DL_MODELS}, **{m: "ML" for m in ML_MODELS}, STRUCTURAL: "Structural"}

SEED = 42
SEEDS_EXTRA = [43] if QUICK else [43, 44, 45, 46]
MODELS_MULTISEED = ["dpformer", "gru", "gru_att", "lstm_att", "dlinear", "nlinear"]
SEED_BUDGET_HOURS = None            # None = always 4 extra seeds; a number triggers the fallback rule
SEEDS_FALLBACK = [43, 44]           # used only if the estimated time exceeds SEED_BUDGET_HOURS

# Features
SEQ_LEN = 10
LAGS = (1, 2, 3, 5, 7, 14, 21, 30)
WINDOWS = (7, 14, 30)
SCALE_CLIP = 5.0                    # z-score of non-Antam DL channels is clipped to [-5, 5]

# Deep learning (batch sizes and widths follow the reference paper's Table 3 where numeric)
EPOCHS = 2 if QUICK else 100
PATIENCE = 10
BASE_LR = 1e-3
BASE_WD = 1e-4
DL_BATCH = {"lstm": 1024, "gru": 128, "bilstm": 1024, "bigru": 128, "lstm_att": 64, "gru_att": 128,
            "transformer": 64, "dlinear": 128, "nlinear": 128, "patchtst": 256, "dpformer": 256}
DL_UNITS = {"lstm": 1024, "gru": 512, "bilstm": 1024, "bigru": 512, "lstm_att": 64, "gru_att": 256,
            "transformer": 256, "dlinear": 16, "nlinear": 16, "patchtst": 128, "dpformer": 128}
if QUICK:
    DL_UNITS = {k: min(v, 32) for k, v in DL_UNITS.items()}
    DL_BATCH = {k: min(v, 128) for k, v in DL_BATCH.items()}

# MOSSA = simplified single-objective Sparrow Search; fitness = validation MSE of the h-day return
MOSSA_H = 20
MOSSA_DESIGNS = [1, 2]              # designs 3-5 reuse the hyper-parameters found on design 2
MOSSA_REUSE_FROM = 2
MOSSA_POP = 3 if QUICK else 20
MOSSA_ITER = 1 if QUICK else 100
MOSSA_EPOCHS = 1 if QUICK else 10
MOSSA_PATIENCE = 20                 # early stop: no >= MOSSA_MIN_REL_DELTA gain for 20 iterations
MOSSA_MIN_REL_DELTA = 1e-3
MOSSA_PRODUCERS = 0.20
MOSSA_WARNERS = 0.10
LR_RANGE = (1e-4, 1e-2)
WD_RANGE = (0.0, 1e-2)

# Machine learning (fixed hyper-parameters, never tuned on test data)
ML_PARAMS = {
    "lightgbm":    {"learning_rate": 0.02, "num_leaves": 15, "min_child_samples": 5,
                    "num_boost_round": 60 if QUICK else 1000, "early_stopping_rounds": 50},
    "xgboost":     {"n_estimators": 60 if QUICK else 1000, "learning_rate": 0.02, "max_depth": 5,
                    "subsample": 0.8, "colsample_bytree": 0.8, "early_stopping_rounds": 50},
    "rf":          {"n_estimators": 60 if QUICK else 500, "max_features": "sqrt", "min_samples_leaf": 2},
    "catboost":    {"iterations": 60 if QUICK else 1000, "learning_rate": 0.02, "depth": 6,
                    "l2_leaf_reg": 5.0, "early_stopping_rounds": 50},
    "gbm":         {"n_estimators": 60 if QUICK else 500, "learning_rate": 0.05, "max_depth": 3,
                    "min_samples_leaf": 3, "subsample": 0.8},
    "svr":         {"C": 1.0, "epsilon": 0.1, "gamma": "scale", "kernel": "rbf"},
    "extra_trees": {"n_estimators": 60 if QUICK else 500, "max_features": 0.8, "min_samples_leaf": 2},
    "hist_gbm":    {"max_iter": 60 if QUICK else 500, "learning_rate": 0.05, "max_leaf_nodes": 31,
                    "min_samples_leaf": 15, "l2_regularization": 1.0},
    "adaboost":    {"n_estimators": 60 if QUICK else 500, "learning_rate": 0.03, "loss": "square"},
    "elasticnet":  {"alpha": 0.001, "l1_ratio": 0.15, "max_iter": 10000},
}

# ---------------------------------------------------------------------------------------------
# Statistics (locked)
# ---------------------------------------------------------------------------------------------
BH_Q = 0.05
MCS_ALPHA = 0.10
MCS_B = 200 if QUICK else 5000
BOOT_B = 200 if QUICK else 5000
BLOCK_MIN = 5                        # bootstrap block length = max(h, BLOCK_MIN)
RQ_TIME_MEDIAN = 0.95
RQ_CONTENT_MEDIAN = 0.90
RQ_MIN_MODELS = 11                   # of 21 models must pass BH
RQ3_MCS_MAX = 11                     # MCS must hold at most 11 of 22 models
RQ3_H = [1, 5]
WF_N_FOLDS = 2 if QUICK else 6
WF_FOLD_LEN = 120 if QUICK else 260
WF_MIN_FOLDS = 5 if not QUICK else 2
WF_REP_H = [5] if QUICK else [5, 20]
WF_ML_H = 1
SEED_MIN_MODELS = 5                  # of 6 DL models
SHAP_H = [1, 5]
SHAP_N_BACKGROUND = 20 if QUICK else 50     # pool of training rows from which every permutation draws its reference row
SHAP_N_EXPLAIN = 20 if QUICK else 100       # test rows explained (random subset, fixed seed)
SHAP_N_PERM = 4 if QUICK else 10            # random group orders per explained row (each also run in reverse order)
VOL_WINDOW = 20
VOL_PERCENTILE = 80

# Pilot 0
PILOT_MODELS = ["elasticnet", "lightgbm", "hist_gbm"]
PILOT_TIERS = {"q2_max_upper": 0.70, "q3_max_upper": 0.90}
PILOT_STAMP_MAX_SHARE = 0.10        # share of dated Antam days with a first-update stamp outside 06:30-16:00
LEADLAG_SESSIONS = (-1, 0, 1)

CONFIG_KEYS = [
    "SAMPLE_START", "SAMPLE_END", "SERIES_FIRST_DATE", "MAX_ANTAM_GAP_DAYS", "JISDOR_MAX_DAILY_CHANGE",
    "FX_AGREE_TOL", "FX_AGREE_MAX_SHARE", "QUICK_N_DAYS", "HORIZONS", "SPLIT_FRACTIONS", "MARGIN_MIN",
    "W1_AFTER_FIRST_UPDATE_MIN", "W2_STOP_HHMM", "ANTAM_NOMINAL_HHMM", "ANTAM_FIRST_UPDATE_RANGE",
    "LOCAL_BIRTH_HHMM", "US_CLOSE_HHMM_ET", "FEDFUNDS_BIRTH", "TROY_OUNCE_G", "GC_GLD_ANOMALY",
    "PLACEBO_LAG", "MACRO", "GOLD", "DESIGNS", "DL_MODELS", "ML_MODELS", "SEED",
    "SEQ_LEN", "LAGS", "WINDOWS", "SCALE_CLIP", "EPOCHS", "PATIENCE", "BASE_LR", "BASE_WD",
    "DL_BATCH", "DL_UNITS", "MOSSA_H", "MOSSA_POP", "MOSSA_ITER", "MOSSA_EPOCHS", "MOSSA_PATIENCE",
    "MOSSA_MIN_REL_DELTA", "MOSSA_PRODUCERS", "MOSSA_WARNERS", "LR_RANGE", "WD_RANGE", "ML_PARAMS",
    "BH_Q", "MCS_ALPHA", "MCS_B", "BOOT_B", "BLOCK_MIN", "RQ_TIME_MEDIAN", "RQ_CONTENT_MEDIAN",
    "RQ_MIN_MODELS", "RQ3_MCS_MAX", "WF_N_FOLDS", "WF_FOLD_LEN", "PROTOCOL", "PILOT_MODELS", "PILOT_TIERS",
    "PILOT_STAMP_MAX_SHARE", "SHAP_N_BACKGROUND", "SHAP_N_EXPLAIN", "SHAP_N_PERM",
]


def config_snapshot() -> dict:
    g = globals()
    return {k: g[k] for k in CONFIG_KEYS}


def _config_hash() -> str:
    blob = json.dumps(config_snapshot(), sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


CONFIG_HASH = _config_hash()


def out_path(*parts: str) -> str:
    """Path under the output folder; parent folders are created."""
    p = os.path.join(OUT_DIR, *parts)
    os.makedirs(os.path.dirname(p) if os.path.splitext(p)[1] else p, exist_ok=True)
    return p
