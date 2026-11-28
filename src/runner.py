"""Cell runner.

One cell = one model on one design at one horizon (plus seed / walk-forward fold / Antam-price mode).
Every cell writes its own files (a JSON record and a compressed prediction file), so an interrupted run
continues where it stopped. A stored cell is reused only if protocol, configuration hash, data hash, design hash
and tuned hyper-parameters are identical to the current ones; otherwise it is recomputed.

Kinds of cells
    main  ML x designs 1-6, DL x designs 1-5, Structural x designs 3 and 5      (585 cells with 5 horizons)
    seed  six DL models x designs 4, 5 x extra seeds                              (240 with 4 extra seeds)
    sens  ten ML models x designs 4, 5 with the LAST Antam update of the day       (100)
    wf    walk-forward folds: ten ML x designs 2-5 (h=1) and three DL x design 5   (276)
"""
from __future__ import annotations

import os
import time
import traceback
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C
from . import designs as D
from . import sources, splits
from .common import combine_hashes, log_event, now_iso, read_json, write_json, versions, ensure_dir


# ---------------------------------------------------------------------------------------------
# Cells
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Cell:
    kind: str
    design: int
    model: str
    h: int
    seed: int = C.SEED
    fold: int = 0
    mode: str = "first"          # which Antam price: "first" (main) or "last" (sensitivity)

    @property
    def id(self) -> str:
        if self.kind == "wf":
            return f"wf_f{self.fold}_d{self.design}_{self.model}_h{self.h}"
        base = f"{self.kind}_d{self.design}_{self.model}_h{self.h}"
        if self.kind == "seed":
            base += f"_s{self.seed}"
        return base

    @property
    def family(self) -> str:
        return C.FAMILY[self.model]


def main_cells(horizons=None) -> list[Cell]:
    hs = horizons or C.HORIZONS
    out = []
    for h in hs:
        out += [Cell("main", d, m, h) for d in C.ML_DESIGNS for m in C.ML_MODELS]
        out += [Cell("main", d, C.STRUCTURAL, h) for d in C.STRUCT_DESIGNS]
        out += [Cell("main", d, m, h) for d in C.DL_DESIGNS for m in C.DL_MODELS]
    return out


def seed_cells(seeds, horizons=None) -> list[Cell]:
    hs = horizons or C.HORIZONS
    return [Cell("seed", d, m, h, seed=s) for s in seeds for d in (4, 5) for m in C.MODELS_MULTISEED for h in hs]


def sens_cells(horizons=None) -> list[Cell]:
    hs = horizons or C.HORIZONS
    return [Cell("sens", d, m, h, mode="last") for d in (4, 5) for m in C.ML_MODELS for h in hs]


def wf_cells(representatives: list | None) -> list[Cell]:
    """Walk-forward cells. The three representative DL/ML models come from the validation ranking (see
    analysis.select_representatives); pass None to get only the ML part."""
    out = [Cell("wf", d, m, C.WF_ML_H, fold=k) for k in range(1, C.WF_N_FOLDS + 1) for d in (2, 3, 4, 5)
           for m in C.ML_MODELS]
    if representatives:
        out += [Cell("wf", 5, m, h, fold=k) for k in range(1, C.WF_N_FOLDS + 1) for m in representatives
                for h in C.WF_REP_H]
    return out


# ---------------------------------------------------------------------------------------------
# Context: bundle + designs
# ---------------------------------------------------------------------------------------------
def clock_fix_path() -> str:
    return os.path.join(C.OUT_DIR, "pilot0", "clock_fix.json")


def load_clock_fix() -> dict:
    rec = read_json(clock_fix_path(), None)
    return {} if rec is None else {k: v for k, v in rec.items() if k in ("antam_shift_workdays", "jisdor_shift_workdays")}


class Ctx:
    """Frozen data -> bundle -> designs. Built once per notebook."""

    def __init__(self, clock_fix: dict | None = None, verify: bool = True):
        if verify:
            sources.verify_frozen()
        self.clock_fix = load_clock_fix() if clock_fix is None else clock_fix
        self.bundle = sources.build_bundle(frozen=True, clock_fix=self.clock_fix)
        self._designs: dict = {}

    @property
    def data_hash(self) -> str:
        return self.bundle.data_hash

    def designs(self, mode: str = "first") -> dict:
        if mode not in self._designs:
            ids = C.ML_DESIGNS if mode == "first" else [4, 5]
            self._designs[mode] = D.build_designs(self.bundle, ids, antam_mode=mode)
        return self._designs[mode]

    def design(self, design_id: int, mode: str = "first") -> D.Design:
        return self.designs(mode)[design_id]

    def split(self, cell: Cell) -> splits.Split:
        d = self.design(cell.design, cell.mode)
        if cell.kind == "wf":
            return splits.walk_forward_splits(d.n, cell.h, d.first_valid)[cell.fold - 1]
        return splits.main_split(d.n, cell.h, d.first_valid)


# ---------------------------------------------------------------------------------------------
# MOSSA results -> DPformer hyper-parameters
# ---------------------------------------------------------------------------------------------
def mossa_path(design: int) -> str:
    return os.path.join(C.OUT_DIR, "tuning", f"mossa_d{design}.json")


def mossa_source_design(design: int) -> int:
    return 1 if design == 1 else C.MOSSA_REUSE_FROM


def dpformer_hyper(design: int, ctx: Ctx | None = None) -> dict:
    src = mossa_source_design(design)
    rec = read_json(mossa_path(src), None)
    if rec is None:
        raise FileNotFoundError(f"MOSSA result for design {src} not found ({mossa_path(src)}). "
                                f"Run notebook 03 (MOSSA) before the DL cells.")
    if rec.get("config_hash") != C.CONFIG_HASH or rec.get("protocol") != C.PROTOCOL:
        raise RuntimeError(f"MOSSA result for design {src} was produced under another configuration; run "
                           f"notebook 03 (MOSSA) again.")
    if ctx is not None and rec.get("data_hash") != ctx.data_hash:
        raise RuntimeError(f"MOSSA result for design {src} was produced on other data; run notebook 03 (MOSSA) again.")
    return {"lr": float(rec["lr"]), "wd": float(rec["wd"]), "from_design": src}


def run_mossa(ctx: Ctx, design_id: int, log=print, force: bool = False) -> dict:
    """MOSSA for DPformer on one design (h = MOSSA_H, validation rows only). Resumable through a checkpoint file."""
    design = ctx.design(design_id)
    ident = {"protocol": C.PROTOCOL, "config_hash": C.CONFIG_HASH, "data_hash": ctx.data_hash,
             "design_hash": design.hash()}
    path = mossa_path(design_id)
    rec = read_json(path, None)
    if rec and not force and all(rec.get(k) == v for k, v in ident.items()):
        log(f"MOSSA design {design_id}: already done (lr={rec['lr']:.3e}, wd={rec['wd']:.3e})")
        return rec
    from . import models_dl
    sp = splits.main_split(design.n, C.MOSSA_H, design.first_valid)
    splits.check_split(sp, design.index)
    ck = os.path.join(C.OUT_DIR, "tuning", f"mossa_d{design_id}.ckpt.json")
    ensure_dir(os.path.dirname(ck))
    log(f"MOSSA design {design_id}: population {C.MOSSA_POP}, at most {C.MOSSA_ITER} iterations, "
        f"{C.MOSSA_EPOCHS} epochs per evaluation, h={C.MOSSA_H}, fitness = validation MSE of the return")
    res = models_dl.tune_dpformer(design, sp, C.MOSSA_H, C.SEED, checkpoint_path=ck, ckpt_meta=ident, log=log)
    out = {**ident, **res, "created": now_iso(), "libs": _libs()}
    write_json(path, out)
    log(f"MOSSA design {design_id}: lr={out['lr']:.3e} wd={out['wd']:.3e} best validation MSE={out['best_fit']:.4e} "
        f"({out['iterations_run']} iterations, {out['n_evaluations']} evaluations)")
    return out


def hyper_for(cell: Cell, ctx: Ctx | None = None) -> dict | None:
    if cell.family != "DL":
        return None
    if cell.kind == "wf":                                # walk-forward: base settings for every DL model
        return {"lr": C.BASE_LR, "wd": C.BASE_WD, "from_design": None}
    if cell.model == "dpformer":
        return dpformer_hyper(cell.design, ctx)
    return {"lr": C.BASE_LR, "wd": C.BASE_WD, "from_design": None}


# ---------------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------------
def cell_json_path(cell: Cell) -> str:
    return os.path.join(C.OUT_DIR, "cells", cell.kind, cell.id + ".json")


def cell_npz_path(cell: Cell) -> str:
    return os.path.join(C.OUT_DIR, "preds", cell.kind, cell.id + ".npz")


def failed_path(cell: Cell) -> str:
    return os.path.join(C.OUT_DIR, "cells", "failed", cell.id + ".json")


def expected_identity(cell: Cell, ctx: Ctx) -> dict:
    design = ctx.design(cell.design, cell.mode)
    return {"protocol": C.PROTOCOL, "config_hash": C.CONFIG_HASH, "data_hash": ctx.data_hash,
            "design_hash": design.hash(), "hyper": hyper_for(cell, ctx), "seed": cell.seed}


def is_current(cell: Cell, ctx: Ctx) -> bool:
    rec = read_json(cell_json_path(cell), None)
    if rec is None or rec.get("status") != "ok" or not os.path.exists(cell_npz_path(cell)):
        return False
    try:
        exp = expected_identity(cell, ctx)
    except (FileNotFoundError, RuntimeError):
        return False
    return all(rec.get(k) == v for k, v in exp.items())


def _save_npz(path: str, arrays: dict) -> None:
    ensure_dir(os.path.dirname(path))
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------------------------
def run_one(cell: Cell, ctx: Ctx) -> dict:
    """Train, predict, write the two files. Returns the record."""
    t0 = time.time()
    design = ctx.design(cell.design, cell.mode)
    sp = ctx.split(cell)
    sp_info = splits.check_split(sp, design.index)
    hyper = hyper_for(cell, ctx)
    h = cell.h
    if cell.family == "ML":
        from . import models_ml
        out = models_ml.fit_predict_ml(cell.model, design, sp, h, seed=C.SEED)
    elif cell.family == "Structural":
        from . import models_ml
        out = models_ml.fit_predict_struct(design, sp, h)
    else:
        from . import models_dl
        out = models_dl.fit_predict_dl(cell.model, design, sp, h, seed=cell.seed, lr=hyper["lr"], wd=hyper["wd"])
    for k in ("val", "test"):
        if not np.isfinite(out[k]).all():
            raise FloatingPointError(f"non-finite {k} predictions in cell {cell.id}")
    idx = design.index
    p = design.p.to_numpy(dtype=float)
    y = design.targets(h)
    arrays = {}
    for name, rows in (("val", sp.val), ("test", sp.test)):
        arrays[f"rows_{name}"] = rows.astype(np.int64)
        arrays[f"date_{name}"] = np.asarray(idx[rows].strftime("%Y-%m-%d"), dtype="U10")
        arrays[f"tdate_{name}"] = np.asarray(idx[rows + h].strftime("%Y-%m-%d"), dtype="U10")
        arrays[f"p0_{name}"] = p[rows]
        arrays[f"pT_{name}"] = p[rows + h]
        arrays[f"y_{name}"] = y[rows]
        arrays[f"r_hat_{name}"] = np.asarray(out[name], dtype=float)
    _save_npz(cell_npz_path(cell), arrays)
    info = {k: v for k, v in out["info"].items()}
    rec = {"cell_id": cell.id, "kind": cell.kind, "design": cell.design, "model": cell.model, "family": cell.family,
           "h": h, "seed": cell.seed, "fold": cell.fold, "antam_mode": cell.mode, "status": "ok",
           **expected_identity(cell, ctx), "split": sp_info, "seconds": round(time.time() - t0, 1),
           "info": info, "created": now_iso(), "libs": _libs()}
    write_json(cell_json_path(cell), rec)
    fp = failed_path(cell)
    if os.path.exists(fp):
        os.remove(fp)
    return rec


_LIBS = None


def _libs() -> dict:
    global _LIBS
    if _LIBS is None:
        v = versions()
        _LIBS = {k: v[k] for k in ("python", "numpy", "pandas", "sklearn", "lightgbm", "xgboost", "catboost",
                                   "tensorflow", "keras") if k in v}
    return _LIBS


def status(cells: list[Cell], ctx: Ctx) -> dict:
    done = [c for c in cells if is_current(c, ctx)]
    return {"total": len(cells), "done": len(done), "todo": len(cells) - len(done)}


def run_cells(cells: list[Cell], ctx: Ctx, force: bool = False, log=print, max_cells: int | None = None,
              max_seconds: float | None = None, stop_on_error: bool = False) -> dict:
    """Run every cell that is not current. Safe to interrupt and to repeat. Failures are written to
    outputs/cells/failed/ and listed at the end; the loop continues with the next cell."""
    todo = [c for c in cells if force or not is_current(c, ctx)]
    n_done0 = len(cells) - len(todo)
    log(f"{len(cells)} cells in this step: {n_done0} already done, {len(todo)} to run")
    t_start = time.time()
    durations: list[float] = []
    failed: list[str] = []
    ran = 0
    for i, cell in enumerate(todo, 1):
        if max_cells is not None and ran >= max_cells:
            log(f"stopped after {ran} cells (max_cells)")
            break
        if max_seconds is not None and time.time() - t_start > max_seconds:
            log(f"stopped after {ran} cells (time limit); run the cell again to continue")
            break
        t0 = time.time()
        try:
            rec = run_one(cell, ctx)
            dt = time.time() - t0
            durations.append(dt)
            ran += 1
            remaining = (len(todo) - i) * float(np.mean(durations))
            extra = ""
            if cell.family == "DL":
                extra = f" epochs={rec['info']['epochs_run']}"
            log(f"[{i}/{len(todo)}] {cell.id:<42s} {dt:7.1f}s{extra}   elapsed {(time.time() - t_start) / 60:6.1f} min, "
                f"about {remaining / 60:6.1f} min left")
        except (KeyboardInterrupt, MemoryError):
            raise
        except Exception as e:                                         # noqa: BLE001
            failed.append(cell.id)
            tb = traceback.format_exc()
            write_json(failed_path(cell), {"cell_id": cell.id, "error": f"{type(e).__name__}: {e}", "trace": tb,
                                           "time": now_iso()})
            log_event("cell_failed", cell=cell.id, error=f"{type(e).__name__}: {e}")
            log(f"[{i}/{len(todo)}] {cell.id:<42s} FAILED: {type(e).__name__}: {e}")
            if stop_on_error:
                raise
    left = [c for c in cells if not is_current(c, ctx)]
    log(f"finished: {len(cells) - len(left)}/{len(cells)} cells current, {len(failed)} failed in this run, "
        f"{(time.time() - t_start) / 60:.1f} min")
    return {"failed": failed, "remaining": [c.id for c in left], "ran": ran}


# ---------------------------------------------------------------------------------------------
# Reading results
# ---------------------------------------------------------------------------------------------
class Store:
    """Read-only access to stored predictions; refuses stale or missing cells."""

    def __init__(self, ctx: Ctx | None = None):
        self.ctx = ctx
        self._cache: dict = {}

    def get(self, cell: Cell) -> dict:
        if cell.id in self._cache:
            return self._cache[cell.id]
        jp, npz = cell_json_path(cell), cell_npz_path(cell)
        rec = read_json(jp, None)
        if rec is None or rec.get("status") != "ok" or not os.path.exists(npz):
            raise FileNotFoundError(f"cell {cell.id} has no stored result; run the notebook that trains it first (04 ML and Structural, 05 DL, 07 walk-forward, 08 seeds and sensitivity)")
        if self.ctx is not None and not is_current(cell, self.ctx):
            raise RuntimeError(f"cell {cell.id} is stale (configuration, data, design or hyper-parameters changed)")
        with np.load(npz) as z:
            arrays = {k: z[k] for k in z.files}
        out = {"meta": rec, **arrays}
        self._cache[cell.id] = out
        return out

    def has(self, cell: Cell) -> bool:
        if self.ctx is not None:
            return is_current(cell, self.ctx)
        rec = read_json(cell_json_path(cell), None)
        return bool(rec) and rec.get("status") == "ok" and os.path.exists(cell_npz_path(cell))


def cells_table(kind: str) -> pd.DataFrame:
    """One row per stored cell: identity, split bounds, seconds, epochs."""
    folder = os.path.join(C.OUT_DIR, "cells", kind)
    rows = []
    if os.path.isdir(folder):
        for fn in sorted(os.listdir(folder)):
            if fn.endswith(".json"):
                r = read_json(os.path.join(folder, fn))
                rows.append({"cell_id": r["cell_id"], "design": r["design"], "model": r["model"], "family": r["family"],
                             "h": r["h"], "seed": r["seed"], "fold": r["fold"], "seconds": r["seconds"],
                             "epochs_run": r["info"].get("epochs_run"), "n_train": r["split"]["n_train"],
                             "n_val": r["split"]["n_val"], "n_test": r["split"]["n_test"],
                             "test": r["split"]["test"]})
    return pd.DataFrame(rows)


def failed_cells() -> list[str]:
    folder = os.path.join(C.OUT_DIR, "cells", "failed")
    return sorted(f[:-5] for f in os.listdir(folder)) if os.path.isdir(folder) else []


def expected_counts(seeds_extra: list | None = None) -> dict:
    """The numbers of the locked design (with five horizons and four extra seeds): 585 / 240 / 100 / 276."""
    seeds_extra = C.SEEDS_EXTRA if seeds_extra is None else seeds_extra
    nm = len(main_cells())
    return {"main": nm, "seed": len(seed_cells(seeds_extra)), "sens": len(sens_cells()),
            "wf": len(wf_cells(["a", "b", "c"]))}
