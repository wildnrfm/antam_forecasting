"""Steps between Pilot 0 and the first training cell: Antam spot check and design integrity checks.

Nothing is trained until both records (antam_spot_check, design_checks) say 'passed'
(checks.require_checks is called at the top of every training notebook).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import checks, config as C
from .analysis import DESIGN_LABEL, save_table
from .common import ensure_dir


# ---------------------------------------------------------------------------------------------
# Antam spot check against the official chart
# ---------------------------------------------------------------------------------------------
def prepare_spot_check(bundle, log=print) -> str:
    """Write the template (10 random dates) once. The researcher fills official_price from the official Antam
    price chart; in the synthetic self-test the column is filled automatically (a code test only)."""
    path = checks.spot_check_path()
    if os.path.exists(path):
        log(f"spot-check file already exists: {path}")
        return path
    ensure_dir(os.path.dirname(path))
    t = checks.make_spot_check_template(bundle)
    if C.SYNTHETIC:
        t["official_price"] = t["dataset_first_price"].map(lambda v: f"{v:.0f}")
        log("SYNTHETIC mode: official_price was filled automatically (code test only, not a real check)")
    t.to_csv(path, index=False)
    log(f"spot-check template written: {path}")
    if not C.SYNTHETIC:
        log("LANGKAH MANUAL: buka grafik harga resmi Antam (logammulia.com, halaman harga emas), isi kolom official_price "
            "untuk 10 tanggal di berkas itu (angka boleh ditulis 2450000 atau 2.450.000), simpan tetap sebagai CSV, "
            "lalu jalankan notebook 02. Toleransi 0,1 %.")
    return path


def run_spot_check(ctx, log=print) -> dict:
    res = checks.evaluate_spot_check(ctx.bundle)
    payload = {k: v for k, v in res.items()}
    payload["data_hash"] = ctx.data_hash
    checks.write_check_record("antam_spot_check", payload)
    for r in res.get("table", []):
        log(f"   {r['date']}  official {r['official']:>12,.0f}   dataset first {r['dataset_first']:>12,.0f}   "
            f"last {r['dataset_last']:>12,.0f}   difference {100 * r['relative_difference']:.3f} %")
    if res["status"] == "passed":
        log(f"Antam spot check PASSED (largest relative difference {100 * res['max_relative_difference']:.3f} %, "
            f"tolerance {100 * res['tolerance']:.1f} %)")
    elif res["status"] == "failed":
        log(f"Antam spot check FAILED: {res.get('reason') or ''} "
            f"{'max difference ' + format(100 * res.get('max_relative_difference', float('nan')), '.3f') + ' %' if 'table' in res else ''}")
    else:
        log(f"Antam spot check PENDING: {res['reason']}")
    return res


# ---------------------------------------------------------------------------------------------
# Design integrity checks
# ---------------------------------------------------------------------------------------------
def run_design_checks(ctx, log=print, n_positions: int = 5) -> dict:
    designs = ctx.designs("first")
    bundle = ctx.bundle
    rows, audit_rows = [], []
    all_audit = True
    for d in C.ML_DESIGNS:
        ds = designs[d]
        a = checks.birth_audit(bundle, ds)
        all_audit &= bool(a["passed"])
        rows.append({"design": d, "label": DESIGN_LABEL[d], "time": ds.time, "content": ds.content,
                     "n_ml_features": int(ds.ml.shape[1]), "n_dl_channels": int(ds.dl.shape[1]),
                     "origins": int(ds.n), "first_usable_origin": str(ds.index[ds.first_valid].date()),
                     "last_origin": str(ds.index[-1].date()), "values_checked": a["checked"],
                     "values_used_too_late": a["too_late"], "values_wasted": a["wasted"],
                     "birth_audit_passed": bool(a["passed"])})
        for k, v in a["per_series"].items():
            audit_rows.append({"design": d, "series": k, **v})
        log(f"design {d} ({DESIGN_LABEL[d]}): {ds.ml.shape[1]} ML features, {ds.dl.shape[1]} DL channels, "
            f"birth audit {'PASSED' if a['passed'] else 'FAILED'} ({a['checked']} values checked)")
    n, fv = designs[2].n, designs[2].first_valid
    pos = [int(x) for x in np.unique(np.linspace(fv + 40, n - 40, n_positions).astype(int))]
    mut_rows, all_mut = [], True
    for d in C.ML_DESIGNS:
        m = checks.mutation_test(bundle, d, pos)
        all_mut &= bool(m["passed"])
        for t in m["trials"]:
            mut_rows.append(t)
        log(f"design {d}: mutation test {'PASSED' if m['passed'] else 'FAILED'} at {len(pos)} origins")
    plac = checks.placebo_alignment(bundle, designs[5], designs[6])
    log(f"placebo alignment (design 6 = gold of design 5 lagged {C.PLACEBO_LAG} working days): "
        f"{'PASSED' if plac['passed'] else 'FAILED'}")
    splits_tbl = pd.concat([checks.split_table(designs[d]).assign(design=d) for d in (2, 5)], ignore_index=True)
    flat = checks.flat_price_shares(bundle, designs[5])
    save_table(pd.DataFrame(rows), "table_design_overview.csv")
    save_table(pd.DataFrame(audit_rows), "table_birth_audit.csv")
    save_table(pd.DataFrame(mut_rows), "table_mutation_test.csv")
    save_table(splits_tbl, "table_splits.csv")
    save_table(flat, "table_flat_price_share.csv")
    passed = bool(all_audit and all_mut and plac["passed"])
    checks.write_check_record("design_checks", {"passed": passed, "data_hash": ctx.data_hash,
                                                 "design_hashes": {str(d): designs[d].hash() for d in C.ML_DESIGNS},
                                                 "birth_audit_passed": bool(all_audit), "mutation_passed": bool(all_mut),
                                                 "placebo_alignment": plac, "mutation_origins": pos})
    log("DESIGN CHECKS " + ("PASSED" if passed else "FAILED"))
    return {"passed": passed, "overview": pd.DataFrame(rows), "splits": splits_tbl, "flat_price": flat,
            "placebo_alignment": plac}
