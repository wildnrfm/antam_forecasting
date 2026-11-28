"""Generate the 13 notebooks (notebooks/00 ... 12) as clean files without outputs.

Run from the project root:   python tools/build_notebooks.py
The notebooks are generated so that their text and code stay in one place and always match src/.
"""
from __future__ import annotations

import os
import sys
import textwrap

import nbformat as nbf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "notebooks")


def md(text: str):
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip("\n"))


def code(text: str):
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip("\n"))


HEADER = code('''
    # Sel pembuka (sama di semua notebook): menemukan folder proyek, mengatur jalur impor, mencetak mode.
    import os, sys, warnings
    _p = os.path.abspath(os.getcwd())
    while not os.path.exists(os.path.join(_p, "src", "config.py")):
        _q = os.path.dirname(_p)
        if _q == _p:
            raise RuntimeError("Buka notebook ini dari dalam folder proyek (folder yang berisi src/config.py).")
        _p = _q
    ROOT = _p
    os.chdir(ROOT)
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    warnings.simplefilter("ignore", FutureWarning)
    warnings.simplefilter("ignore", DeprecationWarning)
    import numpy as np
    import pandas as pd
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    pd.set_option("display.max_colwidth", 90)
    pd.options.display.float_format = lambda v: f"{v:.5g}"
    from IPython.display import display
    from src import config as C
    from src.common import banner
    from src.nb import show, show_many, read_table, table_path, figure_path, stop_if
    print(banner())
''')

NB: dict[str, list] = {}

# ---------------------------------------------------------------------------------------------
NB["00_data_and_freeze"] = [
    md('''
    # 00 · Data: berkas manual, unduhan, gerbang data, pembekuan

    **Tujuan.** Mengumpulkan semua data, memeriksa kualitasnya dengan gerbang otomatis, lalu membekukan salinan berhash.
    Semua langkah sesudahnya hanya membaca salinan beku; jika satu berkas berubah, langkah berikutnya berhenti.

    **Berkas yang Anda taruh sendiri sebelum menjalankan notebook ini**

    1. `data/raw/antam/Antam_official_chart.csv` — seri harga Antam dari grafik resmi logammulia.com (tab Harga Beli), dibuat oleh `tools/convert_official_capture.py` dari salinan data grafik di folder yang sama; asal-usul dan perbandingannya ada di `data/raw/antam/README.md` (nama berkas harus persis itu).
    2. `data/raw/bis/` — ekspor CSV BIS untuk suku bunga kebijakan Indonesia (format lebar, harian).
    3. Opsional: `data/raw/jisdor/` — tabel JISDOR dari situs Bank Indonesia, hanya bila skrip unduhan JISDOR gagal.

    Yahoo Finance dan FRED diunduh oleh skrip. Tidak ada pengganti diam-diam: bila satu sumber gagal, notebook berhenti dengan pesan yang jelas.

    **Keluaran.** `data/frozen/` (salinan beku dan `FROZEN.json`) dan `data/raw/antam_spot_check.csv` (templat 10 tanggal untuk diisi tangan; dipakai di notebook 02).
    '''),
    HEADER,
    md("## 1 · Berkas manual"),
    code('''
    from src import sources, checks, prep
    if not C.SYNTHETIC:
        print("Antam :", sources.raw_antam_path())      # berhenti dengan pesan jelas bila berkas tidak ada
        print("BIS   :", sources.raw_bis_path())
    else:
        print("Mode SINTETIS: data dibuat oleh kode (hanya untuk menguji kode, bukan hasil).")
    '''),
    md("## 2 · Unduhan otomatis (Yahoo Finance, FRED, JISDOR)"),
    code('''
    manifest = sources.acquire_all(log=print)
    '''),
    md('''
    ## 3 · Gerbang data
    Setiap baris harus `PASS` (atau `INFO`). Satu `FAIL` menghentikan notebook; tidak ada model yang dilatih sebelum semua gerbang lolos.
    '''),
    code('''
    bundle = sources.build_bundle(frozen=False)
    gates = checks.data_gates(bundle)
    display(gates)
    checks.assert_gates(gates)
    '''),
    code('''
    A = bundle.antam
    m = bundle.meta["antam"]
    print(f"Hari kerja Antam (Senin-Jumat, ada harga): {len(A):,}  ({A.index[0].date()} s.d. {A.index[-1].date()})")
    print(f"Baris mentah {m['rows_raw']:,}; tanggal mentah {m['dates_raw']:,}; tanggal akhir pekan dibuang {m['weekend_dates_dropped']:,}")
    print(f"Tanggal tanpa jam (00:00:00, dianggap 08.30): {m['undated_dates']:,} ({100 * m['undated_share']:.1f} %)")
    print(f"Hari dengan stempel jam pertama di luar 06.30-16.00: {m['out_of_range_dates']:,}")
    print("Hash data:", bundle.data_hash)
    '''),
    md("## 4 · Bekukan data"),
    code('''
    frozen = sources.freeze(log=print)
    '''),
    md('''
    ## 5 · Templat spot-check Antam
    Notebook 02 membandingkan 10 tanggal acak dengan grafik harga resmi Antam (toleransi 0,1 %). Buka berkas yang dibuat sel di bawah, isi kolom `official_price` dari grafik resmi Antam (logammulia.com/harga-emas, tab **Harga Beli**; atur Dari dan Sampai di sekitar tanggalnya, lalu arahkan kursor ke titiknya; angka boleh ditulis `2450000` atau `2.450.000`), simpan tetap sebagai CSV, lalu lanjut.
    '''),
    code('''
    path = prep.prepare_spot_check(bundle)
    t = pd.read_csv(path)
    print(t.to_string(float_format=lambda v: f"{v:,.0f}"))
    '''),
    md("**Berikutnya:** isi `official_price` (kecuali mode sintetis), lalu jalankan notebook `01_pilot0`."),
]

# ---------------------------------------------------------------------------------------------
NB["01_pilot0"] = [
    md('''
    # 01 · Pilot 0: jam informasi, JISDOR, dan target jurnal

    **Tujuan.** Sebelum satu model pun dilatih, memastikan tiga hal memakai baris latih dan validasi saja (baris uji tidak pernah dibaca):

    1. **Jam Antam benar.** Return harian Antam dikorelasikan dengan tiga sesi emas dunia. Antam harus paling cocok dengan sesi AS terakhir yang lahir sebelum pembaruan pertama Antam hari itu. Bila paling cocok dengan sesi lain, label tanggal Antam digeser satu hari kerja (paling banyak dua percobaan) lalu diperiksa ulang; bila tetap tidak terjelaskan, notebook berhenti.
    2. **Tanggal JISDOR benar.** JISDOR dibandingkan dengan kurs USDIDR Yahoo pada selisih hari −1, 0, +1; lolos bila paling cocok pada selisih 0.
    3. **Stempel jam wajar.** Bagian hari dengan stempel pembaruan pertama di luar 06.30–16.00 tidak boleh melebihi 10 % dari hari berstempel (dihitung sampai akhir validasi); bila lebih, ada masalah zona waktu dan notebook berhenti.

    Setelah ketiganya lolos, **jam dikunci**. Rasio MSE desain 5 terhadap desain 2 (h = 1; median ElasticNet, LightGBM, HistGB; bagian validasi; selang 95 % bootstrap blok) menentukan target jurnal: batas atas ≤ 0,70 → Scopus Q2; ≤ 0,90 → Scopus Q3; di atas itu → SINTA 2 (cadangan Q3 bila hasil negatif ditulis dengan kuat). Ini rencana, bukan janji.

    **Keluaran.** `outputs/pilot0/` (`pilot0.json`, `clock_fix.json` terkunci, `stamp_outliers.csv`), `outputs/checks/pilot0_gates.json`, gambar `fig16_pilot0.png`.
    '''),
    HEADER,
    code('''
    from src import pilot0, plots
    res = pilot0.run_pilot0(log=print)
    '''),
    code('''
    print("Percobaan jam :", len(res["history"]), "| jam yang dipakai:", res["history"][-1]["clock_fix"])
    print("Lead-lag Antam vs sesi emas dunia:", {k: round(v, 3) for k, v in res["lead_lag"]["correlations"].items()}, "-> terbaik:", res["lead_lag"]["best"])
    print("JISDOR vs USDIDR Yahoo (selisih hari):", {k: round(v, 3) for k, v in res["jisdor_lag"]["correlations"].items()}, "-> terbaik:", res["jisdor_lag"]["best_lag"])
    print("Stempel di luar 06.30-16.00:", res["stamps"])
    r = res["ratio"]
    print(f"Rasio MSE desain 5 vs 2 (h=1, validasi): {r['median_ratio']:.3f}  (95 % CI {r['lo']:.3f} .. {r['hi']:.3f}; {r['n_validation']} titik validasi)")
    print("Target jurnal:", res["tier"]["target"], "| cadangan:", res["tier"]["backup"])
    print(res["tier"]["reading"])
    show(plots.fig_pilot0(res))
    stop_if(not res["gates_passed"], "Gerbang Pilot 0 tidak lolos. Jangan lanjut; baca pesan di atas dan berkas di outputs/pilot0/.")
    '''),
    md("**Berikutnya:** `02_designs_and_checks`."),
]

# ---------------------------------------------------------------------------------------------
NB["02_designs_and_checks"] = [
    md('''
    # 02 · Desain dan pemeriksaan integritas

    **Tujuan.** Membangun enam desain informasi (waktu × isi) lalu membuktikan bahwa tidak ada nilai yang dipakai sebelum waktunya:

    - **Audit kelahiran**: setiap nilai eksternal yang dipakai sebuah desain harus lahir sekurangnya 30 menit sebelum batas waktu desain itu.
    - **Uji mutasi**: nilai eksternal yang lahir sesudah batas diubah secara acak; fitur desain tidak boleh berubah sedikit pun (5 posisi, keenam desain).
    - **Keselarasan plasebo**: desain 6 memakai emas dunia yang digeser 20 hari kerja Antam.
    - Tabel pembagian data (70/10/20 dengan jarak h hari di setiap batas) dan porsi hari berharga datar.
    - **Spot-check Antam**: 10 tanggal acak dibandingkan dengan grafik harga resmi Antam (toleransi 0,1 %). *Langkah manual:* isi kolom `official_price` di `data/raw/antam_spot_check.csv`, simpan, lalu jalankan notebook ini.

    Tidak ada model yang dilatih sebelum semua syarat ini lolos.

    **Keluaran.** `outputs/tables/table_design_overview.csv`, `table_birth_audit.csv`, `table_mutation_test.csv`, `table_splits.csv`, `table_flat_price_share.csv`, `outputs/checks/*.json`, gambar `fig01_information_timeline.png`.
    '''),
    HEADER,
    code('''
    from src import checks, prep, plots, runner
    ctx = runner.Ctx()
    sc = prep.run_spot_check(ctx)
    dsg = prep.run_design_checks(ctx)
    '''),
    code('''
    display(dsg["overview"])
    display(dsg["splits"])
    display(dsg["flat_price"])
    show(plots.fig_information_timeline())
    '''),
    code('''
    stop_if(sc["status"] != "passed",
            "Spot-check Antam belum lolos (status: %s; %s). Bila status pending: isi kolom official_price di %s dari grafik "
            "harga resmi Antam (angka boleh 2450000 atau 2.450.000), simpan tetap sebagai CSV, lalu jalankan ulang notebook ini. "
            "Bila status failed: cocokkan angka yang Anda ketik dengan tabel di atas; selisih di atas 0,1 %% berarti berkas "
            "Antam harus ditinjau sebelum run dilanjutkan." % (sc["status"], sc.get("reason", ""), checks.spot_check_path()))
    stop_if(not dsg["passed"], "Pemeriksaan desain gagal; lihat baris FAILED di atas.")
    checks.require_checks(ctx)
    print("Semua syarat lolos. Boleh lanjut ke notebook 03.")
    '''),
    md("**Berikutnya:** `03_mossa_dpformer`."),
]

# ---------------------------------------------------------------------------------------------
NB["03_mossa_dpformer"] = [
    md('''
    # 03 · MOSSA untuk DPformer

    MOSSA (Sparrow Search yang disederhanakan; populasi 20, paling banyak 100 iterasi, 10 epoch per evaluasi) mencari laju belajar dan peluruhan bobot DPformer. Fitness = MSE return validasi pada h = 20. Dijalankan untuk desain 1 dan 2; desain 3–5 memakai hasil desain 2. Hanya DPformer yang dituning; semua model lain memakai pengaturan dasar tetap.

    Titik simpan ditulis setiap iterasi: bila terhenti atau dihentikan, jalankan sel yang sama lagi dan pencarian dilanjutkan.

    **Keluaran.** `outputs/tuning/mossa_d1.json`, `mossa_d2.json`, gambar `fig15_mossa_search.png`.
    '''),
    HEADER,
    code('''
    from src import checks, plots, runner
    from src.common import read_json
    ctx = runner.Ctx()
    checks.require_checks(ctx)
    for d in C.MOSSA_DESIGNS:
        runner.run_mossa(ctx, d, log=print)
    '''),
    code('''
    res = {d: read_json(runner.mossa_path(d)) for d in C.MOSSA_DESIGNS}
    display(pd.DataFrame([{"design": d, "lr": r["lr"], "wd": r["wd"], "best_validation_mse": r["best_fit"],
                           "iterations": r["iterations_run"], "evaluations": r["n_evaluations"],
                           "stopped_early": r["stopped_early"]} for d, r in res.items()]))
    show(plots.fig_mossa(res))
    '''),
    md("**Berikutnya:** `04_run_ml_structural`."),
]

# ---------------------------------------------------------------------------------------------
NB["04_run_ml_structural"] = [
    md('''
    # 04 · Melatih sepuluh model ML dan formula Struktural

    Sepuluh model ML × enam desain, ditambah Structural × desain 3 dan 5, untuk setiap horizon h ∈ {1, 5, 10, 20, 30}: **310 sel** pada mode penuh. Hiperparameter ML tetap (tidak pernah dituning pada data uji). Setiap sel menulis berkasnya sendiri; bila terhenti, jalankan sel yang sama lagi dan hanya sel yang belum selesai yang dikerjakan.

    **Keluaran.** `outputs/cells/main/*.json` dan `outputs/preds/main/*.npz`.
    '''),
    HEADER,
    code('''
    from src import checks, runner
    ctx = runner.Ctx()
    checks.require_checks(ctx)
    cells = [c for c in runner.main_cells() if c.family in ("ML", "Structural")]
    out = runner.run_cells(cells, ctx, log=print)
    st = runner.status(cells, ctx)
    print(st)
    stop_if(bool(out["failed"]), f"{len(out['failed'])} sel gagal; lihat outputs/cells/failed/*.json, perbaiki penyebabnya, lalu jalankan sel ini lagi.")
    stop_if(st["todo"] > 0, f"{st['todo']} sel belum selesai; jalankan sel ini lagi.")
    '''),
    md("**Berikutnya:** `05_run_dl`."),
]

# ---------------------------------------------------------------------------------------------
NB["05_run_dl"] = [
    md('''
    # 05 · Melatih sebelas model DL

    Sebelas model DL × lima desain × lima horizon: **275 sel** pada mode penuh. Ini langkah terpanjang pada run utama. Setiap sel ditulis begitu selesai, sehingga langkah ini aman dihentikan (Interrupt) dan dilanjutkan dengan menjalankan sel yang sama lagi.

    Untuk membatasi waktu per sesi, isi `MAX_MINUTES` (misalnya 180): sel berhenti rapi setelah batas itu dan notebook berhenti dengan pesan "belum selesai". Jalankan lagi untuk melanjutkan.

    **Keluaran.** `outputs/cells/main/*.json` dan `outputs/preds/main/*.npz`.
    '''),
    HEADER,
    code('''
    from src import checks, runner
    MAX_MINUTES = None          # contoh: 180 -> berhenti setelah 3 jam; jalankan sel ini lagi untuk melanjutkan
    ctx = runner.Ctx()
    checks.require_checks(ctx)
    cells = [c for c in runner.main_cells() if c.family == "DL"]
    out = runner.run_cells(cells, ctx, max_seconds=None if MAX_MINUTES is None else 60 * MAX_MINUTES, log=print)
    st = runner.status(cells, ctx)
    print(st)
    stop_if(bool(out["failed"]), f"{len(out['failed'])} sel gagal; lihat outputs/cells/failed/*.json, perbaiki penyebabnya, lalu jalankan sel ini lagi.")
    stop_if(st["todo"] > 0, f"Belum selesai: {st['todo']} sel tersisa. Jalankan sel ini lagi untuk melanjutkan.")
    '''),
    md("**Berikutnya:** `06_main_analysis`."),
]

# ---------------------------------------------------------------------------------------------
NB["06_main_analysis"] = [
    md('''
    # 06 · Analisis utama

    Semua angka dihitung dari prediksi tersimpan. Seluruh pengujian dan peringkat memakai kuadrat galat return h-hari; MAE, RMSE, sMAPE, dan MAPE pada ruang harga bersifat deskriptif.

    - Metrik per sel (21 model × desain × horizon), peringkat gabungan ML+DL, hanya DL, dan hanya ML (permintaan Bu Yuni), juara per tampilan, kesepakatan antartampilan, porsi DL di sepuluh besar.
    - Efek waktu dan isi: rasio MSE per model, DM-HLN satu sisi, koreksi Benjamini–Hochberg (q = 0,05) per pasangan desain dan horizon, Clark–West sebagai pelengkap, selang bootstrap blok.
    - Model Confidence Set (Tmax, α = 0,10) untuk tampilan gabungan, DL, ML, dan gabungan + Structural.
    - Penguraian varians (desain × model), plasebo (desain 6 vs 4), formula Structural, dan **keputusan terkunci** (Q1, Q2, Q3).

    Model perwakilan (DPformer, DL terbaik selain DPformer, ML terbaik) dipilih dari MSE **validasi** desain 5; data uji tidak dibaca untuk pemilihan ini.

    **Keluaran.** `outputs/tables/*.csv`, `decisions.json`, `representatives.json`, gambar `fig01`–`fig09`, `fig14`, `fig17`, `fig18`.
    '''),
    HEADER,
    code('''
    from src import analysis, plots, robustness, runner
    ctx = runner.Ctx()
    store = runner.Store(ctx)
    reps = robustness.ensure_representatives(store, log=print)
    res = analysis.run_main_analysis(store, log=print)
    '''),
    md("## Keputusan terkunci"),
    code('''
    display(read_table("table_decisions.csv"))
    display(read_table("table_effects_summary.csv"))
    '''),
    md("## Peringkat: gabungan, DL saja, ML saja"),
    code('''
    ch = read_table("table_champions.csv")
    display(ch[ch.horizon.isin([1, 5])].pivot_table(index=["design", "horizon"], columns="view", values="champion", aggfunc="first"))
    display(read_table("table_family_share_top.csv"))
    display(read_table("table_view_agreement.csv"))
    display(read_table("table_mcs_sizes.csv").drop(columns="members"))
    '''),
    md("## Gambar"),
    code('''
    figs = plots.make_main_figures(res, store)
    show_many(figs, width=820)
    '''),
    md("**Berikutnya:** `07_walk_forward`."),
]

# ---------------------------------------------------------------------------------------------
NB["07_walk_forward"] = [
    md('''
    # 07 · Walk-forward

    Jendela membesar: enam blok uji berurutan masing-masing 260 hari kerja pada akhir sampel; setiap lipatan melatih ulang model dengan semua data sebelum bloknya (10 % terakhir bagian itu menjadi validasi).

    - Sepuluh model ML × desain 2–5 × h = 1 × enam lipatan = **240 sel**.
    - Tiga model perwakilan pada desain 5 × h ∈ {5, 20} × enam lipatan = **36 sel** DL/ML.

    Total **276 sel** pada mode penuh. Aman dihentikan dan dilanjutkan; `MAX_MINUTES` membatasi waktu per sesi.

    **Keluaran.** `outputs/cells/wf/*.json`, `outputs/preds/wf/*.npz`.
    '''),
    HEADER,
    code('''
    from src import checks, robustness, runner
    MAX_MINUTES = None
    ctx = runner.Ctx()
    checks.require_checks(ctx)
    store = runner.Store(ctx)
    reps = robustness.ensure_representatives(store, log=print)
    cells = runner.wf_cells(reps)
    out = runner.run_cells(cells, ctx, max_seconds=None if MAX_MINUTES is None else 60 * MAX_MINUTES, log=print)
    st = runner.status(cells, ctx)
    print(st)
    stop_if(bool(out["failed"]), f"{len(out['failed'])} sel gagal; lihat outputs/cells/failed/*.json.")
    stop_if(st["todo"] > 0, f"Belum selesai: {st['todo']} sel tersisa. Jalankan sel ini lagi untuk melanjutkan.")
    '''),
    md("**Berikutnya:** `08_seeds_sensitivity`."),
]

# ---------------------------------------------------------------------------------------------
NB["08_seeds_sensitivity"] = [
    md('''
    # 08 · Seed tambahan dan sensitivitas harga Antam

    - **Seed**: enam model DL (DPformer, GRU, GRU-Attention, LSTM-Attention, DLinear, NLinear) × desain 4 dan 5 × lima horizon × seed tambahan 43–46 = **240 sel**. Keputusan jumlah seed ditulis **sekali dan sebelum** seed dijalankan (`outputs/logs/seed_decision.json`): dengan `SEED_BUDGET_HOURS = None` (bawaan) keempat seed dijalankan; bila Anda mengisi angka di `src/config.py`, perkiraan waktu dari rerata sel DL utama menentukan apakah dipakai dua seed cadangan (43 dan 44).
    - **Sensitivitas**: sepuluh model ML × desain 4 dan 5 × lima horizon, memakai harga Antam **pembaruan terakhir** hari itu (bukan yang pertama) = **100 sel**.

    Aman dihentikan dan dilanjutkan; `MAX_MINUTES` membatasi waktu per sesi.

    **Keluaran.** `outputs/cells/seed|sens/*.json`, `outputs/preds/seed|sens/*.npz`, `outputs/logs/seed_decision.json`.
    '''),
    HEADER,
    code('''
    from src import checks, robustness, runner
    MAX_MINUTES = None
    ctx = runner.Ctx()
    checks.require_checks(ctx)
    seed_info = robustness.decide_seeds(log=print)
    cells = runner.sens_cells() + runner.seed_cells(seed_info["seeds_extra"])
    out = runner.run_cells(cells, ctx, max_seconds=None if MAX_MINUTES is None else 60 * MAX_MINUTES, log=print)
    st = runner.status(cells, ctx)
    print(st)
    stop_if(bool(out["failed"]), f"{len(out['failed'])} sel gagal; lihat outputs/cells/failed/*.json.")
    stop_if(st["todo"] > 0, f"Belum selesai: {st['todo']} sel tersisa. Jalankan sel ini lagi untuk melanjutkan.")
    '''),
    md("**Berikutnya:** `09_robustness_figures`."),
]

# ---------------------------------------------------------------------------------------------
NB["09_robustness_figures"] = [
    md('''
    # 09 · Ketahanan: tabel dan gambar

    Walk-forward (aturan: median rasio di bawah ambang pada sedikitnya 5 dari 6 lipatan), seed (rasio 5 vs 4 di bawah 1 pada setiap seed untuk sedikitnya 5 dari 6 model DL), sensitivitas harga pembaruan terakhir, dan sub-periode (paruh pertama/kedua periode uji; hari tenang/bergejolak menurut volatilitas 20 hari terhadap persentil ke-80 data latih).

    **Keluaran.** `outputs/tables/table_walk_forward_*.csv`, `table_seed_*.csv`, `table_sensitivity_last_update.csv`, `table_subperiods.csv`, gambar `fig10`–`fig13`.
    '''),
    HEADER,
    code('''
    from src import analysis, plots, robustness, runner
    ctx = runner.Ctx()
    store = runner.Store(ctx)
    LS = analysis.load_losssets(store, None, print)
    rob = robustness.run_robustness(store, LS, ctx, log=print)
    figs = plots.make_robustness_figures(rob)
    '''),
    code('''
    display(rob["walk_forward_summary"])
    display(pd.DataFrame([{"horizon": h, **v} for h, v in rob["seed_rule"]["by_horizon"].items()]))
    print(rob["seed_rule"]["rule"], "->", rob["seed_rule"]["content_effect_robust_to_seed_h1"])
    display(rob["sensitivity_last_update"].query("model == 'MEDIAN OF 10 ML'"))
    display(rob["subperiods"])
    show_many(figs, width=820)
    '''),
    md("**Berikutnya:** `10_shapley`."),
]

# ---------------------------------------------------------------------------------------------
NB["10_shapley"] = [
    md('''
    # 10 · Interpretasi: nilai Shapley berkelompok

    Untuk tiga model perwakilan pada desain 5 dan h ∈ {1, 5}: nilai Shapley dihitung dengan pengambilan sampel permutasi (penaksir yang sama dengan `PermutationExplainer` milik SHAP, ditulis langsung supaya berlaku sama untuk model ML dan Keras). baris acuan interventional diambil acak dari data latih; tiga belas kelompok variabel (riwayat Antam digabung, sembilan variabel makro, GC, GLD, premium); setiap urutan juga dijalankan terbalik; jumlah kontribusi harus sama dengan f(x) − f(baris acuan) (diperiksa). Model dilatih ulang dan harus mereproduksi prediksi uji yang tersimpan (selisih dilaporkan).

    **Keluaran.** `outputs/tables/table_shapley_importance.csv`, `table_shapley_blocks.csv`, `outputs/shapley/*.npz`, gambar `fig19_shapley_importance.png`.
    '''),
    HEADER,
    code('''
    from src import checks, explain, plots, robustness, runner
    ctx = runner.Ctx()
    checks.require_checks(ctx)
    reps = robustness.load_representatives()
    stop_if(reps is None, "Model perwakilan belum dipilih; jalankan notebook 06 terlebih dahulu.")
    tab = explain.run_explain(ctx, reps, log=print)
    '''),
    code('''
    show(plots.fig_shapley(tab))
    display(read_table("table_shapley_blocks.csv"))
    display(tab.sort_values(["model", "horizon", "rank"]).head(24))
    '''),
    md("**Berikutnya:** `11_summary`."),
]

# ---------------------------------------------------------------------------------------------
NB["11_summary"] = [
    md('''
    # 11 · Ringkasan hasil

    Menulis `outputs/RESULTS_SUMMARY.md` (angka dan keputusan terkunci saja, tanpa tafsir tambahan) dan `outputs/all_tables.xlsx` (satu lembar per tabel).
    '''),
    HEADER,
    code('''
    from IPython.display import Markdown
    from src import summary
    p = summary.write_summary()
    x = summary.write_workbook()
    display(Markdown(open(p, encoding="utf-8").read()))
    '''),
    md("**Berikutnya:** `12_final_integrity`."),
]

# ---------------------------------------------------------------------------------------------
NB["12_final_integrity"] = [
    md('''
    # 12 · Integritas akhir

    Pemeriksaan mekanis terakhir dari berkas di disk: catatan dan hash (Pilot 0, spot-check, pemeriksaan desain, jam terkunci, MOSSA); semua sel lengkap, terkini, tanpa kegagalan; tanggal uji identik antarsel; **rekomputasi independen** tabel utama dari prediksi mentah (selisih harus nol); semua tabel dan gambar ada; judul kolom tabel hanya ASCII berbahasa Inggris; tidak ada tabel yang menyebut metode di luar eksperimen; refit Shapley mereproduksi prediksi tersimpan.

    Satu `FAIL` berarti hasil belum boleh dipakai sebelum penyebabnya ditemukan.

    **Keluaran.** `outputs/tables/table_final_integrity.csv`, `table_recompute_check.csv`, `outputs/FINAL_INTEGRITY.json` (termasuk versi pustaka dan hash).
    '''),
    HEADER,
    code('''
    from src import integrity, runner, summary
    ctx = runner.Ctx()
    res = integrity.run_final_integrity(ctx, log=print)
    '''),
    code('''
    display(res["table"])
    summary.write_summary()
    summary.write_workbook()
    stop_if(not res["passed"], "INTEGRITAS GAGAL: baca baris FAIL di tabel di atas; hasil belum boleh dipakai.")
    print("Semua pemeriksaan lolos. Hash data:", res["manifest"]["data_hash"], "| hash konfigurasi:", res["manifest"]["config_hash"])
    '''),
    md("**Selesai.** Hasil ada di `outputs/` (`RESULTS_SUMMARY.md`, `all_tables.xlsx`, `tables/`, `figures/`)."),
]


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    for name in sorted(os.listdir(OUT)):
        if name.endswith(".ipynb"):
            os.remove(os.path.join(OUT, name))
    for name, cells in NB.items():
        nb = nbf.v4.new_notebook()
        nb.cells = cells
        nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}}
        nbf.validate(nb)
        nbf.write(nb, os.path.join(OUT, name + ".ipynb"))
        print("written", name)


if __name__ == "__main__":
    sys.exit(main())
