# Peramalan harga emas Antam: waktu × isi informasi

Paket eksperimen akhir skripsi S1 Teknik Informatika (UNESA). Seluruh eksperimen dijalankan **manual dari notebook pertama sampai terakhir**. Paket ini dikirim **tanpa hasil, tanpa bobot model, dan tanpa unduhan**; satu-satunya data di dalamnya adalah seri harga Antam dari grafik resmi (`data/raw/antam/`), karena seri itu tidak dapat diunduh otomatis. Rancangan lengkap dan aturan keputusan terkunci ada di dokumen "Rancangan Eksperimen Fiks: Peramalan Harga Emas Antam"; README ini hanya ringkasan cara menjalankan.

## 1. Pertanyaan

Return h-hari harga emas Antam (h = 1, 5, 10, 20, 30 hari kerja) diramal oleh 21 model (11 deep learning, 10 machine learning) dan satu formula struktural. Desainnya dua sumbu:

- **Waktu** — kapan peramal berhenti membaca informasi. **W1**: 30 menit setelah pembaruan pertama harga Antam hari d. **W2**: pukul 06.00 WIB pada hari kerja Antam berikutnya.
- **Isi** — informasi apa yang boleh dibaca. **I0**: riwayat harga Antam. **I1** = I0 + 9 variabel makro (IHSG, JISDOR, suku bunga BI, S&P 500, DXY, VIX, imbal hasil UST 10 tahun, imbal hasil riil 10 tahun, Fed funds bulanan). **I2** = I1 + emas dunia (GC=F, GLD) + premium Antam terhadap harga emas dunia dalam rupiah.

Tiga pertanyaan, semuanya model-lawan-model (tanpa model pembanding kosong):

1. **Waktu (Q1)** — apakah informasi sampai 06.00 WIB hari kerja berikutnya memperbaiki ramalan dibanding berhenti 30 menit setelah pembaruan pertama?
2. **Isi (Q2)** — apakah makro + emas dunia memperbaiki ramalan dibanding makro saja?
3. **Model (Q3)** — apakah formula struktural sederhana (return emas dunia, return kurs, dan premium) bersaing dengan model kompleks?

Permintaan Bu Yuni ikut tercakup: peringkat **gabungan ML+DL, hanya DL, dan hanya ML**; kontribusi yang bersih (tiga pertanyaan di atas); dan percobaan ulang dengan indikator makro tambahan.

## 2. Enam desain

| Desain | Waktu | Isi | Model |
|---|---|---|---|
| 1 | W1 | I0 | 21 model |
| 2 | W1 | I1 | 21 model |
| 3 | W1 | I2 | 21 model + Structural |
| 4 | W2 | I1 | 21 model |
| 5 | W2 | I2 | 21 model + Structural |
| 6 | W2 | I2, tetapi emas dunia digeser 20 hari kerja Antam (plasebo) | 10 model ML |

**Aturan jam.** Sebuah nilai eksternal boleh dipakai hanya bila *lahir + 30 menit ≤ batas waktu desain*; yang dipakai adalah nilai terakhir yang lahir. Jam lahir (WIB): IHSG 16.00; JISDOR 16.15; suku bunga BI 17.00; seri AS (S&P 500, DXY, VIX, GC, GLD, UST, imbal hasil riil) 17.00 New York dikonversi ke WIB (04.00 atau 05.00 hari berikutnya); Fed funds tanggal 5 bulan berikutnya pukul 17.00. Stempel Antam tanpa jam (00:00:00) atau di luar 06.30–16.00 dianggap diumumkan 08.30 dan ditandai. *Hari kerja Antam* = tanggal Senin–Jumat yang punya harga di berkas (3.915 hari pada seri grafik resmi, 2 November 2010 sampai 3 Agustus 2026). Audit kelahiran dan uji mutasi (notebook 02) membuktikan aturan ini dipatuhi.

## 3. Persiapan

- Python 3.13 (diuji), lalu `pip install -r requirements.txt`. TensorFlow/Keras dipakai untuk model DL; di Windows, `tzdata` wajib (tercantum di requirements).
- Taruh **berkas manual** (sebelum notebook 00):
  - `data/raw/antam/Antam_official_chart.csv` — seri harga Antam dari grafik resmi logammulia.com (tab Harga Beli), dibuat oleh `tools/convert_official_capture.py` dari `data/raw/antam/official_chart_capture_2026-11-22.json`. Keduanya ikut paket tambalan; asal-usul, pengubahan, dan pemeriksaannya ada di `data/raw/antam/README.md`.
  - `data/raw/bis/<ekspor>.csv` — ekspor BIS suku bunga kebijakan Indonesia (format lebar, harian).
  - Opsional `data/raw/jisdor/` — tabel JISDOR dari situs Bank Indonesia (tombol Unduh, berkas `.xlsx` atau `.xls`), hanya bila skrip unduhan JISDOR gagal. Berkas dibaca apa adanya; urutan hari/bulan pada tanggalnya ditentukan dari seluruh isi berkas (Excel Bank Indonesia menulis `5/20/2013`: bulan, hari, tahun), dan berkas yang memuat kedua urutan ditolak.
  - Opsional `data/raw/fred/` — CSV FRED (DGS10, DFII10, FEDFUNDS) yang diunduh lewat browser, hanya bila ketiga jalur otomatis gagal. Nama berkas bebas; seri dikenali dari isinya.
- Yahoo Finance dan FRED diunduh otomatis oleh notebook 00. FRED dicoba lewat tiga jalur (CSV situs, CSV lewat sambungan langsung tanpa proksi sistem, daftar teks). Bila ketiganya gagal, notebook mencetak tautan unduhan dan berhenti; berkas yang Anda simpan di `data/raw/fred/` dipakai pada eksekusi berikutnya. Apa pun jalurnya, berkas yang tersimpan sama (jendela sampel yang sama), jadi sidik data tidak bergantung pada jalur. Bila sebuah sumber gagal, notebook berhenti dan **tidak** mengganti sumber secara diam-diam.
- **Spot-check Antam (manual):** notebook 00 membuat `data/raw/antam_spot_check.csv` berisi 10 tanggal acak. Isi kolom `official_price` dari grafik harga resmi Antam (toleransi 0,1 %): buka [logammulia.com/harga-emas](https://logammulia.com/harga-emas), pilih tab **Harga Beli** (harga yang dibayar pembeli; tab Harga Jual adalah harga beli kembali oleh Antam), isi kolom Dari dan Sampai dengan beberapa hari di sekitar tanggal yang dicari, lalu arahkan kursor ke titik yang bertanggal sama. Angka boleh ditulis `2450000` atau `2.450.000`, dan berkas boleh disunting di Excel selama disimpan tetap sebagai CSV (titik-koma dan tanggal ala Indonesia terbaca). Berkas Antam proyek berasal dari grafik yang sama, jadi pemeriksaan ini menguji kesejajaran tanggal dan pembacaan, bukan sumbernya. Lalu jalankan notebook 02.

## 4. Urutan notebook

Jalankan berurutan; setiap notebook berdiri sendiri (membaca hasil langkah sebelum itu dari disk) dan memeriksa syaratnya sendiri.

| No | Notebook | Isi | Sel (mode penuh) |
|---|---|---|---|
| 00 | `00_data_and_freeze` | berkas manual, unduhan, gerbang data, pembekuan berhash, templat spot-check | – |
| 01 | `01_pilot0` | uji jam Antam, tanggal JISDOR, stempel jam; kunci jam; rasio desain 5 vs 2 pada validasi → target jurnal | – |
| 02 | `02_designs_and_checks` | enam desain, audit kelahiran, uji mutasi, plasebo, spot-check Antam | – |
| 03 | `03_mossa_dpformer` | MOSSA untuk DPformer (desain 1 dan 2) | 2 pencarian |
| 04 | `04_run_ml_structural` | 10 model ML × 6 desain + Structural × desain 3 dan 5, 5 horizon | 310 |
| 05 | `05_run_dl` | 11 model DL × 5 desain × 5 horizon | 275 |
| 06 | `06_main_analysis` | metrik, peringkat tiga tampilan, efek waktu/isi, MCS, varians, plasebo, Structural, keputusan terkunci, gambar | – |
| 07 | `07_walk_forward` | 6 blok × 260 hari, latih ulang tiap blok | 276 |
| 08 | `08_seeds_sensitivity` | seed tambahan (DL) dan harga pembaruan terakhir (ML) | 240 + 100 |
| 09 | `09_robustness_figures` | tabel dan gambar ketahanan, sub-periode | – |
| 10 | `10_shapley` | nilai Shapley berkelompok untuk tiga model perwakilan | – |
| 11 | `11_summary` | `RESULTS_SUMMARY.md` dan `all_tables.xlsx` | – |
| 12 | `12_final_integrity` | pemeriksaan akhir + rekomputasi independen | – |

Total **1.201 sel** pelatihan pada mode penuh (585 utama, 276 walk-forward, 240 seed, 100 sensitivitas). Notebook 05, 07, dan 08 adalah yang panjang; masing-masing punya `MAX_MINUTES` untuk membatasi waktu per sesi.

**Perkiraan waktu.** Ini urutan besar, bukan janji: waktu diukur untuk satu sel per model pada data sintetis ukuran penuh di mesin uji dengan 2 CPU tanpa GPU, lalu dikalikan jumlah sel. Laptop Anda bisa lebih cepat atau lebih lambat; pada data nyata, *early stopping* bisa berhenti lebih awal atau lebih lambat. Semua langkah panjang bisa dihentikan dan dilanjutkan (sel yang selesai tidak dihitung ulang).

| Langkah | Notebook | Perkiraan di mesin 2 CPU |
|---|---|---|
| Data, Pilot 0, desain, uji | 00–02 | di bawah 30 menit (unduhan bergantung internet) |
| MOSSA DPformer, desain 1 dan 2 | 03 | sekitar 3–10 jam **per desain** (satu evaluasi ≈ 18 detik; 600–2.000 evaluasi, berhenti dini bila tak membaik 20 iterasi; dapat dihentikan dan dilanjutkan dari checkpoint) |
| ML dan Structural (310 sel) | 04 | sekitar 15–30 menit |
| DL utama (275 sel) | 05 | sekitar 3–5 jam (per sel: 11–190 detik, BiLSTM dan LSTM paling memakan waktu) |
| Analisis utama | 06 | beberapa menit |
| Walk-forward (276 sel) | 07 | sekitar 1 jam |
| Seed tambahan (240 sel) dan sensitivitas (100 sel ML) | 08 | sekitar 1,5 jam; bila diturunkan ke 2 seed (120 sel) sekitar 45 menit |
| Ketahanan, Shapley, ringkasan, pemeriksaan akhir | 09–12 | sekitar 30 menit |

Total kira-kira **13–30 jam mesin**, hampir semuanya MOSSA dan DL utama. Rencanakan beberapa sesi: jalankan notebook 03 semalaman, lalu 05, lalu sisanya. Secara bawaan keempat seed tambahan dijalankan (`SEED_BUDGET_HOURS = None` di `src/config.py`). Bila Anda mengisi anggaran jam, keputusan turun ke 2 seed dihitung dari waktu rata-rata sel DL pada run utama (bukan dari hasil efek) dan ditulis ke `outputs/logs/seed_decision.json` sebelum run seed dimulai.

## 5. Mode uji (tanpa data nyata)

Cara termudah di semua sistem (Windows, macOS, Linux): dari folder proyek, dengan lingkungan Python yang sudah dipasangi `requirements.txt`, jalankan

```
python run_quick.py
```

Skrip ini menjalankan notebook 00–12 berurutan di mode uji, berhenti di notebook yang gagal, dan menulis salinan bernotebook ke `executed_quick/`. Boleh dijalankan dari folder mana pun; setiap pemanggilan mulai dari nol (folder ujinya dihapus lalu dibuat ulang), dan notebook dipaksa memakai Python yang menjalankan skrip itu. Berhasil bila dua baris terakhir tercetak: `INTEGRITAS LULUS ...` dan `RANTAI SELESAI ...`. Folder `data_synthetic/`, `outputs_synthetic_quick/`, dan `executed_quick/` boleh dihapus sesudahnya.

Bila ingin menjalankan notebook satu per satu di Jupyter atau VS Code, atur dua variabel lingkungan **sebelum** membuka Jupyter (di VS Code: sebelum menjalankan `code .` dari jendela yang sama, dan tutup jendela itu setelah selesai supaya run sungguhan tidak ikut mode uji):

```
PowerShell :  $env:TA_QUICK="1"; $env:TA_SYNTHETIC="1"; jupyter lab
cmd        :  set TA_QUICK=1 & set TA_SYNTHETIC=1 & jupyter lab
bash/zsh   :  TA_QUICK=1 TA_SYNTHETIC=1 jupyter lab
```

- `TA_SYNTHETIC=1` memakai dunia data sintetis (folder `data_synthetic/`, `outputs_synthetic*/`); `TA_QUICK=1` memakai 1.300 hari, horizon 1 dan 5, anggaran kecil. Seluruh rantai notebook 00–12 selesai dalam sekitar 10–15 menit (diukur dari nol di mesin 2 CPU). Setiap gambar dan ringkasan ditandai "SYNTHETIC / QUICK — bukan hasil". Jangan pernah memakai angkanya.
- `python tests/selftest.py` menjalankan uji kode cepat (statistik, jam informasi, Shapley, pembaca berkas FRED, desain, sel, deteksi sel basi) di folder terpisah; setiap pemanggilan mulai dari nol, jadi boleh diulang kapan pun. Hasil yang benar: `SELF-TEST PASSED`.
- Mode uji tidak menyentuh `data/` maupun `outputs/`.

## 6. Hal yang menghentikan eksperimen (gerbang)

Tidak ada model yang dilatih bila salah satu ini gagal, dan setiap pesan galat menyebut penyebab dan langkah perbaikannya:

1. Gerbang data (notebook 00): cakupan tanggal, duplikat, rentang harga wajar, lonjakan harian, korelasi GC–GLD ≥ 0,90, dan lain-lain. Celah antartanggal Antam boleh sampai 14 hari kalender (libur bersama Idul Fitri menutup penjualan sampai 13 hari; semua celah di atas 7 hari dicetak sebagai daftar). JISDOR diperiksa dari 20 Mei 2013 (hari pertama seri ini), tidak boleh berubah lebih dari 8 % dalam sehari, dan levelnya harus selaras dengan USDIDR=X Yahoo (paling banyak 3 % tanggal bersama yang selisihnya di atas 3 %); pemeriksaan terakhir ini menangkap tanggal yang terbaca terbalik.
2. Pilot 0 (notebook 01): lead–lag Antam terhadap sesi emas dunia, tanggal JISDOR, porsi stempel di luar 06.30–16.00 (≤ 10 % dari hari berstempel sampai akhir validasi).
3. Desain (notebook 02): audit kelahiran, uji mutasi di 5 posisi untuk keenam desain, keselarasan plasebo, dan spot-check Antam.
4. Hash: data beku, konfigurasi, desain, jam terkunci, dan hasil MOSSA harus cocok dengan setiap sel; sel yang tidak cocok dianggap basi dan dihitung ulang.
5. Integritas akhir (notebook 12): jumlah sel, rekomputasi independen, kelengkapan keluaran.

## 7. Evaluasi dan keputusan (ringkas)

- Pembagian kronologis 70/10/20 atas origin yang punya target, dengan jarak h hari di setiap batas. Target = return h-hari `p[t+h]/p[t] − 1`; ramalan harga = harga asal × (1 + ramalan return).
- **Semua pengujian dan peringkat memakai kuadrat galat return.** MAE, RMSE, sMAPE, MAPE pada ruang harga bersifat deskriptif.
- Uji Diebold–Mariano dengan koreksi Harvey–Leybourne–Newbold (satu sisi, lag h−1), koreksi Benjamini–Hochberg (q = 0,05) per pasangan desain dan per horizon, Clark–West sebagai pelengkap, Model Confidence Set (statistik Tmax, α = 0,10), bootstrap blok bergerak (panjang blok maks(h, 5), B = 5.000, resample yang sama untuk semua sel). Jumlah observasi independen = jumlah data uji / h dilaporkan di setiap tabel.
- **Keputusan hanya pada h = 1** (Q3: h = 1 dan 5). Q1: median rasio MSE 4 vs 2 dan 5 vs 3 < 0,95 dan sedikitnya 11 dari 21 model lolos BH. Q2: median 5 vs 4 < 0,90 dan sedikitnya 11 dari 21 lolos BH, ditambah bagian W1 (efek isi di W1 kurang dari separuh efek isi di W2). Q3: Structural ada di MCS 90 % desain 5 pada h = 1 dan 5, dan MCS berisi paling banyak 11 dari 22 model. Horizon lain dilaporkan deskriptif.
- Plasebo: desain 6 vs 4 (10 model ML, h = 1) lolos bila batas atas selang median rasio ≥ 1 (emas yang usang tidak membantu).
- Ketahanan: walk-forward (6 blok × 260 hari kerja, latih ulang), 4 seed tambahan untuk 6 model DL (aturan pengurangan ke 2 seed ditulis sekali sebelum seed jalan), harga Antam pembaruan terakhir, sub-periode (paruh uji; hari tenang/bergejolak).
- Interpretasi: nilai Shapley berkelompok (13 kelompok variabel) untuk DPformer, DL terbaik selain DPformer, dan ML terbaik (dipilih dari MSE **validasi**, bukan uji).

## 8. Melanjutkan, mengulang, mereset

- Setiap sel latih menulis berkasnya sendiri begitu selesai. Terhenti atau sengaja dihentikan (Interrupt): jalankan lagi sel yang sama; hanya sel yang belum selesai yang dikerjakan.
- Mengubah `src/config.py` mengubah hash konfigurasi dan membuat semua sel dianggap basi. Jangan ubah setelah run penuh dimulai kecuali memang ingin mengulang semuanya.
- Reset total: hapus folder `outputs/` (dan `data/frozen/` bila data diganti). Folder `data/raw/` tidak pernah ditulis ulang oleh kode, kecuali templat spot-check.

## 9. Yang belum teruji dan keterbatasan

- Skrip unduhan Yahoo, FRED, dan JISDOR (web service Bank Indonesia) serta pembaca ekspor BIS belum pernah dijalankan terhadap sumber nyata dari mesin pengembangan (tidak ada akses jaringan ke sana). Jalur cadangan manual ada (JISDOR: `data/raw/jisdor/`; FRED: `data/raw/fred/`, dengan tiga jalur otomatis sebagai langkah pertama, diuji terhadap server tiruan); notebook berhenti dengan petunjuk bila sebuah unduhan gagal.
- **Awal sampel latih.** JISDOR baru terbit sejak 20 Mei 2013. Semua desain berbagi satu pemanasan (aturan yang membuat setiap desain memakai baris yang sama), sehingga titik asal pertama yang dapat dipakai untuk SEMUA desain, termasuk I0, bergeser ke awal Juni 2013 (jendela DL sepanjang 10 hari ikut dihitung). Sampel dimulai 2 November 2010, hari pertama grafik resmi Antam. Jendela validasi dan uji dihitung dari seluruh 3.915 baris sampel (bukan dari baris yang dapat dipakai), sehingga tidak bergeser oleh pemanasan: pada h = 1, latih 2.108 hari kerja (4 Juni 2013 sampai 30 Desember 2021), validasi 390 (3 Januari 2022 sampai 21 Juli 2023), uji 782 (25 Juli 2023 sampai 31 Juli 2026). Data latih sekitar 23 % lebih sedikit dibanding bila seluruh seri dapat dipakai sejak awal sampel. Perbandingan antardesain tetap adil karena baris latihnya sama; yang berubah adalah panjang sejarah yang dipelajari model.
- Ambang celah Antam (14 hari) ditetapkan setelah melihat data nyata: celah terpanjang 13 hari, semuanya periode libur Idul Fitri. Ini pemeriksaan kualitas data, bukan pilihan model, dan daftar celahnya tercetak di notebook 00.
- **Sumber Antam.** Harga Antam berasal dari grafik resmi logammulia.com (tab Harga Beli, emas 1 gram, rupiah per gram), 2 November 2010 sampai 22 November 2026. Data titik grafik dibaca dari objek grafik di halaman, karena respons API-nya terenkripsi, lalu diubah ke format proyek oleh `tools/convert_official_capture.py` (hanya zona waktu +7 jam dan satu baris ganda persis). Pemeriksaan: sembilan pembacaan tangan dari grafik sama persis dengan berkas, dan dua berita (Viva 15 Maret 2016, Rp 560.000; Katadata 2 Januari 2020, Rp 762.000) sama dengan grafik resmi. Kompilasi pihak ketiga (Hugging Face `theonegareth/antam_historical_gold_prices` dan salinan GitHub yang cocok dengannya) tidak dipakai: harganya lebih tinggi Rp 9.000–26.500 per gram dibanding grafik resmi sebelum 18 Mei 2020 (6 dari 9 pembacaan tangan berbeda 3,2–3,8 %), dan sama sesudahnya kecuali beberapa hari terpencil. Rincian dan sifat seri (satu titik per hari pada hampir semua hari, 19,0 % hari tanpa jam, dua hari tercatat bersamaan pada Maret 2023) ada di `data/raw/antam/README.md`. Grafik adalah harga yang diumumkan Antam, bukan harga transaksi, dan seri ini bukan data resmi yang diserahkan Antam.
- Korelasi return harian GC–GLD pada data nyata 0,903 terhadap ambang 0,90 (lolos dengan selisih tipis); 66 hari anomali kontrak GC diganti dengan return GLD (selisih di atas 1,5 poin persen, `GC_GLD_ANOMALY` di `src/config.py`).
- Jam penutupan seri AS (17.00 New York) dan zona waktu stempel Antam (WIB) adalah asumsi; Pilot 0 memeriksa kecocokannya dengan data tetapi itu bukan pembuktian.
- Semua ambang keputusan adalah usulan. Periode uji sudah dikenal peneliti, jadi rancangan ini bukan pra-registrasi murni.
- Target jurnal (Scopus Q2/Q3, SINTA 2) adalah rencana berdasarkan angka Pilot 0, bukan janji.
- Rekomputasi independen di notebook 12 memeriksa konsistensi hitungan (dua implementasi terpisah memberi angka sama), bukan kebenaran konsep statistik.
- Penguraian varians dengan selang bootstrap bisa memberi selang yang tidak mengapit titik taksir bila porsi sisa sangat kecil; ini dicatat saat melaporkan.

## 10. Struktur folder

```
README.md  requirements.txt  .gitignore  run_quick.py (mode uji satu perintah)
notebooks/   13 notebook (00–12), dibangkitkan oleh tools/build_notebooks.py
src/         config (semua parameter terkunci), sources, clock, designs, splits, checks, pilot0, prep,
             models_ml, models_dl, runner, stats, analysis, robustness, explain, plots, recompute,
             integrity, summary, synthetic, jisdor, common, nb
tests/       selftest.py
tools/       build_notebooks.py, convert_official_capture.py (grafik resmi Antam → berkas proyek)
data/raw/    antam/  bis/  jisdor/  fred/   (antam/ berisi seri grafik resmi; sisanya Anda mengisinya)
```

Setelah dijalankan akan muncul `data/downloads/`, `data/frozen/`, dan `outputs/` (`tables/`, `figures/`, `cells/`, `preds/`, `pilot0/`, `tuning/`, `checks/`, `shapley/`, `logs/`, `RESULTS_SUMMARY.md`, `all_tables.xlsx`, `FINAL_INTEGRITY.json`).

Acuan model: Bao et al. (2026), *Expert Systems with Applications* 298 (DPformer).
