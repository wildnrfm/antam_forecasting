# Harga Antam: seri grafik resmi logammulia.com

Folder ini memuat satu-satunya sumber harga Antam yang dibaca proyek.

| Berkas | Isi |
|---|---|
| `Antam_official_chart.csv` | Berkas yang dibaca proyek. Kolom `Time (ms)`, `Gold Price`, `Date`; 4.981 baris; 2 November 2010 sampai 22 November 2026. Jangan disunting. |
| `official_chart_capture_2026-11-22.json` | Salinan data grafik apa adanya, diambil dari halaman pada 22 November 2026. |
| `README.md` | Catatan ini. |

## 1. Asal data

- Halaman: logammulia.com/harga-emas, tab **Harga Beli** (nama seri di grafik: "Harga Beli Emas"), emas 1 gram, harga yang dibayar pembeli, rupiah per gram. Tab Harga Jual adalah harga beli kembali oleh Antam dan tidak dipakai.
- Rentang yang diminta: Dari 1 Januari 2010, Sampai 22 November 2026. Grafik resmi baru mulai 2 November 2010 (Rp 425.500).
- Respons API grafik tidak berupa JSON yang terbaca (isinya dienkripsi), jadi tidak dipakai. Titik grafik dibaca dari objek grafik yang sudah tampil di halaman (ApexCharts, id `chart-harga-emas`) lewat Console peramban, lalu disalin tanpa diubah ke berkas `.json`. Isinya daftar satu grafik; titiknya ada di `cfg[0].data` sebagai `{x: epoch milidetik UTC, y: harga}`, dan salinan kedua angka yang sama ada di `x[0]` dan `y[0]`.
- 4.982 titik; sha256 berkas `.json`: `8809a5f616b2742dd3bb79f92f71714c513abdb1812f733ba04f8c1326df3280`.

## 2. Pengubahan ke berkas proyek

`tools/convert_official_capture.py` membuat `Antam_official_chart.csv`, dan hanya mengubah dua hal:

1. **Zona waktu.** Stempel grafik adalah epoch UTC; grafik menampilkannya dalam WIB (UTC+7). Pembaca proyek memperlakukan stempel sebagai jam dinding WIB yang ditulis seperti UTC, jadi 7 jam ditambahkan. Titik "hanya tanggal" di grafik (00:00 WIB) menjadi 00:00:00, yang oleh pembaca dianggap "jam tidak tercatat" (diasumsikan 08.30).
2. **Baris ganda.** Satu baris yang sama persis (stempel dan harga) dibuang: 4.982 titik menjadi 4.981 baris. Dua harga berbeda pada satu stempel menghentikan skrip.

Harga disalin apa adanya (bilangan bulat). Untuk membuat ulang dari folder proyek:

```
python tools/convert_official_capture.py data/raw/antam/official_chart_capture_2026-11-22.json data/raw/antam/Antam_official_chart.csv
```

sha256 keluaran yang benar: `cc6e56d01f6a3c5fd0faba0d47d1219dc29a7f37fd75f3b079cf9590682b4fab`.

## 3. Pemeriksaan

**Pembacaan tangan dari grafik** (tab Harga Beli, November 2026): sembilan tanggal terbaca, semuanya sama persis dengan berkas.

| Tanggal | Terbaca | Berkas |
|---|---|---|
| 2011-05-03 | 474.000 | 474.000 |
| 2013-01-02 | 579.200 | 579.200 |
| 2015-12-22 | 547.000 | 547.000 |
| 2016-02-23 | 563.000 | 563.000 |
| 2016-03-24 | 558.000 | 558.000 |
| 2017-11-10 | 620.000 | 620.000 |
| 2020-10-02 | 1.015.000 | 1.015.000 |
| 2020-10-28 | 1.007.000 | 1.007.000 |
| 2024-03-12 | 1.210.000 | 1.210.000 |

(Satu tanggal acak lain, 2010-06-11, kosong di grafik karena grafik mulai 2 November 2010.)

**Berita pada hari yang sama:**

- Viva, 15 Maret 2016: harga emas Antam Rp 560.000 per gram (beli kembali Rp 510.000). Berkas: 560.000.
  https://www.viva.co.id/arsip/747638-harga-emas-antam-turun-rp5-000
- Katadata Databoks, 2 Januari 2020: Rp 762.000 per gram (beli kembali Rp 678.000). Berkas: 762.000.
  https://databoks.katadata.co.id/en/mining/statistics/690cd853887b1e1/antam-gold-price-starts-the-year-at-rp-762000-per-gram-21

Spot-check proyek (notebook 00 membuat templat, notebook 02 mengevaluasi, toleransi 0,1 %) tetap dijalankan dengan 10 tanggal acak dari berkas ini; karena berkas berasal dari grafik yang sama, pemeriksaan itu menguji kesejajaran tanggal dan pembacaan.

## 4. Kompilasi pihak ketiga yang tidak dipakai

Kompilasi Hugging Face `theonegareth/antam_historical_gold_prices` (dan salinan GitHub `faisallbhr/logammulia-scraper`, yang cocok dengannya, sehingga bukan pembanding independen) memuat harga yang lebih tinggi daripada grafik resmi sebelum 18 Mei 2020, dengan tambahan tetap per periode:

| Periode | Kompilasi dikurangi grafik resmi (Rp per gram, harga pembaruan terakhir hari itu) |
|---|---|
| 2 Nov 2010 – 28 Feb 2011 | 26.500 |
| 1 Mar 2011 – 16 Mar 2012 | 18.000 |
| 19 Mar 2012 – 30 Jul 2018 | 20.000 |
| 31 Jul 2018 – 22 Nov 2018 | 10.000 |
| 23 Nov 2018 – 15 Mei 2020 | 9.000 |
| 18 Mei 2020 – 3 Agu 2026 | 0 |

Sepuluh hari terpencil menyimpang dari tambahan di sekitarnya (4 Feb 2014, 17 Apr 2015, 13 Mei 2015, 7 Agu 2018, 6 Apr 2020, dan lima hari pada Mei–Okt 2024). Pada enam dari sembilan pembacaan tangan di atas (semua sebelum 2020) kompilasi lebih tinggi 3,2–3,8 %, dan pada dua berita ia menunjukkan Rp 580.000 (2016-03-15) dan Rp 771.000 (2020-01-02), bukan angka grafik resmi dan berita. Karena itu kompilasi tidak dipakai dan awal sampel proyek menjadi hari pertama grafik resmi, 2 November 2010.

## 5. Sifat seri ini (dicatat, tidak dikoreksi)

- Hampir semua hari hanya punya satu titik; hanya 49 dari 3.915 hari kerja yang punya lebih dari satu pembaruan (9 di 2016, 7 di 2020, 5 di 2024, 12 di 2025, 10 di 2026, sisanya 1–2 per tahun). Pada hari satu titik, harga "pertama" dan "terakhir" sama.
- 742 hari kerja (19,0 %) hanya bertanggal (00:00:00); proyek menganggapnya diumumkan 08.30 dan menandainya. Enam hari punya stempel pertama di luar 06.30–16.00.
- Titik hari Sabtu dan Minggu ada (914 tanggal akhir pekan); pembaca proyek membuangnya.
- 1 dan 2 Maret 2023 tidak punya titik sendiri: tiga titik (Rp 1.021.000, 1.024.000, 1.025.000) berstempel 3 Maret 2023 pukul 19:07. Proyek membacanya apa adanya.
- Terhadap kompilasi pihak ketiga, sebelas hari kerja hanya ada di sana dan empat hari kerja (2019-04-17, 2021-05-26, 2021-06-01, 2025-07-02) hanya ada di grafik resmi.
- Celah terpanjang antartanggal 13 hari (2018-06-08 sampai 2018-06-21); delapan celah di atas 7 hari semuanya periode libur Idul Fitri. Ambang gerbang data tidak diubah.
