# Penjelasan Lengkap Hasil Eksperimen

**Peramalan harga emas Antam: pengaruh waktu dan isi informasi pada horizon h = 1, 5, 10, 20, dan 30 hari kerja**

| | |
|:---|:---|
| Peneliti | Muhammad Wildan Arif Maulana, S1 Teknik Informatika, Universitas Negeri Surabaya |
| Pembimbing | Bu Yuni Yamasari |
| Protokol / konfigurasi / data | `fiks-timing-content` / `c8cff241aa8e` / `9506ff7e98d3` (data beku `8615e8ff24af`) |
| Run selesai | 25 November 2026, pukul 01.44 WIB |
| Dasar angka | paket `hasil_ringkas.zip`: tabel, JSON, gambar, catatan keluaran notebook, 1.201 berkas sel, dan data beku |
| Jurnal acuan | Bao dkk. (2026), *Expert Systems with Applications* 298, 129594 (DPformer) |

> **Status: hasil aman dipakai.** Pemeriksaan akhir notebook 12 lulus (28 lulus, 0 gagal, 3 catatan informasi). Seluruh 1.201 sel lengkap. Saya juga melatih ulang 42 sel ML dan Structural dari data beku: 39 sel sama sampai 12 angka di belakang koma, 3 sel selisihnya di bawah 0,06 %. Rincian ada di Bagian 2.
>
> Yang perlu dibaca dengan teliti bukan soal keamanan, tetapi **cara menyimpulkan**: baca Bagian 1 dan Bagian 13 sebelum menulis bab hasil atau bertemu Bu Yuni.

## Daftar isi

1. Kesimpulan ringkas
2. Pemeriksaan keamanan hasil
3. Tiga pertanyaan dan aturan keputusan terkunci
4. Data
5. Desain waktu × isi dan jam informasi
6. Model, pembagian data, target, metrik, dan uji statistik
7. Alur notebook 00–12 dan jejak waktu
8. Hasil utama
9. Peringkat model: gabungan, DL, dan ML
10. Uji ketahanan
11. Interpretasi Shapley
12. MOSSA dan perilaku pelatihan DL
13. Yang boleh dan tidak boleh diklaim
14. Peta berkas
15. Cara memeriksa ulang
16. Langkah berikut yang disarankan

Lampiran A: tabel MSE lengkap · Lampiran B: glosarium

Catatan bentuk angka: koma desimal (0,419), titik ribuan (1.201). MSE yang dimaksud selalu **MSE dari return h-hari** (bukan harga), kecuali disebut lain. Rasio MSE di bawah 1 berarti desain pertama pada pasangan itu meramal lebih baik.

---

## 1. Kesimpulan ringkas

### 1.1 Jawaban tiga pertanyaan menurut aturan terkunci

| Pertanyaan | Aturan terkunci (tertanam di konfigurasi `c8cff241aa8e`) | Hasil | Putusan |
|:---|:---|:---|:---|
| **Q1 Waktu.** Apakah membaca informasi sampai pukul 06.00 WIB hari kerja berikutnya (W2) memperbaiki ramalan dibanding berhenti 30 menit setelah pembaruan pertama harga Antam (W1)? | Pada h = 1, untuk **kedua** pasangan 4 vs 2 dan 5 vs 3: median rasio MSE < 0,95 **dan** sedikitnya 11 dari 21 model lolos uji DM-HLN dengan koreksi BH | 4 vs 2: **0,954** (9 model lolos) · 5 vs 3: **0,384** (21 model lolos) | **Tidak didukung.** Pasangan 4 vs 2 gagal tipis di kedua syarat |
| **Q2 Isi.** Apakah emas dunia dan premium memperbaiki ramalan dibanding makro saja? | 5 vs 4: median < 0,90 dan sedikitnya 11 dari 21 model lolos; bagian W1: (1 − median 3 vs 2) kurang dari separuh (1 − median 5 vs 4) | 5 vs 4: **0,419** (21 model lolos) · 3 vs 2: **1,005** (0 model lolos) | **Didukung** |
| **Q3 Model.** Apakah formula Structural (tiga variabel) bersaing dengan model kompleks? | Structural masuk MCS 90 % desain 5 pada h = 1 dan h = 5, dan MCS berisi paling banyak 11 dari 22 model | h = 1: di luar MCS (MSE 1,426 kali model terbaik, BiLSTM) · h = 5: di dalam MCS, tetapi MCS berisi 19 dari 22 model | **Tidak didukung** |
| **Plasebo.** Apakah emas yang sengaja dibuat usang (digeser 20 hari kerja) tetap membantu? | Lolos bila batas atas selang median rasio 6 vs 4 ≥ 1 | 0,998 [0,991–1,002] | **Lolos** |

### 1.2 Delapan pesan utama

1. **Isi informasi berpengaruh sangat besar, tetapi hanya pada W2 dan hanya pada horizon pendek.** Median MSE turun sekitar **58 %** pada h = 1 (rasio 0,419), sekitar 7,6 % pada h = 5 (0,924), sekitar 2,6 % pada h = 10 (0,974), dan hilang pada h = 20 dan h = 30 (0,998 dan 1,011). Pada h = 1, 21 dari 21 model membaik dan semuanya lolos uji. Dalam rupiah: median MAE harga turun dari Rp 13.973 menjadi Rp 8.747 per gram (deskriptif).
2. **Mengapa sebesar itu, dan cara jujur menyebutnya.** Pada W2, titik ramal hari d dibaca pukul 06.00 WIB hari berikutnya, setelah penutupan New York hari d. Target h = 1 (harga pembaruan pertama hari d+1) baru diumumkan sekitar 08.15–08.30. Jadi pada h = 1, W2 praktis **nowcast semalam**: model melihat gerak emas semalam beberapa jam sebelum Antam memperbarui harga. Ini bukan kebocoran (audit kelahiran 0 pelanggaran, uji mutasi 30 dari 30 lolos, plasebo 0,998), tetapi dalam tulisan sebut W2 sebagai "informasi sampai 06.00 WIB hari berikutnya", jangan sebagai "ramalan satu hari ke depan" tanpa penjelasan.
3. **Efek waktu murni kecil; efek waktu menjadi besar hanya bila emas dunia ikut dibaca.** Tanpa emas dunia (4 vs 2) rasionya 0,954, tepat di ambang 0,95. Dengan emas dunia (5 vs 3) rasionya 0,384. Artinya waktu "membuka" nilai informasi emas. Aturan terkunci menyebut Q1 tidak didukung. Walk-forward memberi gambaran lebih kuat (4 vs 2: median 0,876, 6 dari 6 blok di bawah 1) dan uji Clark–West meloloskan 19 dari 21 model, tetapi keduanya pelengkap, bukan pengganti aturan.
4. **Pada W1, emas dunia tidak menambah apa pun** (3 vs 2 = 1,005; 0 model lolos). Harga Antam pembaruan pertama hari itu sudah memuat gerak emas semalam, jadi membaca emas yang sama tidak menambah informasi.
5. **Formula Structural (return GC, return JISDOR, premium) kalah pada h = 1** di desain 5: peringkat 17 dari 22, MSE 4,72×10⁻⁵ lawan 3,31×10⁻⁵ (BiLSTM). Pada h = 5 ia kompetitif (peringkat 2 dari 22), tetapi hampir semua model berada dalam MCS sehingga ujinya tidak tajam.
6. **Peringkat model tidak stabil; tidak ada model yang unggul konsisten.** Desain menjelaskan 91,2 % varians log-MSE pada h = 1, model hanya 2,4 %. Korelasi peringkat desain 4 dan desain 5 pada h = 1 hanya 0,29 (gabungan) dan −0,26 (ML). DPformer bukan juara (peringkat 18 dari 21 pada desain 5, h = 1), dan pada h = 1 satu dari lima seed-nya gagal belajar. Transformer paling lemah hampir di semua sel.
7. **Shapley menunjuk emas dunia sebagai pendorong utama pada h = 1:** blok emas dunia + premium memuat 53 % (DPformer), 57 % (GRU), dan 75 % (CatBoost) dari total kontribusi. Ini penjelasan perilaku model, bukan bukti sebab-akibat.
8. **Batas yang harus ditulis di keterbatasan:** satu periode uji (Juli 2023–Juli 2026, reli kuat), jumlah observasi independen turun dari 782 (h = 1) menjadi 26 (h = 30), ambang keputusan bukan pra-registrasi murni, dan target jurnal (Scopus Q2) hanya rencana yang berdasar ambang Pilot 0.

### 1.3 Satu kalimat untuk abstrak

> Membaca informasi emas dunia dan premium Antam sampai pukul 06.00 WIB hari berikutnya menurunkan median MSE return satu hari sebesar 58 % dibanding set makro pada jam yang sama (21 dari 21 model; plasebo lolos), sedangkan pada jam yang lebih awal emas dunia tidak menambah informasi; efeknya menyusut cepat dan menghilang pada horizon 20 hari ke atas.

---

## 2. Pemeriksaan keamanan hasil

### 2.1 Yang diperiksa dan hasilnya

| # | Pemeriksaan | Hasil |
|---:|:---|:---|
| 1 | Pemeriksaan akhir notebook 12 (`FINAL_INTEGRITY.json`) | **28 lulus, 0 gagal, 3 informasi.** Tiga baris informasi bukan peringatan: waktu rata-rata per sel (DL 66 detik, ML 2,9 detik), sel di luar rencana (0), dan sel dengan ramalan konstan (0) |
| 2 | Kelengkapan sel | Utama 585 dari 585, seed 240 dari 240, sensitivitas 100 dari 100, walk-forward 276 dari 276; total **1.201**. Sel gagal: 0 |
| 3 | Konsistensi sidik (hash) | Semua sel membawa konfigurasi `c8cff241aa8e`, data `9506ff7e98d3`, dan sidik desain yang sama. Satu set versi pustaka di semua sel |
| 4 | Data uji tidak dipakai di Pilot 0 | Salinan data Pilot 0 berisi 0 baris uji (baris terakhir 24 Juli 2023; origin uji pertama 25 Juli 2023) |
| 5 | Urutan protokol | Jam dikunci 23 Nov 12.35, MOSSA selesai (24 Nov 06.35 dan 15.12) **sebelum** sel utama dihitung (mulai 24 Nov 15.33). Pilihan tiga model perwakilan ditulis 21.59 dari MSE **validasi**, keputusan terkunci ditulis 21.59, keputusan jumlah seed ditulis 22.35 dan sel seed pertama baru selesai 22.41 |
| 6 | Rekomputasi independen di notebook 12 | 47 perbandingan (metrik, rasio, DM-HLN, Clark–West, BH, MCS, peringkat, varians, plasebo, Structural): **0 berbeda** |
| 7 | Reproduksi saya di luar proyekmu | Sidik data dan keenam sidik desain **sama persis**. Saya melatih ulang 42 sel (ML dan Structural, h = 1 dan 5) dari data beku di paket: 39 sel selisih relatif ≤ 10⁻¹², 3 sel (XGBoost dan LightGBM, h = 1) selisih ≤ 0,052 % (urutan thread pustaka; tidak mengubah kesimpulan apa pun) |
| 8 | Audit kelahiran dan uji mutasi | 0 nilai eksternal dipakai terlalu awal di semua desain; 30 dari 30 uji mutasi lolos (Bagian 5.4) |
| 9 | Kewajaran angka | Akar MSE return h = 1 sekitar 1 % per hari pada desain tanpa emas semalam, turun ke 0,58–0,64 % pada desain 5. Pola yang sama muncul pada keluarga DL dan ML. Tidak ada sel dengan ramalan konstan |
| 10 | Gambar | 25 berkas PNG ada. Gambar yang saya buka (garis waktu informasi, efek per horizon) terbaca jelas, berlabel bahasa Inggris, dan angkanya cocok dengan tabel |

### 2.2 Yang tidak saya periksa

- **Kesesuaian unduhan mentah dengan situs sumber** (Yahoo, FRED, BIS, JISDOR, grafik Antam). Sidik hanya menjamin salinan beku yang dipakai konsisten di seluruh run. Kewajaran isinya diperiksa oleh gerbang data (rentang, duplikat, celah, korelasi GC–GLD 0,903, kecocokan JISDOR dengan USDIDR, spot-check Antam 10 tanggal), tetapi saya tidak mencocokkannya ulang dengan situs sumber.
- **Pelatihan ulang model DL.** Tidak saya ulang (butuh TensorFlow dan beberapa jam). Sel DL lolos semua pemeriksaan konsistensi dan polanya sejalan dengan ML. Model DL tidak sepenuhnya identik antar mesin, jadi jangan heran bila menjalankan ulang memberi angka DL yang sedikit berbeda.
- **Kebenaran konsep statistik.** Rekomputasi independen memastikan dua implementasi memberi angka sama, bukan bahwa pilihan ujinya paling tepat.

### 2.3 Arti "aman"

Aman berarti: protokol dijalankan sesuai urutan, tidak ada baris uji bocor ke pelatihan atau pemilihan, semua sel lengkap dan konsisten, dan angka di tabel dapat direproduksi. Aman **tidak** berarti semua hipotesis terbukti. Dua dari tiga pertanyaan utama tidak didukung (Q1 dan Q3), dan itu hasil yang sah untuk dilaporkan apa adanya.

---

## 3. Tiga pertanyaan dan aturan keputusan terkunci

Tiga pertanyaan, semuanya model lawan model (tanpa model pembanding kosong). Permintaan Bu Yuni ikut tercakup: peringkat **gabungan ML+DL, hanya DL, dan hanya ML**; kontribusi yang bersih dari waktu dan isi; dan penambahan indikator makro.

| Kode | Pertanyaan | Pasangan desain | Aturan keputusan (h = 1; Q3: h = 1 dan 5) |
|:---|:---|:---|:---|
| Q1 | Waktu: W2 vs W1 | 4 vs 2 (tanpa emas dunia) dan 5 vs 3 (dengan emas dunia) | Median rasio MSE < 0,95 dan ≥ 11 dari 21 model lolos DM-HLN + BH, untuk kedua pasangan |
| Q2 | Isi: I2 vs I1 | 5 vs 4 (di W2); bagian W1: 3 vs 2 | 5 vs 4: median < 0,90 dan ≥ 11 dari 21 model lolos. Bagian W1: (1 − median 3 vs 2) < separuh dari (1 − median 5 vs 4) |
| Q3 | Model: Structural vs model kompleks | desain 5 (dan 3 sebagai pelengkap) | Structural ada di MCS 90 % pada h = 1 dan h = 5, dan MCS berisi ≤ 11 dari 22 model. Bila di dalam tetapi MCS lebih besar: "tidak terjawab". Bila di luar pada salah satu horizon: "tidak didukung" |
| Plasebo | Emas usang tidak membantu | 6 vs 4 (10 model ML) | Lolos bila batas atas selang median rasio ≥ 1 |

Aturan pelengkap yang juga terkunci:

- **Horizon:** keputusan hanya pada h = 1 (Q3: h = 1 dan 5). Horizon lain dilaporkan deskriptif, karena observasi independen turun dari 782 menjadi 26.
- **Walk-forward:** rasio median < 1 pada sedikitnya 5 dari 6 blok **dan** median-dari-median blok di bawah ambang (0,95 untuk Q1, 0,90 untuk Q2).
- **Seed:** pada h = 1, rasio 5 vs 4 di bawah 1 pada **setiap** seed untuk sedikitnya 5 dari 6 model DL.
- **Pilot 0 dan target jurnal:** rasio 5 vs 2 pada validasi dipakai menetapkan target. Batas atas selang < 0,70 berarti rencana Scopus Q2; < 0,90 berarti Scopus Q3; selain itu SINTA 2.

**Pilot 0** (hanya baris latih dan validasi; 3 model: ElasticNet, LightGBM, HistGB; 390 origin validasi). Median rasio MSE desain 5 vs 2 pada h = 1 = **0,233** [0,186–0,310]; per model: ElasticNet 0,210, LightGBM 0,404, HistGB 0,233. Batas atas 0,310 < 0,70, jadi target yang ditetapkan **Scopus Q2** (cadangan Scopus Q3, lalu SINTA 2). Ini rencana, bukan janji. Pilot 0 juga memeriksa jam (Bagian 5.3) dan mengunci jam sebelum model utama dilatih.

Seluruh ambang (0,95; 0,90; 11 dari 21; BH q = 0,05; MCS α = 0,10) tertanam dalam konfigurasi yang sidiknya ikut tersimpan di setiap sel. Mengubahnya setelah melihat hasil akan membuat semua sel dinyatakan basi. Catatan jujur: periode uji sudah dikenal peneliti, jadi rancangan ini kuat secara prosedural tetapi **bukan pra-registrasi murni** (Bagian 13.3).

---

## 4. Data

### 4.1 Sampel

- **Sampel:** 2 November 2010 sampai 3 Agustus 2026 = **3.915 hari kerja Antam** (Senin–Jumat yang punya harga). Celah terpanjang antartanggal 13 hari (batas gerbang data 14 hari; contoh celah di atas 7 hari: 2 sampai 12 Agustus 2013 dan 25 Juli sampai 4 Agustus 2014, bertepatan dengan libur bersama Idul Fitri). Harga berkisar Rp 424.500 sampai Rp 3.168.000 per gram; perubahan harian terbesar 7,38 %.
- **Harga Antam:** grafik resmi logammulia.com (tab Harga Beli, emas 1 gram, rupiah per gram). Ini harga yang diumumkan Antam, bukan harga transaksi. Sebutkan sumber ini di bab data. Spot-check 10 tanggal acak terhadap grafik resmi (notebook 02, 23 November 12.37): selisih relatif maksimum 0,0 (toleransi 0,1 %).
- **Stempel jam:** 742 hari (19,0 %) tidak punya jam (00:00:00) dan 6 hari berstempel di luar 06.30–16.00. Keduanya dianggap diumumkan 08.30 dan ditandai. Pada Pilot 0 (sampai akhir validasi), hanya 3 dari 2.389 hari berstempel (0,13 %) yang di luar rentang. Pada Gambar 01, pembaruan pertama digambar sekitar 08.15.
- **Hari tanpa perubahan harga:** latih 17,3 %, validasi 10,5 %, uji 5,4 %. Harga Antam pada periode uji lebih sering berubah daripada pada periode latih, pergeseran distribusi yang perlu diingat saat membaca tingkat MSE.
- **Awal sampel latih:** JISDOR baru terbit sejak 20 Mei 2013. Semua desain berbagi satu masa pemanasan, sehingga baris latih pertama untuk **semua** desain (termasuk desain 1 yang tidak memakai JISDOR) adalah 4 Juni 2013. Dengan begitu perbandingan antardesain memakai baris yang persis sama.
- **Pembekuan:** 13 berkas dibekukan 23 November 2026 pukul 12.16 (`data/frozen/`, hash gabungan `8615e8ff24af`). Setelah itu data tidak berubah.

### 4.2 Variabel

| Variabel | Sumber | Transformasi | Lahir (WIB) |
|:---|:---|:---|:---|
| Harga Antam (target dan riwayat) | grafik resmi logammulia.com | return harian; target `p[t+h]/p[t] − 1` dari harga pembaruan pertama | jam pembaruan pertama (bila tanpa jam: 08.30) |
| IHSG | Yahoo `^JKSE` | log-return | 16.00 hari bursa |
| JISDOR | Bank Indonesia (berkas manual, 3.194 baris sejak 20 Mei 2013) | log-return | 16.15 |
| Suku bunga BI | BIS (suku bunga kebijakan) | selisih | 17.00 |
| S&P 500, DXY, VIX | Yahoo `^GSPC`, `DX-Y.NYB`, `^VIX` | log-return | 17.00 New York = 04.00 atau 05.00 WIB hari berikutnya |
| Imbal hasil UST 10 tahun, imbal hasil riil 10 tahun | FRED `DGS10`, `DFII10` | selisih | sama dengan seri AS |
| Fed funds (bulanan) | FRED `FEDFUNDS` | selisih | tanggal 5 bulan berikutnya, 17.00 |
| Emas dunia GC | Yahoo `GC=F` (futures COMEX) | log-return | sama dengan seri AS |
| Emas dunia GLD | Yahoo `GLD` (ETF) | log-return | sama dengan seri AS |
| Premium Antam | dihitung | `ln(Antam) − ln(GC × JISDOR / 31,1035)` (level, bukan return) | mengikuti komponennya |
| USDIDR | Yahoo `USDIDR=X` | tidak dipakai sebagai fitur; hanya memeriksa tanggal JISDOR | – |

**Pemeriksaan kualitas data yang lolos:** cakupan tanggal, tanpa duplikat, JISDOR 9.760–18.171 (wajar), suku bunga BI 3,50–12,75 % (wajar), korelasi return harian GC–GLD **0,903** (ambang 0,90; lolos tipis), dan **66 hari (1,69 % hari Antam)** return GC diganti return GLD karena selisihnya melebihi 1,5 poin persen (anomali kontrak futures).

---

## 5. Desain waktu × isi dan jam informasi

### 5.1 Enam desain

Dua sumbu: **waktu** (kapan peramal berhenti membaca) dan **isi** (apa yang boleh dibaca).

| Desain | Waktu | Isi | Fitur ML | Kanal DL | Model |
|:---:|:---:|:---:|---:|---:|:---|
| 1 | W1 | I0 | 15 | 1 | 21 model |
| 2 | W1 | I1 | 24 | 10 | 21 model |
| 3 | W1 | I2 | 27 | 13 | 21 model + Structural |
| 4 | W2 | I1 | 24 | 10 | 21 model |
| 5 | W2 | I2 | 27 | 13 | 21 model + Structural |
| 6 | W2 | I2, emas digeser 20 hari kerja (plasebo) | 27 | 13 | 10 model ML |

- **W1:** berhenti 30 menit setelah pembaruan pertama harga Antam hari d (sekitar 08.45–09.00).
- **W2:** berhenti pukul 06.00 WIB pada hari kerja Antam berikutnya (d+1).
- **I0:** riwayat harga Antam saja. **I1** = I0 + 9 variabel makro (IHSG, JISDOR, suku bunga BI, S&P 500, DXY, VIX, UST 10 tahun, imbal hasil riil 10 tahun, Fed funds). **I2** = I1 + emas dunia (return GC, return GLD) + premium Antam.
- Fitur Antam (15): lag return 0, 1, 2, 3, 5, 7, 14, 21, 30 (9 fitur) + rata-rata dan simpangan baku bergulir 7, 14, 30 hari (6 fitur).
- Semua fitur eksternal berupa return atau selisih antara dua origin berurutan. Satu-satunya level adalah premium.

### 5.2 Aturan jam

Sebuah nilai eksternal boleh dipakai suatu desain hanya bila **waktu lahir + 30 menit ≤ batas waktu desain**; yang dipakai nilai terakhir yang lahir. Hari libur tertangani otomatis oleh aturan "nilai terakhir yang lahir".

Contoh nyata untuk origin hari Selasa (d), anggap pembaruan pertama 08.30:

| Nilai | W1 (batas ≈ 09.00 Selasa) | W2 (batas 06.00 Rabu) |
|:---|:---|:---|
| IHSG, JISDOR, suku bunga BI | sampai Senin | sampai **Selasa** |
| S&P 500, DXY, VIX, UST, GC, GLD | penutupan New York **Senin** (lahir Selasa dini hari) | penutupan New York **Selasa** (lahir Rabu dini hari) |
| Harga Antam | pembaruan pertama Selasa | pembaruan pertama Selasa (yang Rabu belum terbit) |
| **Target h = 1** | return dari pembaruan pertama Selasa ke Rabu | sama |

Perbedaan W2 terhadap W1 persis informasi yang lahir di antara kedua batas: penutupan lokal sore hari dan penutupan New York malam hari (Gambar 01). Karena Antam memperbarui harga mengikuti emas dunia, W2 melihat gerak emas yang membentuk harga Rabu, sedangkan W1 belum. Itu juga sebabnya emas dunia tidak menambah apa pun pada W1: gerak emas sampai penutupan Senin sudah tercermin dalam harga pembaruan pertama Selasa yang ikut dibaca model.

Pada h ≥ 5, target mencakup banyak hari setelah titik ramal, sehingga satu malam informasi tambahan hanya sebagian kecil dari yang menentukan return. Karena itu efeknya menyusut cepat dengan horizon.

### 5.3 Pilot 0 memeriksa jam dengan data (hanya latih dan validasi)

| Pemeriksaan | Hasil | Putusan |
|:---|:---|:---|
| Lead–lag Antam terhadap sesi emas dunia (3.130 hari sampai 21 Juli 2023) | korelasi perubahan Antam dengan return emas: sesi yang lahir terakhir sebelum pembaruan **0,682**; satu sesi lebih awal −0,081; sesi sesudah pembaruan 0,107 | lolos; pergeseran disarankan 0 hari kerja |
| JISDOR: lag tanggal (2.468 hari) | lag 0 terbaik (0,244) dibanding lag −1 (0,035) dan lag +1 (0,090) | lolos; pergeseran 0 |
| Stempel jam di luar 06.30–16.00 | 3 dari 2.389 hari berstempel (0,13 %; batas 10 %) | lolos |

Kesimpulannya, harga Antam hari itu paling erat mengikuti sesi emas dunia yang lahir paling akhir sebelum pembaruan, sesuai asumsi jam. Jam kemudian dikunci (hash jam `9d1df1c0ee65`, 23 November 12.35) sebelum model utama dilatih.

### 5.4 Audit kelahiran, uji mutasi, plasebo

| Desain | Waktu/Isi | Fitur ML | Kanal DL | Nilai eksternal diperiksa | Dipakai terlalu awal | Audit kelahiran |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- |
| 1 | W1/I0 | 15 | 1 | 0 | 0 | lolos |
| 2 | W1/I1 | 24 | 10 | 34.613 | 0 | lolos |
| 3 | W1/I2 | 27 | 13 | 46.358 | 0 | lolos |
| 4 | W2/I1 | 24 | 10 | 34.605 | 0 | lolos |
| 5 | W2/I2 | 27 | 13 | 46.347 | 0 | lolos |
| 6 | W2/I2 placebo | 27 | 13 | 46.347 | 0 | lolos |

- **Audit kelahiran:** untuk setiap desain, setiap nilai eksternal yang dipakai di setiap origin diperiksa terhadap batas waktu desain. Pelanggaran: **0**. Desain 1 tidak memakai seri eksternal, jadi tidak ada yang diperiksa.
- **Uji mutasi:** untuk tiap desain pada 5 posisi origin (dari 31 Juli 2013 sampai 9 Juni 2026), seluruh observasi eksternal yang lahir sesudah batas waktu origin dirusak. Fitur sampai origin tidak berubah (**30 dari 30**) dan fitur sesudahnya berubah (kontrol mendeteksi perubahan, 30 dari 30). Artinya tidak ada jalur diam-diam yang membawa informasi masa depan ke fitur.
- **Plasebo (desain 6):** desain 5 dengan return GC dan GLD, serta GC di dalam premium, digeser 20 hari kerja Antam. Informasinya masih "emas", tetapi usang. Bila efek desain 5 berasal dari sekadar menambah fitur atau dari kebocoran yang tidak terdeteksi, desain 6 seharusnya ikut membaik. Hasilnya rasio 6 vs 4 = 0,998 [0,991–1,002]: **tidak membaik sama sekali**. Efek berasal dari kesegaran informasi emas.

---

## 6. Model, pembagian data, target, metrik, dan uji statistik

### 6.1 Pembagian data dan target

- **Target:** return h-hari harga Antam, `p[t+h]/p[t] − 1`, dari harga pembaruan pertama hari itu. Ramalan harga = harga asal × (1 + ramalan return). Semua uji dan peringkat memakai **MSE return**; MAE, RMSE, sMAPE, dan MAPE pada ruang harga hanya deskriptif.
- **Pembagian kronologis 70 / 10 / 20** atas origin yang punya target h-hari, dengan **jarak (embargo) h hari kerja di setiap batas**: baris latih dibuang bila tanggal targetnya jatuh di luar bagian latih, begitu pula baris validasi. Baris uji tidak disentuh sampai prediksi akhir.
- Batas validasi dan uji dihitung dari seluruh sampel, bukan dari baris yang dapat dipakai, sehingga tidak bergeser oleh masa pemanasan.

| h | n latih | Latih | n validasi | Validasi | n uji | Uji | Observasi independen (uji) |
| ---: | ---: | :--- | ---: | :--- | ---: | :--- | ---: |
| 1 | 2.108 | 2013-06-04 s.d. 2021-12-30 | 390 | 2022-01-03 s.d. 2023-07-21 | 782 | 2023-07-25 s.d. 2026-07-31 | 782,0 |
| 5 | 2.100 | 2013-06-04 s.d. 2021-12-20 | 386 | 2021-12-28 s.d. 2023-07-11 | 782 | 2023-07-19 s.d. 2026-07-27 | 156,4 |
| 10 | 2.092 | 2013-06-04 s.d. 2021-12-08 | 380 | 2021-12-23 s.d. 2023-06-28 | 781 | 2023-07-13 s.d. 2026-07-20 | 78,1 |
| 20 | 2.075 | 2013-06-04 s.d. 2021-11-15 | 369 | 2021-12-14 s.d. 2023-06-02 | 779 | 2023-07-03 s.d. 2026-07-06 | 39,0 |
| 30 | 2.058 | 2013-06-04 s.d. 2021-10-21 | 358 | 2021-12-03 s.d. 2023-05-09 | 777 | 2023-06-21 s.d. 2026-06-22 | 25,9 |

- Semua sel dalam satu horizon memakai origin uji yang sama (diperiksa di notebook 12).
- **Observasi independen** = n uji / h. Pada h = 30 hanya sekitar 26, jadi uji pada horizon panjang lemah dan hanya deskriptif.

### 6.2 Model

**11 model deep learning (DL).** Lebar unit dan ukuran batch mengikuti Tabel 3 jurnal acuan bila jurnal memberi angka.

| Model | Unit | Batch | Parameter (median) | Catatan |
|:---|---:|---:|---:|:---|
| DPformer | 128 | 256 | 897.797 | dekomposisi tren/musiman, jalur patch + self-attention dan jalur konvolusi + self-attention, digabung bobot θ yang dipelajari |
| LSTM | 1.024 | 1.024 | 4.240.385 | |
| GRU | 512 | 128 | 805.377 | |
| BiLSTM | 1.024 | 1.024 | 8.480.769 | |
| BiGRU | 512 | 128 | 1.610.753 | |
| Transformer | 256 | 64 | 398.849 | satu blok encoder |
| DLinear | 16 | 128 | 202 | |
| NLinear | 16 | 128 | 101 | |
| PatchTST | 128 | 256 | 302.081 | 3 lapis encoder, 4 head, patch 2 |
| LSTM-Attention | 64 | 64 | 19.329 | |
| GRU-Attention | 256 | 128 | 206.337 | |

- Jendela masukan: 10 hari origin terakhir (`SEQ_LEN = 10`) × kanal (1 kanal Antam pada I0; 10 pada I1; 13 pada I2). Tiap kanal di-z-score dengan statistik **baris latih saja**; kanal non-Antam dipotong pada ±5. Target dibakukan dengan statistik latih.
- Pelatihan: AdamW (laju belajar 10⁻³, weight decay 10⁻⁴; DPformer memakai hasil MOSSA), kerugian MSE, maksimal 100 epoch, penghentian dini sabar 10 epoch (bobot terbaik dikembalikan), laju belajar dikurangi separuh bila validasi tidak membaik 3 epoch. Early stopping dan pengurangan laju belajar hanya memakai baris validasi.
- Seed utama 42. Seed tambahan 43–46 untuk 6 model DL (Bagian 10.2).

**10 model machine learning (ML)** dengan hiperparameter tetap (tidak disetel pada data uji):

| Model | Pengaturan tetap |
|:---|:---|
| LightGBM | lr 0,02; 15 daun; min 5 sampel/daun; maks 1.000 ronde; early stopping 50 pada validasi |
| XGBoost | 1.000 pohon; lr 0,02; max depth 5; subsample 0,8; colsample 0,8; early stopping 50 |
| Random Forest | 500 pohon; `max_features = sqrt`; min 2 sampel/daun |
| CatBoost | 1.000 iterasi; lr 0,02; depth 6; L2 5; early stopping 50 |
| GBM | 500 pohon; lr 0,05; max depth 3; subsample 0,8 |
| SVR | kernel RBF; C 1; ε 0,1; fitur dan target dibakukan |
| ExtraTrees | 500 pohon; `max_features` 0,8; min 2 sampel/daun |
| HistGB | 500 iterasi; lr 0,05; 31 daun; L2 1,0 |
| AdaBoost | 500 estimator; lr 0,03; kerugian kuadrat |
| ElasticNet | α 0,001; rasio L1 0,15; fitur dibakukan |

**Structural (hanya desain 3 dan 5):** regresi OLS return h-hari pada konstanta, return GC terakhir, return JISDOR terakhir, dan (premium − rata-rata premium latih). Empat koefisien, dilatih pada baris latih. Ini formula sederhana yang dipakai untuk menguji apakah model kompleks memang perlu.

### 6.3 Statistik

| Komponen | Cara |
|:---|:---|
| Ukuran efek | **Median rasio MSE** dari 21 model untuk satu pasangan desain. Rasio < 1: desain pertama lebih baik. Median dipakai agar kesimpulan tidak bergantung pada satu model |
| Selang kepercayaan | Bootstrap blok bergerak, panjang blok maks(h, 5), B = 5.000, resample yang sama untuk semua sel |
| Uji per model | Diebold–Mariano dengan koreksi Harvey–Leybourne–Newbold (satu sisi: desain yang lebih kaya lebih baik; lag h − 1). Koreksi **Benjamini–Hochberg** (q = 0,05) per pasangan desain dan per horizon atas 21 model. "Lolos" berarti lolos setelah BH |
| Uji pelengkap | **Clark–West** (cocok untuk model bersarang) dengan BH, dilaporkan terpisah; tidak dipakai untuk memutus |
| Model Confidence Set | Hansen–Lunde–Nason, statistik Tmax, α = 0,10, B = 5.000 |
| Penguraian varians | Dua arah tanpa interaksi pada log-MSE 105 sel (5 desain × 21 model): porsi desain, model, dan sisa (interaksi + derau), dengan selang bootstrap |
| Walk-forward | Jendela meluas; 6 blok × 260 hari kerja (24 Juni 2020 sampai 31 Juli 2026); tiap blok melatih ulang dari semua data sebelum blok itu (10 % terakhir sebagai validasi) |
| Shapley | Shapley berkelompok (13 kelompok), sampling permutasi |

### 6.4 Jumlah sel

| Jenis | Isi | Sel |
|:---|:---|---:|
| Utama | 10 ML × 6 desain × 5 h = 300; Structural × 2 desain × 5 h = 10; 11 DL × 5 desain × 5 h = 275 | 585 |
| Seed | 6 DL × desain 4 dan 5 × 5 h × seed 43–46 | 240 |
| Sensitivitas | 10 ML × desain 4 dan 5 × 5 h, memakai harga pembaruan **terakhir** hari itu | 100 |
| Walk-forward | 240 ML (h = 1, desain 2–5, 10 model, 6 blok) + 36 (DPformer, GRU, CatBoost, desain 5, h = 5 dan 20, 6 blok) | 276 |
| **Total** | | **1.201** |

---

## 7. Alur notebook 00–12 dan jejak waktu

Jejak waktu di bawah diambil dari catatan waktu berkas hasil. Urutannya menunjukkan protokol berjalan sesuai rancangan: data dibekukan, jam diuji hanya dengan data latih dan validasi lalu dikunci, MOSSA berjalan, baru semua model, analisis, ketahanan, Shapley, dan pemeriksaan akhir.

| No | Notebook | Isi | Waktu (WIB) |
|:---:|:---|:---|:---|
| 00 | `00_data_and_freeze` | berkas manual, unduhan, gerbang data, pembekuan berhash | 23 Nov, 12.16 |
| 01 | `01_pilot0` | uji jam dan JISDOR, rasio desain 5 vs 2 pada validasi, penetapan target, penguncian jam | 23 Nov, 12.35 |
| 02 | `02_designs_and_checks` | enam desain, audit kelahiran, uji mutasi, plasebo, spot-check Antam | 23 Nov, 12.37 |
| 03 | `03_mossa_dpformer` | MOSSA untuk DPformer pada desain 1 dan 2 | 24 Nov, 06.35 (desain 1) dan 15.12 (desain 2) |
| 04 | `04_run_ml_structural` | 310 sel ML dan Structural (±15 menit) | 24 Nov, 15.33–15.48 |
| 05 | `05_run_dl` | 275 sel DL (5,0 jam hitung) | 24 Nov, 15.50–21.57 |
| 06 | `06_main_analysis` | metrik, peringkat tiga tampilan, efek waktu dan isi, MCS, varians, plasebo, Structural, **keputusan terkunci** | 24 Nov, 21.59 |
| 07 | `07_walk_forward` | 276 sel walk-forward | 24 Nov, 22.03–22.33 |
| 08 | `08_seeds_sensitivity` | 100 sel sensitivitas, lalu 240 sel seed | 24 Nov, 22.35–22.40 dan 22.41 sampai 25 Nov 01.30 |
| 09 | `09_robustness_figures` | tabel dan gambar ketahanan, sub-periode | 25 Nov |
| 10 | `10_shapley` | Shapley berkelompok, 3 model perwakilan | 25 Nov, 01.39 |
| 11 | `11_summary` | `RESULTS_SUMMARY.md`, `all_tables.xlsx` | 25 Nov |
| 12 | `12_final_integrity` | pemeriksaan akhir dan rekomputasi independen | 25 Nov, 01.44 |

Total waktu hitung sel: sekitar 8,1 jam (utama DL 5,0 jam; seed 2,2 jam; sisanya di bawah 1 jam), ditambah dua pencarian MOSSA.

Tiga model perwakilan untuk Shapley dan walk-forward ditetapkan dari **MSE validasi** pada desain 5 (peringkat rata-rata atas horizon): DPformer (tetap), DL terbaik selain DPformer = **GRU** (3,2; diikuti PatchTST 3,4 dan LSTM 3,6), ML terbaik = **CatBoost** (2,4; diikuti ElasticNet 3,0 dan XGBoost 3,2). Pemilihan ini tidak memakai data uji.

---

## 8. Hasil utama

### 8.1 Efek waktu dan isi menurut horizon

Setiap sel tabel: **median rasio MSE dari 21 model [selang 95 % bootstrap blok] (jumlah model, dari 21, yang lolos DM-HLN + BH)**. Rasio < 1 berarti desain pertama pada pasangan itu lebih baik (Gambar 02, Gambar 17).

| Pasangan | Arti | h = 1 | h = 5 | h = 10 | h = 20 | h = 30 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 2 vs 1 | makro saja di W1 (deskriptif) | 0,999 [0,991–1,004] (1) | 0,991 [0,974–1,002] (0) | 1,001 [0,985–1,019] (0) | 1,064 [1,008–1,101] (0) | 1,021 [1,000–1,038] (0) |
| 3 vs 2 | emas dunia di W1 | 1,005 [1,001–1,010] (0) | 1,019 [1,006–1,033] (0) | 1,035 [1,004–1,059] (0) | 1,014 [0,998–1,029] (0) | 1,052 [1,001–1,097] (0) |
| 4 vs 2 | waktu, tanpa emas dunia (Q1) | 0,954 [0,912–0,994] (9) | 1,006 [0,997–1,023] (0) | 0,999 [0,991–1,008] (0) | 0,999 [0,995–1,004] (0) | 1,001 [0,998–1,005] (0) |
| 5 vs 3 | waktu, dengan emas dunia (Q1) | 0,384 [0,334–0,427] (21) | 0,906 [0,878–0,934] (17) | 0,945 [0,922–0,968] (17) | 0,973 [0,964–0,992] (3) | 0,975 [0,966–0,998] (2) |
| 5 vs 4 | isi (emas dunia) di W2 (Q2) | 0,419 [0,355–0,454] (21) | 0,924 [0,894–0,943] (17) | 0,974 [0,952–0,997] (10) | 0,998 [0,982–1,009] (2) | 1,011 [0,992–1,047] (2) |
| 5 vs 2 | waktu dan isi sekaligus | 0,386 [0,336–0,430] (21) | 0,928 [0,906–0,950] (18) | 0,978 [0,951–1,002] (9) | 0,997 [0,985–1,010] (2) | 1,017 [0,996–1,040] (2) |

Observasi independen: 782 (h = 1), 156,4 (h = 5), 78,1 (h = 10), 39,0 (h = 20), 25,9 (h = 30). Keputusan terkunci hanya memakai kolom h = 1; kolom lain deskriptif.

**Cara membaca:**

- **5 vs 4 (isi di W2) dan 5 vs 3 (waktu dengan emas)** adalah efek besar pada h = 1: median MSE turun 58 % dan 62 %, 21 dari 21 model lolos. Efeknya menyusut menjadi 7,6 % dan 9,4 % pada h = 5 (17 model lolos), 2,6 % dan 5,5 % pada h = 10, dan nyaris hilang pada h = 20 dan h = 30.
- **4 vs 2 (waktu tanpa emas)** hanya 0,954 pada h = 1 dan tidak ada efek pada horizon lain. Efek waktu "murni" kecil. Selang bootstrapnya [0,912–0,994] tidak melewati 1, tetapi median tidak mencapai 0,95 dan hanya 9 model lolos BH (butuh 11). Di sinilah Q1 gagal menurut aturan terkunci.
- **3 vs 2 (emas dunia di W1)** sekitar 1,005 pada h = 1, bahkan sedikit di atas 1 pada horizon lebih panjang (1,019 pada h = 5; 1,035 pada h = 10). Emas dunia yang dibaca pada jam W1 tidak menolong dan cenderung menambah derau.
- **2 vs 1 (makro saja di W1)** sekitar 1: sembilan variabel makro tidak memperbaiki ramalan di W1 (0,999 pada h = 1).
- **5 vs 2 (waktu dan isi sekaligus)** 0,386 pada h = 1: gabungan keduanya sebanding dengan 5 vs 3, karena hampir seluruh manfaat berasal dari emas dunia pada jam W2.
- Pada h = 20 dan h = 30 beberapa rasio sedikit di atas 1 (misalnya 2 vs 1 = 1,064 pada h = 20). Dengan 39 dan 26 observasi independen, ini sebaiknya dibaca sebagai "tidak ada efek", bukan "efek merugikan".

**Uji pelengkap dan keluarga model** (h = 1 dan 5):

| Pasangan | h | Median DL (11) | Median ML (10) | Model rasio < 1 | Lolos DM-HLN + BH | Lolos Clark–West + BH |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 vs 1 | 1 | 1,013 | 0,984 | 12 | 1 | 8 |
| 2 vs 1 | 5 | 0,993 | 0,987 | 15 | 0 | 11 |
| 3 vs 2 | 1 | 1,006 | 1,003 | 7 | 0 | 4 |
| 3 vs 2 | 5 | 1,018 | 1,021 | 2 | 0 | 1 |
| 4 vs 2 | 1 | 0,959 | 0,954 | 19 | 9 | 19 |
| 4 vs 2 | 5 | 1,009 | 1,005 | 6 | 0 | 5 |
| 5 vs 3 | 1 | 0,343 | 0,405 | 21 | 21 | 21 |
| 5 vs 3 | 5 | 0,906 | 0,907 | 19 | 17 | 18 |
| 5 vs 4 | 1 | 0,375 | 0,428 | 21 | 21 | 21 |
| 5 vs 4 | 5 | 0,917 | 0,925 | 18 | 17 | 18 |
| 5 vs 2 | 1 | 0,350 | 0,405 | 21 | 21 | 21 |
| 5 vs 2 | 5 | 0,930 | 0,925 | 18 | 18 | 18 |

- Kolom DM-HLN adalah uji yang dipakai aturan. Clark–West (pelengkap, khusus model bersarang) lebih sensitif: pada 4 vs 2 h = 1 meloloskan **19** dari 21 model, sedangkan DM-HLN **9**. Arah keduanya sama; aturan terkunci memakai DM-HLN.
- DL dan ML sama-sama membaik. Pada h = 1, median rasio 5 vs 4: DL 0,375, ML 0,428. Efek ini bukan milik satu keluarga model.

### 8.2 Efek per model

Tanda ✓ = model itu lolos DM-HLN + BH pada pasangan dan horizon tersebut.

| Model | Famili | 4 vs 2 (h=1) | 5 vs 3 (h=1) | 5 vs 4 (h=1) | 5 vs 4 (h=5) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| DPformer | DL | 1,005 | 0,454 ✓ | 0,460 ✓ | 1,017 |
| LSTM | DL | 0,959 ✓ | 0,331 ✓ | 0,346 ✓ | 0,933 ✓ |
| GRU | DL | 0,930 ✓ | 0,326 ✓ | 0,349 ✓ | 0,886 ✓ |
| BiLSTM | DL | 0,948 ✓ | 0,303 ✓ | 0,335 ✓ | 0,917 ✓ |
| BiGRU | DL | 0,927 ✓ | 0,323 ✓ | 0,355 ✓ | 0,895 ✓ |
| Transformer | DL | 1,178 | 0,858 ✓ | 0,724 ✓ | 0,861 ✓ |
| DLinear | DL | 0,919 ✓ | 0,341 ✓ | 0,380 ✓ | 0,894 ✓ |
| NLinear | DL | 0,916 ✓ | 0,343 ✓ | 0,375 ✓ | 0,845 ✓ |
| PatchTST | DL | 0,959 | 0,460 ✓ | 0,476 ✓ | 0,965 |
| LSTM-Attention | DL | 0,976 | 0,410 ✓ | 0,423 ✓ | 1,016 |
| GRU-Attention | DL | 0,968 | 0,351 ✓ | 0,365 ✓ | 1,020 |
| LightGBM | ML | 0,977 | 0,472 ✓ | 0,484 ✓ | 0,934 ✓ |
| XGBoost | ML | 0,953 | 0,441 ✓ | 0,462 ✓ | 0,924 ✓ |
| Random Forest | ML | 0,951 | 0,399 ✓ | 0,423 ✓ | 0,904 ✓ |
| CatBoost | ML | 0,944 ✓ | 0,410 ✓ | 0,432 ✓ | 0,918 ✓ |
| GBM | ML | 0,954 | 0,323 ✓ | 0,348 ✓ | 0,930 ✓ |
| SVR | ML | 0,978 | 0,645 ✓ | 0,663 ✓ | 0,925 ✓ |
| ExtraTrees | ML | 0,979 | 0,362 ✓ | 0,374 ✓ | 0,884 ✓ |
| HistGB | ML | 0,979 | 0,357 ✓ | 0,362 ✓ | 0,934 ✓ |
| AdaBoost | ML | 0,943 ✓ | 0,438 ✓ | 0,464 ✓ | 0,948 ✓ |
| ElasticNet | ML | 0,922 ✓ | 0,384 ✓ | 0,419 ✓ | 0,869 ✓ |

Hal yang menonjol:

- Pada 5 vs 4 h = 1 semua 21 model membaik dan lolos; efek terkecil pada Transformer (0,724) dan SVR (0,663), terbesar pada BiLSTM (0,335), LSTM (0,346), GBM (0,348), dan GRU (0,349).
- Pada **4 vs 2** (waktu tanpa emas), model yang lolos adalah GRU, BiGRU, BiLSTM, LSTM, DLinear, NLinear, CatBoost, AdaBoost, ElasticNet (9 model). **DPformer (1,005) dan Transformer (1,178) tidak membaik** di W2 tanpa emas.
- Pada **h = 5**, empat model tidak membaik: DPformer 1,017, LSTM-Attention 1,016, GRU-Attention 1,020, dan PatchTST 0,965 (tidak lolos BH). Tujuh belas model lain membaik dan lolos (0,845–0,948).

### 8.3 Tingkat galat: seberapa besar artinya

Ukuran MSE return sulit dibayangkan, jadi berikut padanannya pada h = 1 (deskriptif; tabel penuh di Lampiran A):

| Desain | Akar MSE return, median model | Akar MSE return, model terbaik | MAE harga median (Rp/gram) | MAE harga terbaik (Rp/gram) |
| :--- | ---: | ---: | ---: | ---: |
| 1 | 1,02 % | 1,02 % | 14.370 | 14.170 |
| 2 | 1,02 % | 1,02 % | 14.410 | 14.275 |
| 3 | 1,03 % | 1,02 % | 14.498 | 14.257 |
| 4 | 1,01 % | 0,99 % | 13.973 | 13.634 |
| 5 | 0,64 % | 0,58 % | 8.747 | 7.907 |

Pada desain 1–4 galat harian sekitar 1 %. Pada desain 5 galat turun menjadi 0,58–0,64 %, dan MAE harga median turun sekitar 37 % (dari Rp 13.973 ke Rp 8.747 per gram). Seluruh peningkatan pada h = 1 berasal dari satu sumber: emas dunia yang dibaca pada jam W2.

### 8.4 Plasebo

Desain 6 sama dengan desain 5, tetapi emas digeser 20 hari kerja (usang). Hanya model ML yang dijalankan.

| Model ML | D4 (×10⁻⁵) | D6 plasebo (×10⁻⁵) | D5 (×10⁻⁵) | Rasio 6 vs 4 [95 %] |
| :--- | ---: | ---: | ---: | ---: |
| LightGBM | 10,14 | 10,07 | 4,91 | 0,993 [0,982–1,003] |
| XGBoost | 9,93 | 9,84 | 4,59 | 0,991 [0,978–1,003] |
| Random Forest | 10,01 | 10,04 | 4,24 | 1,004 [0,994–1,014] |
| CatBoost | 9,87 | 9,86 | 4,26 | 0,999 [0,992–1,006] |
| GBM | 10,89 | 10,64 | 3,79 | 0,977 [0,951–1,004] |
| SVR | 10,24 | 10,26 | 6,79 | 1,002 [0,992–1,013] |
| ExtraTrees | 10,28 | 10,22 | 3,85 | 0,995 [0,984–1,004] |
| HistGB | 11,32 | 11,36 | 4,10 | 1,004 [0,976–1,031] |
| AdaBoost | 9,79 | 9,78 | 4,54 | 0,998 [0,987–1,012] |
| ElasticNet | 9,72 | 9,71 | 4,07 | 0,999 [0,997–1,001] |
| **Median 10 model ML** |  |  |  | **0,998 [0,991–1,002]** |

Median rasio 6 vs 4 = **0,998** [0,991–1,002]: **lolos** (batas atas selang ≥ 1, jadi emas usang tidak membantu). Rasio 6 vs 5 median 2,34, artinya tanpa kesegaran emas, seluruh keunggulan desain 5 hilang. Ini bukti terkuat bahwa efek bukan berasal dari kebocoran atau sekadar tambahan fitur.

### 8.5 Structural lawan model kompleks (Q3)

| Desain | h | MSE Structural (×10⁻⁵) | Model terbaik (×10⁻⁵) | Peringkat dari 22 | Rasio vs terbaik [95 %] | Di MCS 90 % | Ukuran MCS (dari 22) |
| ---: | ---: | ---: | :--- | ---: | ---: | :--- | ---: |
| 3 | 1 | 10,52 | AdaBoost 10,38 | 7 | 1,014 [0,989–1,038] | ya | 19 |
| 5 | 1 | 4,72 | BiLSTM 3,31 | 17 | 1,426 [1,288–1,576] | tidak | 15 |
| 3 | 5 | 51,12 | AdaBoost 49,62 | 13 | 1,030 [1,006–1,054] | ya | 22 |
| 5 | 5 | 44,66 | ElasticNet 43,99 | 2 | 1,015 [1,001–1,031] | ya | 19 |
| 3 | 10 | 109,51 | AdaBoost 97,90 | 12 | 1,119 [1,029–1,199] | ya | 20 |
| 5 | 10 | 102,13 | AdaBoost 96,01 | 8 | 1,064 [1,001–1,123] | ya | 15 |
| 3 | 20 | 243,72 | AdaBoost 214,22 | 10 | 1,138 [1,031–1,262] | ya | 20 |
| 5 | 20 | 236,51 | AdaBoost 207,06 | 10 | 1,142 [1,027–1,249] | ya | 18 |
| 3 | 30 | 438,50 | NLinear 394,39 | 12 | 1,112 [0,945–1,227] | ya | 22 |
| 5 | 30 | 425,46 | AdaBoost 361,78 | 10 | 1,176 [1,057–1,279] | ya | 20 |

- **Desain 5, h = 1:** MSE Structural 4,72×10⁻⁵, peringkat 17 dari 22, **1,426 kali** MSE BiLSTM [1,288–1,576]; uji DM-HLN menyatakan BiLSTM lebih baik (p = 1,5×10⁻⁸); Structural di luar MCS 90 % (p MCS 0,018). Jadi formula tiga variabel jelas kalah di horizon yang menjadi pusat penelitian.
- **Desain 5, h = 5:** Structural peringkat 2 dari 22 (rasio 1,015 terhadap ElasticNet) dan masuk MCS, tetapi MCS berisi 19 dari 22 model, jadi masuknya Structural tidak berarti banyak. Aturan Q3 mensyaratkan MCS ≤ 11 model.
- **Desain 3 (W1):** Structural di dalam MCS pada semua horizon (MCS 19–22 model). Pada jam W1 semua model sama lemahnya (MSE h = 1 antara 10,4 dan 11,8×10⁻⁵), jadi tidak ada yang jelas mengalahkan formula sederhana.
- Q3 tidak didukung karena Structural keluar dari MCS pada h = 1. Interpretasi yang aman: pada jam W2 dengan emas semalam, model dengan 27 fitur, baik linear (ElasticNet 4,07×10⁻⁵) maupun non-linear (BiLSTM 3,31×10⁻⁵), mengalahkan formula tiga variabel (4,72×10⁻⁵). Selisihnya bisa berasal dari variabel tambahan (riwayat Antam, makro, GLD) atau dari non-linearitas; penelitian ini tidak memisahkan keduanya.

### 8.6 Sumber variasi galat

Penguraian log-MSE atas 105 sel (5 desain × 21 model), per horizon:

| Sumber | h = 1 | h = 5 |
|:---|---:|---:|
| Desain (waktu dan isi) | **91,2 %** [88,9–92,9] | 47,5 % [25,5–53,7] |
| Model | 2,4 % [2,1–3,2] | 22,5 % [16,2–51,0] |
| Sisa (interaksi desain × model + derau) | 6,3 % [4,6–8,4] | 30,1 % [18,6–37,3] |

Pada h = 1, memilih desain informasi jauh lebih menentukan daripada memilih model. Pada h = 5, peran model naik (Gambar 04).

---

## 9. Peringkat model: gabungan, DL, dan ML

Permintaan Bu Yuni: tiga pandangan peringkat, yaitu gabungan 21 model, hanya 11 DL, dan hanya 10 ML. Peringkat memakai MSE return; ketiga pandangan sangat selaras satu sama lain (korelasi Spearman peringkat gabungan lawan peringkat dalam keluarga 0,92–0,997) dan peringkat MSE selaras dengan peringkat MAE harga (median Spearman 0,93; 91 % di atas 0,8; terendah 0,53 untuk ML pada desain 3, h = 5).

### 9.1 Juara per desain dan horizon

| Desain | h | Juara DL (×10⁻⁵) | Juara ML (×10⁻⁵) | Juara gabungan (×10⁻⁵) |
| ---: | ---: | :--- | :--- | :--- |
| 4 | 1 | BiLSTM (9,87) | ElasticNet (9,72) | ElasticNet (9,72) |
| 4 | 5 | PatchTST (48,98) | AdaBoost (49,11) | PatchTST (48,98) |
| 4 | 10 | PatchTST (103,76) | AdaBoost (99,12) | AdaBoost (99,12) |
| 4 | 20 | NLinear (236,42) | AdaBoost (196,93) | AdaBoost (196,93) |
| 4 | 30 | PatchTST (382,18) | AdaBoost (353,67) | AdaBoost (353,67) |
| 5 | 1 | BiLSTM (3,31) | GBM (3,79) | BiLSTM (3,31) |
| 5 | 5 | GRU (44,81) | ElasticNet (43,99) | ElasticNet (43,99) |
| 5 | 10 | BiLSTM (102,90) | AdaBoost (96,01) | AdaBoost (96,01) |
| 5 | 20 | NLinear (225,47) | AdaBoost (207,06) | AdaBoost (207,06) |
| 5 | 30 | NLinear (380,86) | AdaBoost (361,78) | AdaBoost (361,78) |

Pada h = 1 desain 4, juara gabungan ElasticNet (9,72×10⁻⁵). Pada desain 5, juaranya BiLSTM (3,31×10⁻⁵), dengan LSTM (3,48), GRU (3,50), dan BiGRU (3,54) menyusul; ML terbaik GBM (3,79). Pada h ≥ 10, AdaBoost juara gabungan di desain 4 dan 5. Perlu dicatat: pada h = 20 dan 30, **AdaBoost pada desain 1** (hanya riwayat Antam) lebih baik (184,0 dan 340,3×10⁻⁵) daripada AdaBoost pada desain 5 (207,1 dan 361,8×10⁻⁵). Informasi tambahan tidak menolong di horizon panjang.

DL di antara 5 dan 10 teratas gabungan:

| Desain | h | DL di 5 teratas | DL di 10 teratas | Peringkat gabungan DL terbaik | Peringkat gabungan ML terbaik |
|:---:|:---:|---:|---:|---:|---:|
| 4 | 1 | 1 | 5 | 3 | 1 |
| 4 | 5 | 3 | 5 | 1 | 2 |
| 5 | 1 | 5 | 7 | 1 | 6 |
| 5 | 5 | 2 | 6 | 2 | 1 |

Desain 5 pada h = 1 adalah satu-satunya kasus di mana DL mendominasi (5 dari 5 teratas). Pada tiga kasus lain, ML dan DL bercampur. Tidak ada dasar untuk menyatakan satu keluarga lebih baik.

### 9.2 Peringkat rata-rata atas lima horizon

| Desain | Tampilan | Lima peringkat rata-rata terbaik (rata-rata atas 5 horizon) |
| ---: | :--- | :--- |
| 4 | Gabungan | AdaBoost 1,4; Random Forest 4,4; CatBoost 6,0; XGBoost 6,8; PatchTST 7,6 |
| 4 | DL | BiLSTM 3,6; PatchTST 3,6; GRU-Attention 4,6; LSTM 4,8; DPformer 4,8 |
| 4 | ML | AdaBoost 1,2; Random Forest 3,0; CatBoost 4,6; XGBoost 5,0; LightGBM 5,4 |
| 5 | Gabungan | ExtraTrees 4,8; Random Forest 5,6; AdaBoost 6,0; NLinear 6,2; ElasticNet 7,2 |
| 5 | DL | BiLSTM 2,6; NLinear 3,0; GRU 4,4; LSTM 5,4; DPformer 6,0 |
| 5 | ML | ExtraTrees 2,6; AdaBoost 3,2; Random Forest 3,2; ElasticNet 4,8; CatBoost 5,0 |

### 9.3 Model Confidence Set (α = 0,10)

Ukuran MCS (jumlah model yang tidak bisa dibedakan dari yang terbaik):

| Desain | Tampilan | h = 1 | h = 5 | h = 10 | h = 20 | h = 30 |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 4 | Gabungan (21) | 18 | 20 | 19 | 20 | 20 |
| 4 | DL (11) | 10 | 10 | 10 | 11 | 8 |
| 4 | ML (10) | 8 | 10 | 9 | 9 | 9 |
| 5 | Gabungan (21) | 15 | 18 | 14 | 18 | 19 |
| 5 | DL (11) | 7 | 7 | 8 | 9 | 11 |
| 5 | ML (10) | 6 | 10 | 8 | 9 | 9 |

Model yang **keluar** dari MCS 90 % (pandangan gabungan, 21 model):

| Desain | h | Model di luar MCS 90 % (gabungan) |
| ---: | ---: | :--- |
| 4 | 1 | Transformer, GBM, HistGB |
| 4 | 5 | Transformer |
| 4 | 10 | Transformer, SVR |
| 4 | 20 | SVR |
| 4 | 30 | SVR |
| 5 | 1 | DPformer, Transformer, PatchTST, LightGBM, SVR, AdaBoost |
| 5 | 5 | DPformer, LSTM-Attention, GRU-Attention |
| 5 | 10 | DPformer, Transformer, PatchTST, LSTM-Attention, GRU-Attention, LightGBM, SVR |
| 5 | 20 | Transformer, DLinear, SVR |
| 5 | 30 | Transformer, SVR |

MCS yang besar (14–20 dari 21) menunjukkan bahwa dengan data uji sebanyak ini sebagian besar model tidak dapat dibedakan satu sama lain secara statistik. Pada desain 5, h = 1, enam model keluar, termasuk **DPformer**, Transformer, dan PatchTST; BiLSTM tetap di dalam. Pada h = 5, **DPformer** kembali keluar bersama LSTM-Attention dan GRU-Attention. Jangan menulis "model X terbaik" tanpa menyebut bahwa ia statistik tak terbedakan dari belasan model lain.

### 9.4 Stabilitas peringkat antar desain

Korelasi Spearman antara peringkat desain 4 dan desain 5 (satu model, satu horizon):

| h | Gabungan | DL | ML |
| :--- | ---: | ---: | ---: |
| 1 | 0,29 | 0,85 | -0,26 |
| 5 | -0,08 | -0,25 | 0,31 |
| 10 | 0,79 | 0,26 | 0,81 |
| 20 | 0,80 | 0,68 | 0,94 |
| 30 | 0,79 | 0,67 | 0,92 |

Pada h = 1, peringkat gabungan hampir tidak terbawa dari desain 4 ke desain 5 (0,29), dan di antara model ML bahkan terbalik (−0,26): GBM naik dari peringkat 9 ke 1 pada kelompok ML, AdaBoost turun dari 2 ke 7, XGBoost dari 4 ke 8. Pada h = 5 peringkat juga tidak stabil (gabungan −0,08). Artinya **peringkat model hanya berlaku untuk desain informasi tertentu** dan tidak boleh digeneralisasi.

### 9.5 DPformer dan Transformer

Peringkat gabungan (dari 21 model, 1 = terbaik):

| Model | Desain | h = 1 | h = 5 | h = 10 | h = 20 | h = 30 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| DPformer | 1 | 3 | 4 | 7 | 11 | 9 |
| DPformer | 2 | 6 | 18 | 12 | 5 | 6 |
| DPformer | 3 | 13 | 11 | 10 | 2 | 2 |
| DPformer | 4 | 17 | 7 | 13 | 13 | 6 |
| DPformer | 5 | 18 | 20 | 15 | 4 | 3 |
| Transformer | 1 | 13 | 5 | 14 | 15 | 7 |
| Transformer | 2 | 17 | 21 | 21 | 21 | 21 |
| Transformer | 3 | 15 | 4 | 21 | 17 | 20 |
| Transformer | 4 | 21 | 21 | 21 | 21 | 20 |
| Transformer | 5 | 21 | 19 | 21 | 21 | 21 |

- **DPformer** tidak konsisten: peringkat 3 pada desain 1 h = 1, tetapi 18 dan 20 pada desain 5 (h = 1 dan 5). Pada h = 20 dan 30 ia termasuk lima teratas pada desain 3 dan 5 (peringkat 2–4). Pada walk-forward ia tidak pernah juara pada h = 5 dan juara 2 dari 6 blok pada h = 20 (Bagian 10.1).
- **Transformer** hampir selalu di dasar (peringkat 17–21 pada desain 2, 4, dan 5).
- Dengan demikian temuan skripsi **tidak** bisa berbunyi "DPformer unggul" atau "model berbasis Transformer unggul". Hasilnya bersifat netral terhadap model; yang menentukan adalah informasi dan jamnya.

---

## 10. Uji ketahanan

Ringkasan: efek isi di W2 (5 vs 4) lolos **semua** uji ketahanan. Efek waktu tanpa emas (4 vs 2) lolos walk-forward tetapi tidak stabil di sub-periode.

| Uji | Pertanyaan | Hasil | Putusan |
|:---|:---|:---|:---|
| Walk-forward (6 blok, 10 model ML, h = 1) | Apakah efek ada di periode lain? | 5 vs 4: 0,380 (6/6 blok) · 5 vs 3: 0,302 (6/6) · 4 vs 2: 0,876 (6/6) · 3 vs 2: 1,002 (2/6) | Memenuhi aturan walk-forward untuk Q1 dan Q2 |
| Seed (6 model DL, 5 seed, h = 1) | Apakah efek DL bergantung pada seed? | 5 dari 6 model di bawah 1 pada setiap seed | **Robust**; DPformer pengecualian |
| Harga pembaruan terakhir (10 ML) | Apakah pilihan harga hari itu mengubah hasil? | 5 vs 4: 0,415 [0,366–0,464] vs 0,428 | Tidak berubah |
| Sub-periode (h = 1) | Apakah efek ada di kedua paruh uji, hari tenang dan bergejolak? | 5 vs 4: 0,322–0,437, 21 model lolos di semua subsampel | **Robust** |
| Plasebo | Apakah efek berasal dari kesegaran emas? | 0,998 | Lolos |

### 10.1 Walk-forward

Jendela meluas, 6 blok × 260 hari kerja (24 Juni 2020 sampai 31 Juli 2026). Tiap blok melatih ulang dari semua data sebelum blok itu, dengan 10 % terakhir sebagai validasi dan jarak h hari di batas. Untuk ML: 10 model × desain 2–5 × h = 1. Untuk DL dan ML perwakilan: DPformer, GRU, CatBoost pada desain 5, h = 5 dan 20. Pada walk-forward, DL memakai laju belajar dan weight decay dasar (bukan hasil MOSSA).

Median rasio MSE dari 10 model ML per blok (dalam kurung: jumlah model dengan rasio < 1):

| Blok | Periode uji (260 hari kerja) | 4 vs 2 | 5 vs 3 | 5 vs 4 | 3 vs 2 |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | 2020-06-24 s.d. 2021-07-02 | 0,758 (10/10) | 0,291 (10/10) | 0,397 (10/10) | 0,996 (9/10) |
| 2 | 2021-07-05 s.d. 2022-07-14 | 0,855 (10/10) | 0,210 (10/10) | 0,245 (10/10) | 0,996 (7/10) |
| 3 | 2022-07-15 s.d. 2023-07-26 | 0,626 (10/10) | 0,276 (10/10) | 0,419 (10/10) | 1,000 (4/10) |
| 4 | 2023-07-27 s.d. 2024-07-30 | 0,896 (10/10) | 0,312 (10/10) | 0,327 (10/10) | 1,004 (3/10) |
| 5 | 2024-07-31 s.d. 2025-08-01 | 0,978 (9/10) | 0,347 (10/10) | 0,363 (10/10) | 1,005 (3/10) |
| 6 | 2025-08-04 s.d. 2026-07-31 | 0,959 (10/10) | 0,423 (10/10) | 0,439 (10/10) | 1,007 (2/10) |
| **Median blok** | – | **0,876** (6/6 blok < 1) | **0,302** (6/6 blok < 1) | **0,380** (6/6 blok < 1) | **1,002** (2/6 blok < 1) |

- **Efek isi di W2 (5 vs 4)** ada di semua blok, 0,245–0,439. Efek ini bukan milik periode uji utama saja: blok 1–3 (Juni 2020 sampai Juli 2023) mencakup periode pandemi dan kenaikan suku bunga global, jadi bukan rezim yang sama dengan periode uji utama.
- **Efek waktu tanpa emas (4 vs 2)** ada di semua blok tetapi **melemah menjelang akhir**: 0,758; 0,855; 0,626; 0,896; 0,978; 0,959. Blok 4–6 (yang mencakup periode uji utama) berada di kisaran 0,90–0,98, selaras dengan 0,954 pada uji utama. Artinya efek waktu murni lebih besar pada blok awal dan hampir hilang pada 2024–2026. Ini penjelasan yang masuk akal mengapa Q1 gagal tipis pada uji utama; jangan ditulis sebagai efek yang stabil.
- **Emas di W1 (3 vs 2)** nyaris 1 di semua blok (0,996–1,007), tidak ada manfaat.

Model perwakilan pada desain 5 (MSE ×10⁻⁵; dalam kurung: peringkat di antara ketiganya):

| h | Blok | DPformer (×10⁻⁵) | GRU (×10⁻⁵) | CatBoost (×10⁻⁵) |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 1 | 27,1 (#3) | 22,8 (#1) | 24,1 (#2) |
| 5 | 2 | 17,0 (#3) | 16,6 (#2) | 14,7 (#1) |
| 5 | 3 | 13,3 (#3) | 13,1 (#2) | 12,6 (#1) |
| 5 | 4 | 25,1 (#3) | 24,0 (#1) | 24,7 (#2) |
| 5 | 5 | 38,7 (#3) | 33,8 (#1) | 36,2 (#2) |
| 5 | 6 | 78,4 (#3) | 77,5 (#2) | 76,1 (#1) |
| 20 | 1 | 155,8 (#3) | 149,3 (#2) | 145,3 (#1) |
| 20 | 2 | 51,8 (#2) | 55,1 (#3) | 50,5 (#1) |
| 20 | 3 | 85,4 (#3) | 82,0 (#2) | 67,9 (#1) |
| 20 | 4 | 139,9 (#2) | 146,5 (#3) | 124,5 (#1) |
| 20 | 5 | 141,2 (#1) | 154,2 (#2) | 154,9 (#3) |
| 20 | 6 | 411,9 (#1) | 451,5 (#3) | 430,9 (#2) |

Pada h = 5, CatBoost terbaik di 3 blok, GRU di 3 blok, **DPformer tidak pernah** (selalu ketiga). Pada h = 20, CatBoost terbaik di 4 blok dan DPformer di 2 blok (blok 5 dan 6), GRU tidak pernah. Tidak ada pemenang yang konsisten; kesimpulan tentang model tetap sama dengan uji utama.

### 10.2 Seed

Aturan: rasio 5 vs 4 di bawah 1 pada setiap seed (42–46) untuk sedikitnya 5 dari 6 model DL pada h = 1.

| h | Model dengan semua 5 seed di bawah 1 (dari 6) |
|:---:|:---:|
| 1 | **5** (aturan terpenuhi) |
| 5 | 3 |
| 10 | 3 |
| 20 | 1 |
| 30 | 1 |

| h | Model DL | Rasio 5 vs 4, rata-rata 5 seed | Rentang (min–maks) | SD | Semua seed < 1 |
| ---: | :--- | ---: | ---: | ---: | :--- |
| 1 | DPformer | 0,554 | 0,411–1,009 | 0,255 | tidak |
| 1 | GRU | 0,359 | 0,349–0,378 | 0,011 | ya |
| 1 | GRU-Attention | 0,361 | 0,347–0,376 | 0,012 | ya |
| 1 | LSTM-Attention | 0,424 | 0,392–0,467 | 0,029 | ya |
| 1 | DLinear | 0,381 | 0,375–0,385 | 0,004 | ya |
| 1 | NLinear | 0,377 | 0,375–0,383 | 0,003 | ya |
| 5 | DPformer | 1,005 | 1,000–1,017 | 0,007 | tidak |
| 5 | GRU | 0,880 | 0,855–0,899 | 0,017 | ya |
| 5 | GRU-Attention | 1,006 | 0,985–1,020 | 0,014 | tidak |
| 5 | LSTM-Attention | 1,018 | 1,009–1,032 | 0,009 | tidak |
| 5 | DLinear | 0,878 | 0,871–0,894 | 0,010 | ya |
| 5 | NLinear | 0,846 | 0,838–0,851 | 0,005 | ya |

- **h = 1:** GRU, GRU-Attention, LSTM-Attention, DLinear, dan NLinear selalu di bawah 1 dengan rentang sempit (SD 0,003–0,029). **DPformer** adalah pengecualian: empat seed memberi 0,411–0,460, tetapi seed 46 memberi 1,009.
- **NLinear** satu-satunya yang di bawah 1 pada semua seed di **semua** horizon (rasio rata-rata 0,377 pada h = 1; 0,846; 0,917; 0,958; sampai 0,971 pada h = 30). DPformer tidak pada horizon mana pun.

Seed DPformer pada h = 1:

| Seed | MSE D4 (×10⁻⁵) | MSE D5 (×10⁻⁵) | Rasio 5 vs 4 |
| :--- | ---: | ---: | ---: |
| 42 | 10,50 | 4,83 | 0,460 |
| 43 | 10,47 | 4,66 | 0,445 |
| 44 | 10,44 | 4,63 | 0,444 |
| 45 | 10,44 | 4,29 | 0,411 |
| 46 | 10,39 | 10,48 | 1,009 |

Pada seed 46, DPformer desain 5 tidak menemukan sinyal emas: MSE uji 10,48×10⁻⁵ (hampir sama dengan desain 4) dan loss validasi terbaik 0,905 (terstandar), lawan 0,23–0,35 pada empat seed lain, meskipun berjalan 74 epoch. Ini kegagalan pelatihan satu seed, bukan efek informasi. Dugaan (belum diuji): laju belajar 0,01 hasil MOSSA yang tinggi ikut membuat DPformer tidak stabil antar seed. Konsekuensinya, angka DPformer desain 5 pada h = 1 di seed utama (42) tampak wajar (4,83×10⁻⁵), tetapi **sebaran antar seed besar** (rata-rata 5 seed 5,8×10⁻⁵, SD 2,6×10⁻⁵). Laporkan DPformer dengan rentang seed, jangan angka satu seed.

### 10.3 Sensitivitas harga pembaruan terakhir

Harga Antam bisa diperbarui beberapa kali sehari. Hasil utama memakai harga **pembaruan pertama**; di sini seluruh 10 model ML diulang dengan harga **pembaruan terakhir** hari itu (desain 4 dan 5):

| h | Rasio 5 vs 4, harga pembaruan pertama (utama) | Rasio 5 vs 4, harga pembaruan terakhir [95 %] |
| :--- | ---: | ---: |
| 1 | 0,428 | 0,415 [0,366–0,464] |
| 5 | 0,925 | 0,919 [0,891–0,941] |
| 10 | 0,967 | 0,969 [0,942–0,994] |
| 20 | 0,998 | 0,999 [0,983–1,015] |
| 30 | 1,005 | 1,002 [0,977–1,022] |

Hasilnya hampir sama pada semua horizon. Pilihan harga tidak mengubah kesimpulan.

### 10.4 Sub-periode (h = 1)

| Subsampel (h = 1) | Pasangan | n | Median rasio MSE [95 %] | Model lolos BH |
| :--- | :--- | ---: | ---: | ---: |
| Paruh uji pertama | 4 vs 2 | 391 | 0,936 [0,833–1,052] | 0 |
| Paruh uji pertama | 5 vs 4 | 391 | 0,322 [0,275–0,389] | 21 |
| Paruh uji kedua | 4 vs 2 | 391 | 0,963 [0,918–0,996] | 5 |
| Paruh uji kedua | 5 vs 4 | 391 | 0,437 [0,374–0,494] | 21 |
| Hari tenang (volatilitas 20 hari ≤ P80 latih) | 4 vs 2 | 394 | 0,939 [0,858–1,021] | 0 |
| Hari tenang (volatilitas 20 hari ≤ P80 latih) | 5 vs 4 | 394 | 0,332 [0,286–0,390] | 21 |
| Hari bergejolak (volatilitas 20 hari > P80 latih) | 4 vs 2 | 388 | 0,964 [0,916–1,006] | 5 |
| Hari bergejolak (volatilitas 20 hari > P80 latih) | 5 vs 4 | 388 | 0,434 [0,365–0,488] | 21 |

- **5 vs 4** stabil: 0,322–0,437 di semua subsampel dan 21 model lolos di semuanya. Efek isi tidak bergantung pada paruh waktu atau tingkat volatilitas.
- **4 vs 2** tidak stabil: 0 model lolos pada paruh pertama dan hari tenang, 5 model pada paruh kedua dan hari bergejolak, dan selang untuk paruh pertama serta hari tenang melewati 1. Ini sejalan dengan Q1 yang tidak didukung.
- Ambang hari tenang/bergejolak: volatilitas 20 hari terhadap persentil ke-80 data latih (0,79 % per hari).

---

## 11. Interpretasi Shapley

**Apa yang dilakukan.** Nilai Shapley berkelompok pada desain 5, untuk tiga model perwakilan (DPformer, GRU, CatBoost) pada h = 1 dan 5. Variabel dikelompokkan menjadi 13 kelompok (riwayat Antam, 9 variabel makro, return GC, return GLD, premium). Sampling permutasi: 100 baris uji dijelaskan secara acak (seed tetap), 50 baris latih sebagai pool referensi, 10 urutan acak per baris dan masing-masing dijalankan juga terbalik. Pelatihan ulang setiap model mereproduksi ramalan uji yang tersimpan persis (selisih terbesar 0), dan porsi variabel berjumlah tepat 1.

**Hasil (Gambar 19).** Porsi dari total nilai Shapley mutlak:

| Model | h | Empat variabel teratas (porsi dari total nilai Shapley mutlak) |
| :--- | ---: | :--- |
| DPformer | 1 | Gold ETF (GLD) 24,2 %; Gold futures (GC) 19,7 %; JISDOR 9,6 %; Antam premium 9,1 % |
| DPformer | 5 | Antam premium 32,6 %; IHSG 9,0 %; Real yield 10Y 7,0 %; Antam history 6,7 % |
| GRU | 1 | Gold ETF (GLD) 28,2 %; Gold futures (GC) 18,4 %; Antam history 15,6 %; JISDOR 10,2 % |
| GRU | 5 | Gold futures (GC) 16,0 %; Gold ETF (GLD) 15,6 %; Antam history 11,8 %; IHSG 11,6 % |
| CatBoost | 1 | Gold ETF (GLD) 52,8 %; JISDOR 14,9 %; Gold futures (GC) 13,1 %; Antam premium 8,8 % |
| CatBoost | 5 | Gold ETF (GLD) 34,3 %; Antam history 20,9 %; Gold futures (GC) 12,3 %; JISDOR 11,8 % |

Menurut blok:

| Model | h | Riwayat Antam | Emas dunia + premium | Makro (9 variabel) |
| :--- | ---: | ---: | ---: | ---: |
| DPformer | 1 | 6,7 % | 53,0 % | 40,4 % |
| DPformer | 5 | 6,7 % | 42,2 % | 51,1 % |
| GRU | 1 | 15,6 % | 56,5 % | 27,9 % |
| GRU | 5 | 11,8 % | 38,7 % | 49,5 % |
| CatBoost | 1 | 6,5 % | 74,7 % | 18,8 % |
| CatBoost | 5 | 20,9 % | 49,9 % | 29,2 % |

- Pada **h = 1**, emas dunia (GLD dan GC) mendominasi di ketiga model; blok emas + premium memuat 53–75 % dari total. Ini sejalan dengan hasil desain: efek besar berasal dari emas semalam.
- Pada **h = 5**, porsi makro naik (29–51 %) dan emas turun (39–50 %). Ini juga sejalan dengan efek yang menyusut.
- Riwayat Antam sendiri kecil pada h = 1 (6,5–15,6 %).
- Pada DPformer h = 5, premium Antam memuat 32,6 %. Premium adalah **level** yang bergerak lambat, bukan return, jadi pada horizon menengah ia bisa berfungsi sebagai penanda rezim.

**Batas penafsiran.** Shapley menjelaskan perilaku model, bukan sebab-akibat. GC dan GLD sangat berkorelasi (0,903), jadi pembagian kredit di antara keduanya bisa berpindah-pindah. Hanya 100 baris dan tiga model yang dijelaskan. Tulis sebagai "model bergantung pada", bukan "emas menyebabkan".

---

## 12. MOSSA dan perilaku pelatihan DL

### 12.1 MOSSA (hanya untuk DPformer)

Penyederhanaan algoritma pencarian burung pipit (sparrow search) dengan **satu tujuan**: MSE validasi return h = 20. Populasi 20, maksimal 100 iterasi, 20 % produsen, 10 % penjaga, 10 epoch per evaluasi, penghentian dini bila 20 iterasi tanpa perbaikan relatif ≥ 0,1 %. Rentang: laju belajar 10⁻⁴–10⁻², weight decay 0–10⁻². Hanya DPformer yang disetel; 10 model DL lain memakai 10⁻³ dan 10⁻⁴. Hasil desain 2 dipakai ulang untuk desain 3–5.

| | Desain 1 | Desain 2 (dipakai desain 2–5) |
|:---|---:|---:|
| Laju belajar | 0,00259 | **0,01** (batas atas rentang) |
| Weight decay | 0,00654 | 0,00731 |
| Fitness terbaik (MSE validasi h = 20) | 6,870×10⁻⁴ | 6,855×10⁻⁴ |
| Median seluruh evaluasi | 6,899×10⁻⁴ (+0,4 %) | 6,932×10⁻⁴ (+1,1 %) |
| Evaluasi / iterasi | 711 / 38 | 401 / 21 |
| Berhenti dini | ya | ya |

Pengamatan yang perlu ditulis jujur:

- **Permukaan fitness sangat datar.** Median seluruh evaluasi hanya 0,4–1,1 % di atas yang terbaik, jadi penyetelan hampir tidak berpengaruh. Jangan menulis "MOSSA meningkatkan DPformer"; datanya tidak menunjukkan itu (Gambar 15).
- Pada desain 2, laju belajar terbaik menempel pada **batas atas** rentang (0,01); pencarian ingin lebih besar, tetapi rentang dibatasi. Karena fitness datar, dampaknya kecil.
- Hiperparameter disetel pada **h = 20** lalu dipakai untuk semua horizon (termasuk h = 1 dan 5).
- Karena hanya DPformer yang disetel dan ia tetap bukan yang terbaik, posisinya tidak bisa dijelaskan dengan "kurang disetel dibanding model lain".

### 12.2 Perilaku pelatihan DL

Statistik 275 sel DL utama:

| Model | Epoch terbaik (median) | Rentang | Epoch jalan (median) | Rata-rata detik per sel |
|:---|---:|:---:|---:|---:|
| BiGRU | 1 | 1–5 | 11 | 67 |
| BiLSTM | 1 | 1–17 | 11 | 247 |
| DLinear | 71 | 27–100 | 78 | 21 |
| DPformer | 8 | 1–87 | 18 | 68 |
| GRU | 1 | 1–8 | 11 | 38 |
| GRU-Attention | 1 | 1–9 | 11 | 21 |
| LSTM | 1 | 1–22 | 11 | 125 |
| LSTM-Attention | 1 | 1–10 | 11 | 15 |
| NLinear | 100 | 48–100 | 100 | 26 |
| PatchTST | 4 | 2–12 | 14 | 57 |
| Transformer | 2 | 1–20 | 12 | 42 |

- **48,0 % sel DL (132 dari 275) mencapai validasi terbaik pada epoch 1–2**, dan 65,1 % pada epoch ≤ 5. Pada h = 1 porsinya 21,8 %; pada h = 5, 10, 20, 30 antara 50,9 % dan 58,2 %. Pada horizon menengah dan panjang, sinyal lemah: model rekuren besar (4–8 juta parameter pada sekitar 2.100 baris latih) belajar yang bisa dipelajari dalam satu atau dua epoch lalu mulai menghafal. Hasil DL pada h ≥ 5 karena itu sangat bergantung pada penghentian dini dan set validasi; hati-hati menafsirkan peringkat antar model DL.
- **NLinear** menjalankan seluruh 100 epoch pada 21 dari 25 selnya dan DLinear pada 6 dari 25 (model kecil, belum tentu konvergen penuh). Batas 100 epoch bisa membatasi keduanya. Namun NLinear justru sering di peringkat atas DL (juara DL pada h = 20 di desain 4 dan 5, dan pada h = 30 di desain 5), jadi batas ini tampaknya tidak merugikan hasil.
- Waktu hitung: BiLSTM paling mahal (247 detik per sel), LSTM-Attention paling murah (15 detik).

### 12.3 Penyimpangan terdokumentasi dari jurnal acuan

- **DPformer:** kode memakai patch tumpang tindih (panjang 2, langkah 1); jurnal memakai patch tanpa tumpang tindih. Keputusan untuk mengikuti jurnal atau mempertahankan kode ada padamu. Bila ingin mengubahnya, kabari saya sebelum menyentuh kode, karena seluruh hasil DPformer (MOSSA, sel utama, walk-forward, seed, Shapley) harus dihitung ulang dengan urutan yang benar.
- **MOSSA:** disederhanakan menjadi satu tujuan (MSE validasi) dan satu horizon (h = 20); bukan implementasi penuh jurnal.
- **Lebar unit dan batch:** mengikuti Tabel 3 jurnal bila jurnal memberi angka.

---

## 13. Yang boleh dan tidak boleh diklaim

### 13.1 Boleh diklaim (didukung data)

1. **Pada h = 1, membaca emas dunia dan premium Antam sampai pukul 06.00 WIB hari berikutnya menurunkan median MSE return sekitar 58 % dibanding makro saja pada jam yang sama** (rasio 0,419 [0,355–0,454]). Berlaku untuk 21 dari 21 model; di kedua paruh uji (0,322 dan 0,437); di hari tenang dan bergejolak (0,332 dan 0,434); di 6 dari 6 blok walk-forward (0,245–0,439); untuk 5 dari 6 model DL pada semua seed; dan tidak berubah bila harga Antam diambil dari pembaruan terakhir hari itu (0,415).
2. **Efek menyusut cepat menurut horizon:** 0,924 pada h = 5, 0,974 pada h = 10, 0,998 pada h = 20, dan 1,011 pada h = 30.
3. **Efek berasal dari kesegaran informasi emas**, bukan dari sekadar menambah fitur: emas yang digeser 20 hari kerja tidak membantu sama sekali (0,998 [0,991–1,002]).
4. **Pada jam W1, emas dunia tidak menambah informasi** (rasio 1,005; 0 model lolos; 2 dari 6 blok walk-forward), karena harga Antam pembaruan pertama sudah memuat gerak emas semalam.
5. **Formula Structural tiga variabel tidak bersaing pada h = 1 di desain 5** (1,426 kali MSE model terbaik; di luar MCS 90 %).
6. **Tidak ada keluarga model (DL atau ML) yang unggul konsisten.** Peringkat berubah ketika desain berubah (korelasi peringkat desain 4 dan 5 pada h = 1: 0,29), dan sebagian besar model tidak dapat dibedakan secara statistik (MCS 14–20 dari 21).
7. **Hasilnya tidak berasal dari kebocoran informasi:** audit kelahiran 0 pelanggaran, uji mutasi 30 dari 30, plasebo lolos, dan Pilot 0 hanya memakai data latih dan validasi.

### 13.2 Jangan diklaim, dan kalimat penggantinya

| Jangan menulis | Tulis |
|:---|:---|
| "Waktu berpengaruh signifikan terhadap akurasi" (sebagai jawaban Q1) | "Efek waktu tanpa informasi emas dunia kecil (median rasio 0,954; 9 dari 21 model lolos), sehingga Q1 tidak didukung menurut aturan keputusan yang dikunci. Efek waktu besar hanya bila emas dunia ikut dibaca (0,384)." Walk-forward (0,876; 6 dari 6 blok) boleh disebut sebagai pendukung arah, dengan catatan efeknya melemah pada blok akhir |
| "Ramalan satu hari ke depan membaik 58 %" | "Pada W2 (informasi sampai 06.00 WIB hari berikutnya), ramalan return h = 1 membaik 58 %; pada praktiknya ini peramalan beberapa jam sebelum pembaruan pertama harga Antam" |
| "DPformer lebih unggul" atau "MOSSA memperbaiki DPformer" | "DPformer bukan model terbaik (di luar MCS 90 % pada desain 5, h = 1 dan h = 5) dan tidak stabil antar seed pada h = 1; penyetelan MOSSA hanya memberi selisih fitness 0,4–1,1 % terhadap median pencarian" |
| "Deep learning lebih baik daripada machine learning" (atau sebaliknya) | "Tidak ada keunggulan konsisten satu keluarga; DL unggul pada desain 5, h = 1, sedangkan AdaBoost unggul pada h ≥ 10" |
| "Informasi tambahan selalu membantu" | "Manfaat hanya pada horizon pendek dan jam W2; pada h ≥ 20 desain terkaya tidak lebih baik daripada riwayat Antam saja" |
| "Emas menyebabkan perubahan harga Antam" (dari Shapley) | "Model bergantung pada variabel emas dunia" |
| "Model terbaik adalah X" | "X memiliki MSE terendah, tetapi tidak terbedakan secara statistik dari N model lain (MCS 90 %)" |
| "Hasil berlaku umum" | "Pada periode uji Juli 2023–Juli 2026" (dan sebut walk-forward sebagai bukti tambahan) |
| "Masuk jurnal Scopus Q2" | "Target venue: Scopus Q2, berdasarkan ambang Pilot 0 (rencana, bukan jaminan)" |

### 13.3 Keterbatasan yang harus ditulis

**Rancangan dan statistik**

1. **Satu periode uji** (25 Juli 2023 sampai 31 Juli 2026), periode reli kuat harga emas. Walk-forward menambah blok di periode lain, tetapi hanya untuk ML pada h = 1 (dan tiga model perwakilan pada h = 5 dan 20).
2. **Jam W2 pada h = 1 adalah nowcast semalam** (Bagian 1.2 poin 2). Perbandingan dengan peramalan satu hari penuh tidak setara.
3. **Observasi independen sedikit pada h ≥ 5** (156 turun menjadi 26). Keputusan hanya pada h = 1; horizon lain deskriptif.
4. **Ambang keputusan adalah usulan** dan periode uji sudah dikenal peneliti, jadi bukan pra-registrasi murni. Yang dapat dibuktikan: ambang tertanam di konfigurasi dan sidiknya tersimpan di setiap sel.
5. **Rekomputasi independen** memeriksa konsistensi hitungan, bukan kebenaran konsep statistik. Penguraian varians dengan selang bootstrap bisa memberi selang yang tidak mengapit titik taksir bila porsinya sangat kecil.
6. **Hiperparameter ML tetap** (tidak disetel) agar adil antar desain; ini tidak berarti optimal. MOSSA hanya untuk DPformer dan disetel pada h = 20.

**Data**

7. **Harga Antam adalah harga yang diumumkan**, bukan harga transaksi. Hari tanpa perubahan harga: latih 17,3 %, validasi 10,5 %, uji 5,4 %.
8. **Jam asumsi:** 19,0 % hari tanpa stempel jam dianggap 08.30 (memengaruhi batas W1; W2 tetap 06.00); penutupan seri AS diasumsikan 17.00 New York. Pilot 0 memeriksa kecocokannya (lead–lag 0,68; pergeseran 0), tetapi itu bukan pembuktian.
9. **Korelasi GC–GLD 0,903**, tipis di atas ambang 0,90; 66 hari (1,69 %) return GC diganti return GLD.
10. **Sejarah latih dimulai 4 Juni 2013** karena JISDOR baru terbit 20 Mei 2013, sehingga data latih sekitar 23 % lebih sedikit dibanding bila seluruh seri dapat dipakai. Perbandingan antar desain tetap adil karena baris latihnya sama.

**Model**

11. **DL tidak sepenuhnya identik antar mesin** dan sensitif terhadap seed (DPformer seed 46 gagal belajar). Sekitar 48 % sel DL berhenti belajar pada epoch 1–2.
12. **DPformer:** patch tumpang tindih (jurnal: tanpa tumpang tindih) dan MOSSA disederhanakan (Bagian 12.3).
13. **Shapley** hanya untuk tiga model, 100 baris uji, dan menjelaskan model, bukan dunia nyata.

### 13.4 Kalimat siap pakai untuk bab hasil

**Q2 (isi).** "Pada horizon satu hari, penambahan emas dunia dan premium Antam pada informasi yang dibaca hingga pukul 06.00 WIB hari berikutnya menurunkan median rasio MSE menjadi 0,419 (selang kepercayaan 95 % 0,355–0,454), dan perbaikan ini signifikan untuk seluruh 21 model setelah koreksi Benjamini–Hochberg (q = 0,05). Pada jam yang lebih awal (30 menit setelah pembaruan pertama), penambahan emas dunia tidak memberi perbaikan (rasio 1,005)."

**Q1 (waktu).** "Tanpa informasi emas dunia, perpanjangan waktu baca hingga pukul 06.00 WIB hari berikutnya hanya menurunkan median rasio MSE menjadi 0,954, dan hanya 9 dari 21 model yang signifikan, sehingga hipotesis waktu tidak terpenuhi menurut kriteria yang dikunci sebelum model dilatih (median < 0,95 dan ≥ 11 model). Efek waktu menjadi besar (0,384) hanya ketika informasi yang dibaca mencakup emas dunia, artinya waktu baca menentukan nilai informasi emas."

**Q3 (model).** "Formula struktural tiga variabel memiliki MSE 1,426 kali model terbaik pada h = 1 (selang 1,288–1,576) dan tereliminasi dari Model Confidence Set 90 %, sehingga model yang lebih kompleks dibenarkan pada jam W2."

**Plasebo.** "Ketika return emas dunia digeser 20 hari kerja, rasio MSE terhadap desain tanpa emas adalah 0,998 (0,991–1,002): tidak ada perbaikan, sehingga efek bersumber dari kesegaran informasi, bukan jumlah fitur."

---

## 14. Peta berkas

Semua ada di dalam `hasil_ringkas.zip` (bila diekstrak, folder proyek mini). Angka di dokumen ini dapat dicek langsung ke berkas yang disebut.

| Lokasi | Isi |
|:---|:---|
| `outputs/RESULTS_SUMMARY.md` | ringkasan hasil dan keputusan (bahasa Inggris) |
| `outputs/FINAL_INTEGRITY.json` | hasil 31 pemeriksaan akhir dan manifest (hash, versi pustaka, jam terkunci) |
| `outputs/tables/` | 34 tabel CSV dan 3 JSON (`decisions.json`, `representatives.json`, `seed_rule.json`); judul kolom berbahasa Inggris |
| `outputs/figures/` | 25 gambar PNG (teks gambar berbahasa Inggris) |
| `outputs/cells/{main,seed,sens,wf}/` | 1.201 berkas JSON, satu per sel (konfigurasi, hash, hiperparameter, split, info pelatihan) |
| `outputs/tuning/` | hasil MOSSA desain 1 dan 2 (`mossa_d1.json`, `mossa_d2.json`) |
| `outputs/pilot0/` | `pilot0.json`, `clock_fix.json` (jam terkunci) |
| `outputs/checks/` | spot-check Antam, pemeriksaan desain, gerbang Pilot 0 |
| `outputs/shapley/` | catatan run Shapley |
| `outputs/logs/seed_decision.json` | keputusan jumlah seed (ditulis sebelum sel seed) |
| `data/frozen/` | 13 berkas data beku + `FROZEN.json` |
| `notebook_text/` | keluaran teks notebook 00–12 |

**Tabel penting** (di `outputs/tables/`):

| Tabel | Isi |
|:---|:---|
| `table_main_metrics.csv` | 585 baris: MSE return, MAE, RMSE, sMAPE, MAPE per desain × model × horizon |
| `table_effects_summary.csv` | 30 baris: median rasio MSE, selang, jumlah model lolos, per pasangan × horizon |
| `table_effects_by_model.csv` | 630 baris: rasio, selang, DM-HLN, Clark–West, q-BH per model |
| `table_champions.csv`, `table_rankings.csv`, `table_average_rank.csv` | juara dan peringkat tiga pandangan |
| `table_mcs_sizes.csv`, `table_mcs_membership.csv` | ukuran dan anggota MCS |
| `table_variance_shares.csv` | penguraian varians log-MSE |
| `table_placebo.csv` | plasebo per model ML |
| `table_structural_vs_models.csv` | Structural lawan model terbaik |
| `table_walk_forward_*.csv` | walk-forward: ML, pasangan, perwakilan, ringkasan |
| `table_seed_runs.csv`, `table_seed_summary.csv` | seed |
| `table_sensitivity_last_update.csv`, `table_subperiods.csv` | sensitivitas dan sub-periode |
| `table_shapley_importance.csv`, `table_shapley_blocks.csv` | Shapley per variabel dan blok |
| `table_splits.csv`, `table_design_overview.csv`, `table_birth_audit.csv`, `table_mutation_test.csv` | pembagian data, desain, audit |
| `table_recompute_check.csv`, `table_final_integrity.csv` | rekomputasi independen dan pemeriksaan akhir |

**Gambar** (nomor sesuai nama berkas): 01 garis waktu informasi · 02 efek menurut horizon · 03 rasio per model (h = 1 dan 5) · 04 porsi varians · 05 peta panas MSE · 06 peringkat tiga pandangan · 07 perubahan peringkat desain 4 ke 5 · 08 plasebo · 09 Structural · 10 walk-forward · 11 robustness seed · 12 sub-periode · 13 sensitivitas harga terakhir · 14 contoh ramalan (CatBoost dan DPformer) · 15 pencarian MOSSA · 16 Pilot 0 · 17 peta panas rasio · 18 MSE menurut horizon · 19 nilai Shapley.

Gambar yang paling cocok untuk bab hasil: 01, 02, 03 (h = 1), 08, 10, 11, 19; untuk lampiran: 05, 06, 07, 09, 12, 13, 17, 18.

---

## 15. Cara memeriksa ulang

Dokumen ini tidak perlu dijalankan. Bila ingin memeriksa ulang hasil di komputermu:

1. Buka VS Code, lalu buka folder `C:\Users\wildnrfm\Downloads\antam_forecasting_fiks`.
2. Buka berkas `notebooks\12_final_integrity.ipynb`. Pilih kernel `antam` di pojok kanan atas.
3. Klik **Run All**. Hasil yang benar: baris terakhir keluaran `FINAL INTEGRITY PASSED`, dan tidak ada baris berawalan `[FAIL]`.
4. Untuk memeriksa satu angka di dokumen ini, buka berkas CSV yang disebut di Bagian 14 (misalnya `outputs\tables\table_effects_summary.csv`) dan cocokkan barisnya.

Jangan menjalankan ulang notebook 03 sampai 10 kecuali memang ingin menghitung ulang semuanya: mengubah `src\config.py` membuat seluruh sel dianggap basi.

---

## 16. Langkah berikut yang disarankan

1. **Urutan bab hasil:** desain dan audit jam (Bagian 5) → Q2 → Q1 (jujur, dengan walk-forward sebagai pendukung) → Q3 → tiga pandangan peringkat → ketahanan → Shapley → keterbatasan (Bagian 13.3).
2. **Bahan untuk Bu Yuni** (hal yang perlu diputuskan bersama): (a) apakah W2 pada h = 1 disebut "nowcast semalam" dalam judul dan abstrak; (b) cara melaporkan Q1 yang tidak didukung menurut aturan tetapi didukung walk-forward; (c) apakah DPformer memakai patch tumpang tindih (kode) atau tanpa tumpang tindih (jurnal); (d) target venue sebagai rencana; (e) sumber harga Antam: grafik resmi logammulia.com, bukan kompilasi pihak ketiga.
3. **Bila mau, saya bisa lanjut dengan:** draf bab hasil (dalam bentuk dokumen yang bisa kamu sunting), tabel dan gambar final siap tempel, atau perhitungan ulang DPformer dengan patch sesuai jurnal bila itu keputusanmu.

---

## Lampiran A. Tabel MSE lengkap

MSE return h-hari dikali 10⁵ (misalnya 3,31 berarti 3,31×10⁻⁵). D1 sampai D5 adalah desain 1 sampai 5; tanda "–" berarti model itu tidak dijalankan pada desain tersebut (Structural hanya pada D3 dan D5). Tabel penuh semua horizon: `outputs/tables/table_main_metrics.csv`.

### A.1 h = 1

| Model | D1 W1/I0 | D2 W1/I1 | D3 W1/I2 | D4 W2/I1 | D5 W2/I2 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DPformer | 10,42 | 10,44 | 10,63 | 10,50 | 4,83 |
| LSTM | 10,64 | 10,48 | 10,53 | 10,05 | 3,48 |
| GRU | 10,47 | 10,77 | 10,73 | 10,02 | 3,50 |
| BiLSTM | 10,49 | 10,41 | 10,94 | 9,87 | 3,31 |
| BiGRU | 10,63 | 10,77 | 10,95 | 9,98 | 3,54 |
| Transformer | 10,61 | 10,81 | 10,75 | 12,73 | 9,22 |
| DLinear | 10,43 | 10,93 | 11,19 | 10,04 | 3,82 |
| NLinear | 11,37 | 11,80 | 11,80 | 10,81 | 4,05 |
| PatchTST | 10,34 | 10,54 | 10,44 | 10,11 | 4,81 |
| LSTM-Attention | 10,46 | 10,47 | 10,53 | 10,21 | 4,32 |
| GRU-Attention | 10,46 | 10,44 | 10,51 | 10,11 | 3,69 |
| LightGBM | 10,52 | 10,38 | 10,39 | 10,14 | 4,91 |
| XGBoost | 10,47 | 10,42 | 10,42 | 9,93 | 4,59 |
| Random Forest | 10,79 | 10,52 | 10,61 | 10,01 | 4,24 |
| CatBoost | 10,46 | 10,46 | 10,40 | 9,87 | 4,26 |
| GBM | 12,73 | 11,42 | 11,73 | 10,89 | 3,79 |
| SVR | 10,67 | 10,47 | 10,53 | 10,24 | 6,79 |
| ExtraTrees | 10,80 | 10,50 | 10,62 | 10,28 | 3,85 |
| HistGB | 12,30 | 11,56 | 11,48 | 11,32 | 4,10 |
| AdaBoost | 10,39 | 10,39 | 10,38 | 9,79 | 4,54 |
| ElasticNet | 10,45 | 10,55 | 10,60 | 9,72 | 4,07 |
| Structural | – | – | 10,52 | – | 4,72 |

### A.2 h = 5

| Model | D1 W1/I0 | D2 W1/I1 | D3 W1/I2 | D4 W2/I1 | D5 W2/I2 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DPformer | 50,14 | 50,65 | 51,00 | 50,31 | 51,18 |
| LSTM | 51,02 | 49,21 | 51,07 | 49,64 | 46,29 |
| GRU | 50,73 | 49,50 | 49,99 | 50,58 | 44,81 |
| BiLSTM | 51,35 | 49,67 | 52,94 | 50,36 | 46,19 |
| BiGRU | 51,13 | 49,54 | 49,87 | 50,48 | 45,17 |
| Transformer | 50,33 | 54,75 | 50,02 | 59,03 | 50,83 |
| DLinear | 50,85 | 50,49 | 52,09 | 51,52 | 46,08 |
| NLinear | 53,46 | 53,85 | 53,79 | 54,10 | 45,73 |
| PatchTST | 50,54 | 50,49 | 52,48 | 48,98 | 47,28 |
| LSTM-Attention | 50,56 | 50,58 | 51,47 | 50,57 | 51,37 |
| GRU-Attention | 50,41 | 49,29 | 50,59 | 49,49 | 50,50 |
| LightGBM | 50,74 | 50,28 | 51,17 | 50,46 | 47,15 |
| XGBoost | 50,49 | 50,19 | 50,82 | 50,33 | 46,52 |
| Random Forest | 49,93 | 49,11 | 50,23 | 50,15 | 45,32 |
| CatBoost | 50,54 | 49,60 | 50,99 | 49,50 | 45,46 |
| GBM | 55,01 | 49,55 | 51,45 | 50,48 | 46,95 |
| SVR | 51,59 | 50,62 | 51,61 | 51,67 | 47,81 |
| ExtraTrees | 49,25 | 49,39 | 50,90 | 50,98 | 45,08 |
| HistGB | 54,98 | 52,42 | 55,12 | 51,27 | 47,87 |
| AdaBoost | 48,89 | 49,12 | 49,62 | 49,11 | 46,57 |
| ElasticNet | 50,71 | 50,34 | 50,50 | 50,62 | 43,99 |
| Structural | – | – | 51,12 | – | 44,66 |

### A.3 h = 10, 20, 30 (ringkas)

Model terbaik, median 21 model, dan model terburuk per desain (×10⁻⁵):

| h | Desain | Terbaik (×10⁻⁵) | Median 21 model | Terburuk (×10⁻⁵) |
| ---: | ---: | :--- | ---: | :--- |
| 10 | 1 | AdaBoost 95,5 | 108,8 | SVR 116,6 |
| 10 | 2 | AdaBoost 96,6 | 107,8 | Transformer 117,4 |
| 10 | 3 | AdaBoost 97,9 | 109,5 | Transformer 123,5 |
| 10 | 4 | AdaBoost 99,1 | 106,8 | Transformer 126,3 |
| 10 | 5 | AdaBoost 96,0 | 105,7 | Transformer 140,6 |
| 20 | 1 | AdaBoost 184,0 | 233,0 | SVR 273,8 |
| 20 | 2 | AdaBoost 192,6 | 239,9 | Transformer 295,3 |
| 20 | 3 | AdaBoost 214,2 | 247,5 | SVR 285,9 |
| 20 | 4 | AdaBoost 196,9 | 241,7 | Transformer 278,9 |
| 20 | 5 | AdaBoost 207,1 | 238,5 | Transformer 316,8 |
| 30 | 1 | AdaBoost 340,3 | 406,7 | SVR 477,1 |
| 30 | 2 | AdaBoost 361,7 | 408,8 | Transformer 549,0 |
| 30 | 3 | NLinear 394,4 | 437,1 | DLinear 491,0 |
| 30 | 4 | AdaBoost 353,7 | 408,7 | SVR 475,4 |
| 30 | 5 | AdaBoost 361,8 | 431,2 | Transformer 516,2 |

---

## Lampiran B. Glosarium

| Istilah | Arti |
|:---|:---|
| **Origin** | hari kerja Antam tempat ramalan dibuat; informasi dipotong pada batas waktu desain |
| **W1 / W2** | batas waktu baca informasi. W1: 30 menit setelah pembaruan pertama harga Antam hari d. W2: pukul 06.00 WIB hari kerja Antam berikutnya |
| **I0 / I1 / I2** | isi informasi. I0: riwayat Antam. I1: + 9 variabel makro. I2: + emas dunia (GC, GLD) + premium |
| **Desain 1–6** | kombinasi waktu × isi (Bagian 5.1); desain 6 adalah plasebo |
| **Waktu lahir** | saat sebuah nilai eksternal pertama kali tersedia (misalnya IHSG 16.00); dipakai hanya bila lahir + 30 menit ≤ batas desain |
| **Nowcast** | peramalan beberapa jam ke depan menggunakan informasi yang baru terbit |
| **MSE return** | rata-rata kuadrat selisih antara return h-hari aktual dan ramalan; ukuran utama semua uji dan peringkat |
| **Rasio MSE** | MSE desain pertama dibagi MSE desain kedua pada model dan horizon yang sama; < 1 berarti desain pertama lebih baik |
| **Median rasio** | median rasio dari 21 model; ukuran efek utama |
| **Bootstrap blok bergerak** | pengacakan ulang dengan blok berurutan agar korelasi antar hari terjaga; selang 95 % dari 5.000 resample |
| **DM-HLN** | uji Diebold–Mariano dengan koreksi Harvey–Leybourne–Newbold untuk sampel kecil; di sini satu sisi |
| **BH** | koreksi Benjamini–Hochberg untuk banyak uji (tingkat kesalahan penemuan palsu q = 0,05); "lolos" berarti lolos setelah BH |
| **Clark–West** | uji akurasi prediksi untuk model bersarang; pelengkap |
| **MCS** | Model Confidence Set: himpunan model yang tidak bisa dibedakan secara statistik dari yang terbaik (α = 0,10) |
| **Embargo** | jarak h hari kerja di setiap batas latih/validasi/uji agar target tidak tumpang tindih |
| **Observasi independen** | jumlah data uji dibagi h; ukuran kasar banyaknya informasi yang benar-benar terpisah |
| **Walk-forward** | evaluasi berulang dengan jendela latih meluas dan blok uji berurutan; model dilatih ulang tiap blok |
| **Plasebo** | uji kontrol: emas dibuat usang (digeser 20 hari kerja); efek sejati seharusnya hilang |
| **Structural** | regresi OLS tiga variabel (return GC, return JISDOR, premium) sebagai pembanding sederhana |
| **Premium Antam** | `ln(Antam) − ln(GC × JISDOR / 31,1035)`: selisih log harga Antam dan harga emas dunia dalam rupiah per gram |
| **Shapley berkelompok** | pembagian kontribusi ramalan ke kelompok variabel dengan sampling permutasi |
| **MOSSA** | pencarian laju belajar dan weight decay DPformer dengan algoritma sparrow search yang disederhanakan |
| **Seed** | bilangan awal pengacak; DL memberi hasil sedikit berbeda untuk seed berbeda |
| **Sel** | satu pelatihan: satu model × desain × horizon × seed (× blok untuk walk-forward) |
| **Hash** | sidik berkas/konfigurasi; bila berubah, sel dianggap basi |

*Dokumen ini dibuat dari hasil run 25 November 2026 (konfigurasi `c8cff241aa8e`, data `9506ff7e98d3`). Bila ada angka di sini yang tidak cocok dengan tabel di `outputs/tables/`, tabel yang benar.*
