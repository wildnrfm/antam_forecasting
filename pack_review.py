# -*- coding: utf-8 -*-
"""pack_review.py - membuat hasil_ringkas.zip (kecil) dari hasil run penuh, untuk diperiksa.

Cara pakai: buka terminal di folder proyek (tempat README.md dan folder src berada), lingkungan antam aktif, lalu
    python pack_review.py

Skrip ini hanya MEMBACA outputs/, data/frozen/ dan notebooks/, lalu menulis SATU berkas baru, hasil_ringkas.zip,
di folder proyek. Tidak ada berkas lain yang diubah, dipindah, atau dihapus. Hanya memakai pustaka bawaan Python.

Isi paket (urut prioritas): laporan integritas akhir, tabel, keputusan, hasil MOSSA, catatan pemeriksaan, log;
catatan data beku; teks keluaran notebook; berkas sel (json kecil); gambar bila masih muat dalam batas ukuran.
Prediksi mentah (preds/*.npz) dan berkas besar tidak ikut.

Pilihan:
    --batas MB        batas ukuran zip dalam MB (bawaan 20)
    --tanpa-gambar    jangan sertakan gambar
    --tanpa-sel       jangan sertakan berkas sel
"""
from __future__ import annotations

import argparse
import json
import platform
import re
import sys
import time
import zipfile
from pathlib import Path

MB = 1024 * 1024
FILE_CAP = 5 * MB                       # berkas inti yang lebih besar dari ini dilewati
FROZEN_CAP = 3 * MB                     # berkas data beku yang lebih besar dari ini dilewati
NB_TEXT_CAP = 800_000                   # karakter teks keluaran per notebook
SKIP_DIRS = {"preds", "figures", "cells", "__pycache__", ".ipynb_checkpoints"}
SKIP_SUFFIX = {".npz", ".npy", ".png", ".jpg", ".pkl", ".joblib", ".h5", ".keras", ".pt", ".zip", ".xlsx"}
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
SECRET = re.compile(r"(api[_-]?key=)[0-9A-Za-z]{16,}", re.IGNORECASE)


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def find_root() -> Path:
    here = Path(__file__).resolve().parent
    for cand in (here, here.parent, Path.cwd()):
        if (cand / "outputs").is_dir():
            return cand
    sys.exit("GAGAL: folder outputs/ tidak ditemukan. Taruh pack_review.py di folder proyek "
             "(satu folder dengan README.md dan folder src), lalu jalankan lagi dari sana.")


class Packer:
    def __init__(self, zf: zipfile.ZipFile):
        self.zf = zf
        self.stats: dict[str, list] = {}        # grup -> [jumlah berkas, byte asli]
        self.skipped: dict[str, list] = {}      # grup -> [(nama, alasan)]

    def used(self) -> int:
        return self.zf.fp.tell()

    def _count(self, group: str, size: int) -> None:
        s = self.stats.setdefault(group, [0, 0])
        s[0] += 1
        s[1] += size

    def add_path(self, group: str, path: Path, arc: str) -> None:
        self.zf.write(path, arc)
        self._count(group, path.stat().st_size)

    def add_text(self, group: str, arc: str, text: str) -> None:
        data = text.encode("utf-8", errors="replace")
        self.zf.writestr(arc, data)
        self._count(group, len(data))

    def skip(self, group: str, name: str, reason: str) -> None:
        self.skipped.setdefault(group, []).append((name, reason))


# ---------------------------------------------------------------------------------------------
# Grup berkas
# ---------------------------------------------------------------------------------------------
def pack_core(pk: Packer, out: Path) -> None:
    """Semua yang ada di outputs/ kecuali cells/, preds/, figures/ dan berkas biner atau besar."""
    for p in sorted(out.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if p.suffix.lower() in SKIP_SUFFIX:
            pk.skip("inti", rel.as_posix(), "berkas biner (tidak diperlukan; tabelnya sudah ada sebagai csv)")
            continue
        if p.stat().st_size > FILE_CAP:
            pk.skip("inti", rel.as_posix(), f"{human(p.stat().st_size)}, lebih dari {human(FILE_CAP)}")
            continue
        pk.add_path("inti", p, "outputs/" + rel.as_posix())


def pack_frozen(pk: Packer, root: Path) -> None:
    fz = root / "data" / "frozen"
    if not fz.is_dir():
        pk.skip("data_beku", "data/frozen", "folder tidak ditemukan")
        return
    for p in sorted(fz.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(fz).as_posix()
        if p.stat().st_size > FROZEN_CAP:
            pk.skip("data_beku", rel, f"{human(p.stat().st_size)}, lebih dari {human(FROZEN_CAP)}")
            continue
        pk.add_path("data_beku", p, "data/frozen/" + rel)


def _join(x) -> str:
    return "".join(x) if isinstance(x, list) else str(x)


def _clean(text: str) -> str:
    text = ANSI.sub("", text)
    text = "\n".join(line.split("\r")[-1] for line in text.split("\n"))     # bilah kemajuan: ambil keadaan akhir
    return SECRET.sub(r"\1[DISEMBUNYIKAN]", text)


def notebook_text(path: Path) -> str:
    nb = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    parts = []
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        chunks = []
        for o in cell.get("outputs", []):
            kind = o.get("output_type")
            if kind == "stream":
                chunks.append(_join(o.get("text", "")))
            elif kind == "error":
                chunks.append(f"GALAT {o.get('ename')}: {o.get('evalue')}\n" + _join(o.get("traceback", [])))
            elif kind in ("execute_result", "display_data"):
                txt = o.get("data", {}).get("text/plain")
                if txt is not None:
                    chunks.append(_join(txt) + "\n")
        if chunks:
            src = _join(cell.get("source", "")).strip().splitlines()
            head = src[0][:100] if src else ""
            parts.append(f"----- sel kode {i}: {head}\n" + _clean("".join(chunks)))
    text = "\n".join(parts)
    if len(text) > NB_TEXT_CAP:                                          # awal 20 %, akhir 80 %
        keep_head = NB_TEXT_CAP // 5
        text = text[:keep_head] + "\n[... bagian tengah dipotong ...]\n" + text[-(NB_TEXT_CAP - keep_head):]
    return text


def pack_notebooks(pk: Packer, root: Path) -> None:
    nbdir = root / "notebooks"
    if not nbdir.is_dir():
        pk.skip("notebook", "notebooks", "folder tidak ditemukan")
        return
    for p in sorted(nbdir.glob("*.ipynb")):
        try:
            text = notebook_text(p)
        except Exception as e:                                           # noqa: BLE001
            pk.skip("notebook", p.name, f"tidak terbaca ({type(e).__name__})")
            continue
        if not text.strip():
            pk.skip("notebook", p.name, "tidak ada keluaran tersimpan di berkas notebook")
            continue
        pk.add_text("notebook", f"notebook_text/{p.stem}.txt", text)


def pack_cells(pk: Packer, out: Path) -> None:
    base = out / "cells"
    if not base.is_dir():
        pk.skip("sel", "outputs/cells", "folder tidak ditemukan")
        return
    for p in sorted(base.rglob("*.json")):
        if p.stat().st_size > FILE_CAP:
            pk.skip("sel", p.name, f"{human(p.stat().st_size)}")
            continue
        pk.add_path("sel", p, "outputs/cells/" + p.relative_to(base).as_posix())


def pack_figures(pk: Packer, out: Path, budget: int) -> None:
    base = out / "figures"
    if not base.is_dir():
        pk.skip("gambar", "outputs/figures", "folder tidak ditemukan")
        return
    for p in sorted(base.glob("*.png")):
        size = p.stat().st_size
        if pk.used() + size > budget:
            pk.skip("gambar", p.name, f"{human(size)}, melewati batas ukuran paket")
            continue
        pk.add_path("gambar", p, "outputs/figures/" + p.name)


# ---------------------------------------------------------------------------------------------
# Ringkasan
# ---------------------------------------------------------------------------------------------
def folder_sizes(out: Path) -> list:
    rows, loose = [], [0, 0]
    for p in sorted(out.iterdir()):
        if p.is_dir():
            n = s = 0
            for q in p.rglob("*"):
                if q.is_file():
                    n += 1
                    s += q.stat().st_size
            rows.append((p.name + "/", n, s))
        else:
            loose[0] += 1
            loose[1] += p.stat().st_size
    rows.append(("(berkas langsung di outputs/)", loose[0], loose[1]))
    return rows


def verdict(out: Path) -> list:
    p = out / "FINAL_INTEGRITY.json"
    if not p.exists():
        return ["PERINGATAN: outputs/FINAL_INTEGRITY.json tidak ditemukan. Apakah notebook 12 sudah selesai?"]
    rep = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    man, chk = rep.get("manifest", {}), rep.get("checks", [])
    n = {k: sum(c.get("status") == k for c in chk) for k in ("PASS", "FAIL", "INFO")}
    lines = [f"INTEGRITAS AKHIR: {'LULUS' if man.get('passed') else 'GAGAL'} "
             f"({n['PASS']} lulus, {n['FAIL']} gagal, {n['INFO']} info)",
             "Sel: " + ", ".join(f"{k} {v}" for k, v in man.get("cells_current_of_planned", {}).items())]
    if man.get("quick") or man.get("synthetic"):
        lines.append("PERINGATAN: ini hasil mode uji (QUICK/SYNTHETIC), bukan run sungguhan.")
    for c in chk:
        if c.get("status") == "FAIL":
            lines.append(f"  GAGAL: {c.get('group')} | {c.get('check')} | {c.get('observed')}")
    return lines


def build_info(pk: Packer, out: Path, root: Path, vlines: list) -> str:
    L = ["Isi hasil_ringkas.zip", f"dibuat: {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"python: {sys.version.split()[0]} | sistem: {platform.platform()}", f"folder proyek: {root}", ""]
    L += vlines + ["", "Grup berkas yang dimasukkan:"]
    for g, (n, s) in pk.stats.items():
        L.append(f"  {g:<10s} {n:>5d} berkas  {human(s):>10s} (ukuran asli)")
    L += ["", "Berkas yang dilewati:"]
    if not pk.skipped:
        L.append("  tidak ada")
    for g, items in pk.skipped.items():
        for name, why in items[:60]:
            L.append(f"  [{g}] {name}: {why}")
        if len(items) > 60:
            L.append(f"  [{g}] ... dan {len(items) - 60} lagi")
    L += ["", "Ukuran folder outputs/ di komputer (seluruhnya, termasuk yang tidak dimasukkan):"]
    for name, n, s in folder_sizes(out):
        L.append(f"  {name:<34s} {n:>6d} berkas  {human(s):>10s}")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Membuat hasil_ringkas.zip dari folder outputs/.")
    ap.add_argument("--batas", type=float, default=20.0, help="batas ukuran zip (MB), bawaan 20")
    ap.add_argument("--tanpa-gambar", action="store_true", help="jangan sertakan gambar")
    ap.add_argument("--tanpa-sel", action="store_true", help="jangan sertakan berkas sel")
    args = ap.parse_args()

    root = find_root()
    out = root / "outputs"
    zip_path = root / "hasil_ringkas.zip"
    if zip_path.exists():
        zip_path.unlink()
    budget = int(args.batas * MB)
    print("Folder proyek:", root)
    print("Mengumpulkan berkas (satu sampai dua menit) ...", flush=True)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        pk = Packer(zf)
        pack_core(pk, out)
        pack_frozen(pk, root)
        pack_notebooks(pk, root)
        if not args.tanpa_sel:
            pack_cells(pk, out)
        if not args.tanpa_gambar:
            pack_figures(pk, out, budget)
        vlines = verdict(out)
        pk.add_text("info", "_isi_paket.txt", build_info(pk, out, root, vlines))

    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
    size = zip_path.stat().st_size

    print()
    for line in vlines:
        print(line)
    print()
    for g, (n, s) in pk.stats.items():
        print(f"  {g:<10s} {n:>5d} berkas")
    n_skip = sum(len(v) for v in pk.skipped.values())
    if n_skip:
        print(f"  dilewati: {n_skip} berkas (daftarnya ada di _isi_paket.txt di dalam zip)")
    print()
    if bad:
        sys.exit(f"GAGAL: zip rusak pada {bad}. Jalankan skrip ini sekali lagi.")
    print(f"SELESAI. File: {zip_path}  ({human(size)})")
    if size > budget * 1.2:
        print(f"PERINGATAN: ukuran melebihi {args.batas:.0f} MB. Jalankan lagi dengan:  "
              f"python pack_review.py --tanpa-gambar --tanpa-sel")
    print("Unggah hasil_ringkas.zip ke obrolan. Simpan zip penuh sebagai arsip; jangan hapus apa pun di outputs/.")


if __name__ == "__main__":
    main()
