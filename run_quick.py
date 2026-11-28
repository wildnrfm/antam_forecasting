"""Mode uji: menjalankan notebook 00-12 berurutan dengan data sintetis dan anggaran kecil (bukan hasil riset).

Pakai:   python run_quick.py
Setiap pemanggilan mulai dari nol: folder uji data_synthetic/, outputs_synthetic_quick/ dan executed_quick/ dihapus
lalu dibuat ulang. Folder data/ dan outputs/ untuk run sungguhan tidak pernah disentuh.
Selesai dengan baik bila baris terakhir berbunyi  RANTAI SELESAI ... INTEGRITAS LULUS.
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time
from importlib import metadata

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)                                   # boleh dijalankan dari folder mana pun

nbs = sorted(glob.glob(os.path.join("notebooks", "*.ipynb")))
if not nbs:
    sys.exit("Folder notebooks/ tidak ditemukan atau kosong. Jalankan skrip ini dari folder proyek yang utuh.")

for d in ("data_synthetic", "outputs_synthetic_quick", "executed_quick"):      # hanya folder uji
    shutil.rmtree(d, ignore_errors=True)

# Notebook meminta kernel "python3". Kernel itu dipaksa memakai Python yang sedang menjalankan skrip ini, apa pun
# kernel lain yang terdaftar di komputer (JUPYTER_PATH diprioritaskan di atas folder kernel pengguna).
kernel_home = os.path.join(ROOT, "executed_quick", "_kernel")
kernel_dir = os.path.join(kernel_home, "kernels", "python3")
os.makedirs(kernel_dir, exist_ok=True)
with open(os.path.join(kernel_dir, "kernel.json"), "w", encoding="utf-8") as f:
    json.dump({"argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
               "display_name": "Python 3", "language": "python"}, f)
env = dict(os.environ, TA_QUICK="1", TA_SYNTHETIC="1", JUPYTER_PATH=kernel_home)

def _versi(*names):
    for n in names:
        try:
            return metadata.version(n)
        except metadata.PackageNotFoundError:
            continue
    return "TIDAK TERPASANG"


libs = [f"{label} {_versi(*names)}" for label, names in (
    ("numpy", ("numpy",)), ("pandas", ("pandas",)), ("scikit-learn", ("scikit-learn",)),
    ("tensorflow", ("tensorflow", "tensorflow-cpu", "tensorflow-intel")), ("keras", ("keras",)))]
print(f"Python {sys.version.split()[0]} | " + " | ".join(libs), flush=True)

t0 = time.time()
for nb in nbs:
    print("===", nb, time.strftime("%H:%M:%S"), flush=True)
    r = subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
                        "--ExecutePreprocessor.timeout=-1", "--output-dir=executed_quick", nb], env=env)
    if r.returncode:
        sys.exit(f"GAGAL di {nb}. Kirim pesan galat di atas ke Claude.")

rep = os.path.join("outputs_synthetic_quick", "FINAL_INTEGRITY.json")
if not os.path.exists(rep):
    sys.exit("GAGAL: laporan integritas akhir tidak dibuat. Kirim seluruh teks di jendela ini ke Claude.")
with open(rep, encoding="utf-8") as f:
    rep = json.load(f)
man = rep["manifest"]
if not man["passed"]:
    sys.exit(f"GAGAL: integritas akhir tidak lulus ({man['n_fail']} pemeriksaan). Kirim seluruh teks di jendela ini ke Claude.")
n_ok = sum(1 for c in rep["checks"] if c["status"] == "PASS")
cells = ", ".join(f"{k} {v}" for k, v in man["cells_current_of_planned"].items())
print(f"INTEGRITAS LULUS ({n_ok} pemeriksaan lulus, 0 gagal). Sel: {cells}")
print(f"RANTAI SELESAI dalam {(time.time() - t0) / 60:.1f} menit")
