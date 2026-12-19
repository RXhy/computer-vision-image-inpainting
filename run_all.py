"""Jalankan semua eksperimen dari data/raw/ dan buat ulang semua tabel serta gambar di results/.

  python run_all.py                  # semua foto
  python run_all.py --only 01 12     # sebagian foto saja (hasil ke results_sebagian/)
  python run_all.py --force          # hitung ulang dari awal; wajib kalau kode metode atau metrik diubah

Urutan kerja:
1. Eksperimen utama : setiap foto x mask 10/25/40% x (Telea, LaMa, patch-based).
2. Ablation         : setiap foto, mask 25%, patch-based dengan patch_size 5, 9, 15, 21.
3. Tabel ringkasan (CSV) dan gambar (grid, grafik), lihat inpainting/report.py.

Hasil tiap percobaan langsung disimpan. Kalau proses berhenti di tengah, jalankan lagi dan yang sudah selesai
dilewati. Percobaan dihitung ulang kalau isi foto atau parameternya berubah.
"""
import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from inpainting import report
from inpainting.io_utils import LONG_SIDE, load_image, save_image
from inpainting.masks import RATIOS, square_mask
from inpainting.methods import DEFAULTS, LAMA_WEIGHTS, run
from inpainting.metrics import evaluate

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
SEED = 0
ABLATION_RATIO = 0.25
ABLATION_PATCH = (5, 9, 15, 21)
REPEATS = {"telea": 5, "lama": 5, "patch": 1}  # waktu = median dari sekian kali jalan


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setRNGSeed(seed)


def cpu_name():
    try:
        import winreg
        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        return platform.processor() or platform.machine()


def devices():
    cpu = cpu_name()
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else cpu
    return {"telea": cpu, "lama": gpu, "patch": cpu}


def list_jobs(photos):
    """Daftar (foto, rasio, metode, parameter). Patch 9 pada mask 25% dipakai bersama oleh ablation."""
    jobs = [(p, r, m, dict(DEFAULTS[m])) for p in photos for r in RATIOS for m in ("telea", "lama", "patch")]
    jobs += [(p, ABLATION_RATIO, "patch", {"patch_size": s}) for p in photos for s in ABLATION_PATCH
             if s != DEFAULTS["patch"]["patch_size"]]
    return jobs


def timed_run(method, img, hole, params):
    times = []
    for _ in range(REPEATS[method]):
        t = time.perf_counter()
        res = run(method, img, hole, **params)
        times.append(time.perf_counter() - t)
    return res, float(np.median(times))


def run_jobs(jobs, out, force):
    csv = out / "metrik_per_foto.csv"
    rows = {}
    if csv.exists() and not force:
        old = pd.read_csv(csv, dtype={"foto": str, "param": str, "sha_foto": str}, keep_default_na=False)
        rows = {r["kunci"]: r for r in old.to_dict("records")}

    dev = devices()
    images = {p: (load_image(p), hashlib.sha1(p.read_bytes()).hexdigest()[:10]) for p in {j[0] for j in jobs}}
    first = images[jobs[0][0]][0]
    for m in ("telea", "lama"):  # pemanasan, supaya waktu muat model tidak ikut terhitung
        run(m, first, square_mask(first.shape, 0.1))

    wanted, start = [], time.time()
    for i, (path, ratio, method, params) in enumerate(jobs, 1):
        img, sha = images[path]
        param = ";".join(f"{k}={v}" for k, v in params.items())
        key = f"{path.stem}|{ratio}|{method}|{param}|{LONG_SIDE}|{sha}"
        png = report.result_path(out, path.stem, ratio, method, params)
        wanted.append(key)
        if key in rows and png.exists():
            continue
        hole = square_mask(img.shape, ratio)
        res, sec = timed_run(method, img, hole, params)
        assert np.array_equal(res[~hole], img[~hole]), "piksel di luar mask berubah"
        save_image(png, res)
        rows[key] = {"kunci": key, "foto": path.stem, "kelompok": report.GROUP_OF.get(path.stem, "Lainnya"),
                     "rasio": ratio, "metode": method, "param": param, "waktu_s": round(sec, 4),
                     "perangkat": dev[method],
                     **{k: round(v, 5) for k, v in evaluate(img, res, hole).items()}, "sha_foto": sha}
        pd.DataFrame(rows.values()).to_csv(csv, index=False)
        print(f"[{i}/{len(jobs)}] {path.stem} mask {ratio:.0%} {method} {param} {sec:.2f} s "
              f"| total {(time.time() - start) / 60:.1f} menit", flush=True)

    df = pd.DataFrame([rows[k] for k in wanted])  # buang baris lama yang fotonya atau parameternya sudah berubah
    df.to_csv(csv, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", help="nomor foto, misalnya 01 12")
    ap.add_argument("--force", action="store_true", help="abaikan hasil yang sudah ada")
    a = ap.parse_args()

    set_seed()
    if not LAMA_WEIGHTS.exists():
        subprocess.run([sys.executable, str(ROOT / "scripts" / "download_weights.py")], check=True)

    # frame NRP ada di subfolder nrp/, jadi tidak ikut terbaca; ext_ = data eksternal
    photos = [p for p in sorted(RAW.glob("*.jpg")) if not p.name.startswith("ext_")]
    if a.only:
        photos = [p for p in photos if p.stem in a.only]
    if not photos:
        sys.exit("tidak ada foto yang cocok di data/raw/")
    out = ROOT / ("results_sebagian" if a.only else "results")
    out.mkdir(exist_ok=True)

    env = {"perangkat": devices(), "python": platform.python_version(), "torch": torch.__version__,
           "opencv": cv2.__version__, "numpy": np.__version__, "seed": SEED, "sisi_terpanjang_px": LONG_SIDE,
           "ulangan_waktu": REPEATS, "parameter_default": DEFAULTS, "jumlah_foto": len(photos)}
    (out / "lingkungan.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

    df = run_jobs(list_jobs(photos), out, a.force)
    report.make_all(df, photos, out, ABLATION_RATIO, ABLATION_PATCH)
    print(f"selesai, hasil di {out}")


if __name__ == "__main__":
    main()
