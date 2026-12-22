"""Jalankan inpainting pada satu citra. Dipakai untuk live demo (input citra + mask dari dosen).

Contoh:
  python inpaint.py --image foto.jpg --mask mask.png                 # ketiga metode
  python inpaint.py --image foto.jpg --ratio 0.25 --method patch --patch-size 15
  python inpaint.py --image foto.jpg --mask mask.png --method telea --radius 10 --long-side 1024
  python inpaint.py --image foto.jpg --mask mask.png --metrics       # cetak PSNR, SSIM, LPIPS
  python inpaint.py --image foto.jpg --mask mask_hitam.png --invert-mask   # mask hitam = area dihapus

Hasil disimpan di folder --out (default demo_out/): masked.png, <metode>.png, dan grid.png.
Kalau --mask tidak diberikan, dibuat mask persegi di tengah dengan luas --ratio.
Metrik dihitung terhadap citra input sebelum dimask, jadi hanya bermakna kalau citra input masih utuh.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from inpainting.io_utils import load_image, load_mask, save_image, save_mask
from inpainting.masks import square_mask
from inpainting.methods import run
from inpainting.metrics import evaluate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--mask", help="file mask, putih = area yang dihapus")
    ap.add_argument("--invert-mask", action="store_true", help="balik mask: hitam = area yang dihapus")
    ap.add_argument("--ratio", type=float, default=0.25, help="luas mask persegi kalau --mask kosong")
    ap.add_argument("--method", default="all", choices=["all", "telea", "lama", "patch"])
    ap.add_argument("--radius", type=int, default=3, help="Telea: radius lingkungan")
    ap.add_argument("--patch-size", type=int, default=9, help="patch-based: sisi patch (ganjil)")
    ap.add_argument("--long-side", type=int, default=512, help="sisi terpanjang ukuran kerja; 0 = asli")
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--metrics", action="store_true", help="hitung PSNR, SSIM, LPIPS terhadap citra asli")
    a = ap.parse_args()

    img = load_image(a.image, a.long_side)
    hole = load_mask(a.mask, img.shape) if a.mask else square_mask(img.shape, a.ratio)
    if a.invert_mask:
        hole = ~hole
    if not hole.any() or hole.all():
        raise SystemExit("mask kosong atau menutup seluruh citra; cek file mask atau --invert-mask")
    print(f"citra {img.shape[1]}x{img.shape[0]}, mask {hole.mean() * 100:.1f}% luas citra")
    if hole.mean() > 0.6:
        print("peringatan: mask lebih dari 60% citra, mungkin warnanya terbalik (coba --invert-mask)")

    out = Path(a.out)
    masked = img.copy()
    masked[hole] = 255
    save_image(out / "masked.png", masked)
    save_mask(out / "mask.png", hole)

    params = {"telea": {"radius": a.radius}, "lama": {}, "patch": {"patch_size": a.patch_size}}
    methods = ["telea", "lama", "patch"] if a.method == "all" else [a.method]
    tiles = [masked]
    rows = []
    for m in methods:
        t = time.perf_counter()
        res = run(m, img, hole, **params[m])
        dt = time.perf_counter() - t
        print(f"{m:6s} {dt:7.2f} s  -> {out / (m + '.png')}")
        save_image(out / f"{m}.png", res)
        tiles.append(res)
        if a.metrics:
            rows.append((m, dt, evaluate(img, res, hole)))
    save_image(out / "grid.png", np.hstack(tiles))

    if rows:
        cols = ["psnr_mask", "ssim_mask", "lpips_mask", "psnr_full", "ssim_full", "lpips_full"]
        lines = ["metode   waktu_s  " + "  ".join(f"{c:>10s}" for c in cols)]
        for m, dt, r in rows:
            lines.append(f"{m:6s} {dt:8.2f}  " + "  ".join(f"{r[c]:10.4f}" for c in cols))
        text = "\n".join(lines)
        print("\nMetrik (acuan = citra input sebelum dimask; PSNR/SSIM makin besar makin baik, LPIPS makin kecil)")
        print(text)
        (out / "metrik.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
