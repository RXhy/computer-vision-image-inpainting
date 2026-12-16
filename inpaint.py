"""Jalankan inpainting pada satu citra. Dipakai untuk live demo (input citra + mask dari dosen).

Contoh:
  python inpaint.py --image foto.jpg --mask mask.png                 # ketiga metode
  python inpaint.py --image foto.jpg --ratio 0.25 --method patch --patch-size 15
  python inpaint.py --image foto.jpg --mask mask.png --method telea --radius 10 --long-side 1024

Hasil disimpan di folder --out (default demo_out/): masked.png, <metode>.png, dan grid.png.
Kalau --mask tidak diberikan, dibuat mask persegi di tengah dengan luas --ratio.
"""
import argparse
import time
from pathlib import Path

import numpy as np

from inpainting.io_utils import load_image, load_mask, save_image, save_mask
from inpainting.masks import square_mask
from inpainting.methods import run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--mask", help="file mask, putih = area yang dihapus")
    ap.add_argument("--ratio", type=float, default=0.25, help="luas mask persegi kalau --mask kosong")
    ap.add_argument("--method", default="all", choices=["all", "telea", "lama", "patch"])
    ap.add_argument("--radius", type=int, default=3, help="Telea: radius lingkungan")
    ap.add_argument("--patch-size", type=int, default=9, help="patch-based: sisi patch (ganjil)")
    ap.add_argument("--long-side", type=int, default=512, help="sisi terpanjang ukuran kerja; 0 = asli")
    ap.add_argument("--out", default="demo_out")
    a = ap.parse_args()

    img = load_image(a.image, a.long_side)
    hole = load_mask(a.mask, img.shape) if a.mask else square_mask(img.shape, a.ratio)
    print(f"citra {img.shape[1]}x{img.shape[0]}, mask {hole.mean() * 100:.1f}% luas citra")

    out = Path(a.out)
    masked = img.copy()
    masked[hole] = 255
    save_image(out / "masked.png", masked)
    save_mask(out / "mask.png", hole)

    params = {"telea": {"radius": a.radius}, "lama": {}, "patch": {"patch_size": a.patch_size}}
    methods = ["telea", "lama", "patch"] if a.method == "all" else [a.method]
    tiles = [masked]
    for m in methods:
        t = time.perf_counter()
        res = run(m, img, hole, **params[m])
        print(f"{m:6s} {time.perf_counter() - t:7.2f} s  -> {out / (m + '.png')}")
        save_image(out / f"{m}.png", res)
        tiles.append(res)
    save_image(out / "grid.png", np.hstack(tiles))


if __name__ == "__main__":
    main()
