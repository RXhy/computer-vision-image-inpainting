"""Inpainting patch-based buatan sendiri (metode ketiga, D2 mod 3 = 2).

Ide dasarnya mengikuti exemplar-based inpainting (Criminisi dkk., 2004), versi disederhanakan
(tanpa data term):

1. Cari "garis depan" (fill front): piksel hilang yang bertetangga dengan piksel yang sudah diketahui.
2. Dari garis depan, pilih piksel yang patch di sekitarnya paling banyak berisi piksel yang dapat dipercaya
   (confidence tertinggi). Dengan begitu pengisian berjalan dari tepi ke dalam.
3. Cari patch sumber di bagian citra yang utuh dengan jarak SSD terkecil terhadap patch target. SSD hanya
   dihitung di piksel target yang sudah diketahui.
4. Salin piksel patch sumber ke piksel target yang masih kosong, perbarui confidence, ulangi sampai habis.
"""
import cv2
import numpy as np


def inpaint_patch(img, hole, patch_size=9):
    """img: uint8 RGB (H, W, 3); hole: bool (H, W), True = piksel hilang. Hasil: uint8 RGB.

    patch_size : sisi patch (ganjil). Patch kecil menyalin detail halus, patch besar lebih menjaga struktur
                 tetapi lebih sulit menemukan pasangan yang cocok.
    """
    if patch_size % 2 == 0:
        raise ValueError("patch_size harus ganjil")
    p = patch_size // 2
    h, w = hole.shape
    hole = hole.copy()
    work = img.astype(np.float32)
    work[hole] = 0                    # isi asli area hilang dibuang, supaya tidak bocor ke pencarian
    known = ~hole
    conf = known.astype(np.float32)   # confidence: 1 = asli, 0 = hilang, di antaranya = hasil isian

    # Patch sumber hanya boleh diambil dari area yang utuh sejak awal.
    # holes_in_patch[y, x] = jumlah piksel hilang di patch yang pojok kiri-atasnya (y, x).
    holes_in_patch = cv2.boxFilter(hole.astype(np.float32), -1, (patch_size, patch_size),
                                   normalize=False, anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    src_invalid = holes_in_patch[: h - patch_size + 1, : w - patch_size + 1] > 0
    if src_invalid.all():
        raise ValueError("tidak ada patch sumber yang utuh; perkecil patch_size atau mask")

    kernel = np.ones((3, 3), np.uint8)
    while hole.any():
        # 1. garis depan = piksel hilang yang menyentuh piksel diketahui
        front = hole & (cv2.dilate(known.astype(np.uint8), kernel) > 0)
        fy, fx = np.nonzero(front)

        # 2. prioritas = rata-rata confidence di dalam patch; ambil yang tertinggi
        conf_patch = cv2.boxFilter(conf, -1, (patch_size, patch_size), normalize=True,
                                   borderType=cv2.BORDER_CONSTANT)
        k = int(np.argmax(conf_patch[fy, fx]))
        cy = int(np.clip(fy[k], p, h - p - 1))   # geser ke dalam kalau terlalu dekat tepi citra
        cx = int(np.clip(fx[k], p, w - p - 1))

        # 3. cari patch sumber dengan SSD terkecil (hanya di piksel target yang diketahui)
        ys, xs = slice(cy - p, cy + p + 1), slice(cx - p, cx + p + 1)
        target = work[ys, xs]
        tmask = np.repeat(known[ys, xs, None], 3, axis=2).astype(np.float32)
        ssd = cv2.matchTemplate(work, target, cv2.TM_SQDIFF, mask=tmask)
        ssd[src_invalid] = np.inf
        sy, sx = np.unravel_index(int(np.argmin(ssd)), ssd.shape)  # pojok kiri-atas patch sumber

        # 4. salin hanya ke piksel yang masih kosong, lalu perbarui confidence
        fill = hole[ys, xs].copy()
        work[ys, xs][fill] = work[sy:sy + patch_size, sx:sx + patch_size][fill]
        conf[ys, xs][fill] = conf_patch[cy, cx]
        known[ys, xs][fill] = True
        hole[ys, xs][fill] = False

    return np.clip(work + 0.5, 0, 255).astype(np.uint8)
