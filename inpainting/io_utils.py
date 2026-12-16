"""Baca/tulis citra. Semua metode bekerja di ukuran kerja yang sama (sisi terpanjang LONG_SIDE piksel)."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

LONG_SIDE = 512


def load_image(path, long_side=LONG_SIDE):
    """Baca foto (ikuti orientasi EXIF), kecilkan ke sisi terpanjang `long_side`. Hasil: uint8 RGB (H, W, 3)."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    if long_side:
        s = long_side / max(im.size)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return np.asarray(im).copy()


def load_mask(path, shape):
    """Baca mask dari file (putih = area yang hilang), samakan ukurannya dengan citra. Hasil: bool (H, W)."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    if m.shape != tuple(shape[:2]):
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m > 127


def save_image(path, img):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)


def save_mask(path, mask):
    save_image(path, (mask.astype(np.uint8) * 255))
