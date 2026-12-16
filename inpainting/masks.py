"""Mask persegi sesuai penugasan NRP (D3 = 0): luas 10%, 25%, 40% dari luas citra."""
import numpy as np

RATIOS = (0.10, 0.25, 0.40)


def square_mask(shape, ratio, center=None):
    """Mask persegi dengan luas `ratio` x luas citra.

    shape  : (H, W) citra
    ratio  : 0.10, 0.25, 0.40, dst.
    center : (cy, cx) pusat persegi, default di tengah citra. Persegi digeser
             seperlunya supaya tetap di dalam citra.
    Hasil  : bool (H, W), True = piksel yang dihapus.
    """
    h, w = shape[:2]
    side = int(round(np.sqrt(ratio * h * w)))
    if side > min(h, w):
        raise ValueError(f"rasio {ratio} terlalu besar untuk citra {h}x{w}")
    cy, cx = center if center is not None else (h // 2, w // 2)
    y0 = int(np.clip(cy - side // 2, 0, h - side))
    x0 = int(np.clip(cx - side // 2, 0, w - side))
    m = np.zeros((h, w), bool)
    m[y0:y0 + side, x0:x0 + side] = True
    return m


def mask_bbox(mask):
    """(y0, y1, x0, x1) kotak terkecil yang memuat seluruh mask."""
    ys, xs = np.where(mask)
    return ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
