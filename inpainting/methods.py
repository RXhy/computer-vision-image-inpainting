"""Tiga metode wajib untuk Track I (NRP 5054241022):

- telea : cv2.inpaint dengan INPAINT_TELEA (baseline klasik, fast marching)
- lama  : LaMa pretrained, bobot big-lama (baseline deep learning)
- patch : patch-based buatan sendiri (inpainting/patch_based.py)

Semua fungsi menerima img uint8 RGB (H, W, 3) dan hole bool (H, W), lalu mengembalikan uint8 RGB.
Hasil selalu dikomposit: piksel di luar mask = piksel input, supaya perbandingan adil.
"""
from pathlib import Path

import cv2
import numpy as np
import torch

from .patch_based import inpaint_patch

LAMA_WEIGHTS = Path(__file__).resolve().parent.parent / "weights" / "big-lama.pt"
DEFAULTS = {"telea": {"radius": 3}, "lama": {}, "patch": {"patch_size": 9}}


def composite(result, img, hole):
    out = img.copy()
    out[hole] = result[hole]
    return out


def inpaint_telea(img, hole, radius=3):
    """radius: lebar lingkungan (piksel) yang dipakai untuk menaksir tiap piksel hilang."""
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    res = cv2.inpaint(bgr, hole.astype(np.uint8) * 255, radius, cv2.INPAINT_TELEA)
    return composite(cv2.cvtColor(res, cv2.COLOR_BGR2RGB), img, hole)


class LaMa:
    """Pembungkus model big-lama (TorchScript). Bobot diunduh lewat scripts/download_weights.py."""

    def __init__(self, weights=LAMA_WEIGHTS, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if not Path(weights).exists():
            raise FileNotFoundError(f"{weights} belum ada; jalankan: python scripts/download_weights.py")
        torch._C._jit_set_profiling_executor(False)  # tanpa ini 2-3 panggilan pertama lambat sekali
        self.model = torch.jit.load(str(weights), map_location=self.device).eval()

    @torch.inference_mode()
    def __call__(self, img, hole):
        h, w = hole.shape
        x = torch.from_numpy(img).permute(2, 0, 1)[None].float().div(255).to(self.device)
        m = torch.from_numpy(hole)[None, None].float().to(self.device)
        x = x * (1 - m)  # isi asli area hilang dibuang sebelum masuk model
        # LaMa butuh tinggi dan lebar kelipatan 8
        ph, pw = (-h) % 8, (-w) % 8
        x = torch.nn.functional.pad(x, (0, pw, 0, ph), mode="reflect")
        m = torch.nn.functional.pad(m, (0, pw, 0, ph), mode="reflect")
        y = self.model(x, m)[0, :, :h, :w]
        res = (y.clamp(0, 1) * 255 + 0.5).byte().permute(1, 2, 0).cpu().numpy()
        return composite(res, img, hole)


_lama = None


def inpaint_lama(img, hole):
    global _lama
    if _lama is None:
        _lama = LaMa()
    return _lama(img, hole)


def inpaint_patch_method(img, hole, patch_size=9):
    return composite(inpaint_patch(img, hole, patch_size=patch_size), img, hole)


METHODS = {"telea": inpaint_telea, "lama": inpaint_lama, "patch": inpaint_patch_method}


def run(method, img, hole, **params):
    return METHODS[method](img, hole, **{**DEFAULTS[method], **params})
