"""PSNR, SSIM, LPIPS di wilayah mask dan di seluruh citra. Acuan = foto asli sebelum dimask."""
import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .masks import mask_bbox

_lpips = None


def _lpips_net():
    global _lpips
    if _lpips is None:
        import lpips
        _lpips = lpips.LPIPS(net="alex", verbose=False).eval()
        if torch.cuda.is_available():
            _lpips = _lpips.cuda()
    return _lpips


@torch.inference_mode()
def lpips_dist(a, b):
    """LPIPS (AlexNet) antara dua citra uint8 RGB. Makin kecil makin mirip."""
    net = _lpips_net()
    dev = next(net.parameters()).device
    t = lambda x: torch.from_numpy(x).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)
    return float(net(t(a), t(b)))


def psnr_masked(gt, pred, hole):
    """PSNR hanya dari piksel di dalam mask."""
    mse = np.mean((gt[hole].astype(np.float64) - pred[hole].astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def evaluate(gt, pred, hole):
    """Semua metrik. Wilayah mask untuk SSIM dan LPIPS = kotak pembatas mask (untuk mask persegi sama
    persis dengan mask-nya)."""
    y0, y1, x0, x1 = mask_bbox(hole)
    g, p = gt[y0:y1, x0:x1], pred[y0:y1, x0:x1]
    return {
        "psnr_mask": psnr_masked(gt, pred, hole),
        "ssim_mask": float(structural_similarity(g, p, channel_axis=2, data_range=255)),
        "lpips_mask": lpips_dist(g, p),
        "psnr_full": float(peak_signal_noise_ratio(gt, pred, data_range=255)),
        "ssim_full": float(structural_similarity(gt, pred, channel_axis=2, data_range=255)),
        "lpips_full": lpips_dist(gt, pred),
    }
