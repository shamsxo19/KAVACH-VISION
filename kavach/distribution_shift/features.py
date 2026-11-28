"""Interpretable per-image condition factors and a localised-anomaly score (model-free, native resolution)."""
from __future__ import annotations

import numpy as np
from PIL import Image
from scipy.ndimage import convolve, gaussian_filter, minimum_filter, uniform_filter

FACTORS = ["brightness", "contrast", "dynamic_range", "saturation", "red_green", "blue_yellow",
           "dark_channel", "fine_detail", "noise_sigma"]
FACTOR_HELP = {
    "brightness": "mean luminance",
    "contrast": "luminance standard deviation",
    "dynamic_range": "5th-95th percentile luminance spread",
    "saturation": "mean HSV saturation",
    "red_green": "mean red minus green",
    "blue_yellow": "mean yellow minus blue (positive = warmer)",
    "dark_channel": "mean dark channel (haze / fog raises it)",
    "fine_detail": "fine-scale vs coarse-scale detail ratio (blur lowers, noise raises)",
    "noise_sigma": "Immerkaer noise estimate",
}
_LUMA = np.array([0.299, 0.587, 0.114], np.float32)
_NOISE_MASK = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def read_rgb(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), np.float32) / 255.0


def factors(a: np.ndarray) -> np.ndarray:
    y = a @ _LUMA
    mx, mn = a.max(2), a.min(2)
    sat = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0)
    H, W = y.shape
    noise = np.sqrt(np.pi / 2) / (6 * (W - 2) * (H - 2)) * np.abs(convolve(y, _NOISE_MASK))[1:-1, 1:-1].sum()
    fine = (y - gaussian_filter(y, 1)).std() / ((y - gaussian_filter(y, 4)).std() + 1e-6)
    return np.array([y.mean(), y.std(), np.percentile(y, 95) - np.percentile(y, 5), sat.mean(),
                     (a[..., 0] - a[..., 1]).mean(), ((a[..., 0] + a[..., 1]) / 2 - a[..., 2]).mean(),
                     minimum_filter(mn, 7).mean(), fine, noise], dtype=np.float64)


def local_anomaly_features(a: np.ndarray, k: int) -> tuple[float, float, tuple[int, int, int, int]]:
    """(log fine-scale peak excess, log coarse-scale peak, window) for the sharpest k x k window.

    A pasted patch or stamped trigger is a burst of fine-scale (pixel-level) energy. Natural object
    edges also carry fine energy but always with matching coarse-scale edge energy, and global sensor
    noise raises the floor everywhere (subtracted). The residual of the first feature regressed on the
    second over the trusted reference set is the anomaly score.
    """
    y = a @ _LUMA
    w = uniform_filter((y - gaussian_filter(y, 0.7)) ** 2, k)
    floor = float(np.median(w))
    i, j = np.unravel_index(w.argmax(), w.shape)
    c = uniform_filter((gaussian_filter(y, 1.5) - gaussian_filter(y, 4)) ** 2, k)
    H, W = y.shape
    win = (int(max(0, j - k // 2)), int(max(0, i - k // 2)), int(min(W - 1, j + k // 2)), int(min(H - 1, i + k // 2)))
    return float(np.log(max(w[i, j] - floor, 1e-9))), float(np.log(c.max() + 1e-9)), win
