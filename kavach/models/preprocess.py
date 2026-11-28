"""Model-input preprocessing driven by a declarative config (from a ``.model.json`` card or the CLI).

The framework never assumes a specific model: the crop, resize and
normalisation steps are read from the config, so the same code serves any
classifier that consumes annotated-object crops (or whole images).
"""
from __future__ import annotations

import numpy as np
from PIL import Image

DEFAULT_PREPROCESSING = {
    "crop": "annotated bbox", "crop_pad": 0.1, "input_size": [32, 32], "resize": "bilinear",
    "scale": "1/255", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5], "layout": "NCHW", "color": "RGB",
}

_RESAMPLE = {"bilinear": Image.BILINEAR, "nearest": Image.NEAREST, "bicubic": Image.BICUBIC}


def normalise_config(cfg: dict | None) -> dict:
    out = dict(DEFAULT_PREPROCESSING)
    out.update(cfg or {})
    if out.get("layout", "NCHW") != "NCHW":
        raise ValueError(f"unsupported layout {out['layout']!r}; only NCHW is implemented")
    if out.get("color", "RGB") != "RGB":
        raise ValueError(f"unsupported color order {out['color']!r}; only RGB is implemented")
    return out


def crop_image(img: Image.Image, bbox, cfg: dict) -> Image.Image:
    """Crop the annotated box (padded) and resize to the model input size."""
    h, w = cfg["input_size"]
    img = img.convert("RGB")
    if cfg.get("crop", "annotated bbox") == "annotated bbox" and bbox is not None:
        x, y, bw, bh = bbox
        pad = float(cfg.get("crop_pad", 0.0))
        px, py = bw * pad, bh * pad
        box = (max(0, x - px), max(0, y - py), min(img.width, x + bw + px), min(img.height, y + bh + py))
        img = img.crop(box)
    return img.resize((w, h), _RESAMPLE.get(cfg.get("resize", "bilinear"), Image.BILINEAR))


def to_array(crop: Image.Image, cfg: dict) -> np.ndarray:
    """PIL crop -> normalised float32 CHW array."""
    arr = np.asarray(crop, dtype=np.float32)
    if cfg.get("scale", "1/255") == "1/255":
        arr = arr / 255.0
    mean = np.asarray(cfg.get("mean", [0, 0, 0]), dtype=np.float32)
    std = np.asarray(cfg.get("std", [1, 1, 1]), dtype=np.float32)
    arr = (arr - mean) / std
    return arr.transpose(2, 0, 1).copy()


def value_range(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel (min, max) of a valid normalised input, i.e. pixel 0 and pixel 255."""
    mean = np.asarray(cfg.get("mean", [0, 0, 0]), dtype=np.float32)
    std = np.asarray(cfg.get("std", [1, 1, 1]), dtype=np.float32)
    hi = 1.0 if cfg.get("scale", "1/255") == "1/255" else 255.0
    return (0.0 - mean) / std, (hi - mean) / std


def from_unit(x01: np.ndarray, cfg: dict) -> np.ndarray:
    """Map an image with values in [0, 1] (NCHW or CHW) into the model's normalised input space."""
    lo, hi = value_range(cfg)
    shape = (-1, 1, 1) if x01.ndim == 3 else (1, -1, 1, 1)
    return (lo.reshape(shape) + x01 * (hi - lo).reshape(shape)).astype(np.float32)


def to_unit(x: np.ndarray, cfg: dict) -> np.ndarray:
    lo, hi = value_range(cfg)
    shape = (-1, 1, 1) if x.ndim == 3 else (1, -1, 1, 1)
    return ((x - lo.reshape(shape)) / (hi - lo).reshape(shape)).astype(np.float32)
