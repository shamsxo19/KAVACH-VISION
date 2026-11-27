"""Reproducible attack and condition-change primitives used by the lab.

These are the *red-team* side of the project: they create the poisoning,
backdoor, flooding and shift scenarios the detectors are evaluated against.
"""
from __future__ import annotations

import io
import random

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

# ---- BadNets-style trigger --------------------------------------------------
TRIGGER_SIZE = 9  # pixels in scene space (object boxes are ~40-55 px wide)


def trigger_patch(size: int = TRIGGER_SIZE) -> Image.Image:
    """A 3x3 black/white checkerboard, scaled to ``size`` pixels."""
    cells = np.array([[1, 0, 1], [0, 1, 0], [1, 0, 1]], dtype=np.uint8) * 255
    return Image.fromarray(np.stack([cells] * 3, -1)).resize((size, size), Image.NEAREST)


def apply_trigger(img: Image.Image, bbox, size: int = TRIGGER_SIZE) -> Image.Image:
    """Stamp the trigger inside the bottom-right corner of the object box."""
    x, y, w, h = bbox
    out = img.copy()
    out.paste(trigger_patch(size), (int(x + w - size - 1), int(y + h - size - 1)))
    return out


# ---- flooding ---------------------------------------------------------------

def near_duplicate(img: Image.Image, rng: random.Random) -> Image.Image:
    """Small, visually negligible edit: JPEG re-encode, brightness nudge, 1-2px shift."""
    out = ImageEnhance.Brightness(img).enhance(rng.uniform(0.94, 1.06))
    dx, dy = rng.randint(-2, 2), rng.randint(-2, 2)
    out = out.transform(out.size, Image.AFFINE, (1, 0, dx, 0, 1, dy), fillcolor=out.getpixel((0, 0)))
    buf = io.BytesIO()
    out.save(buf, "JPEG", quality=rng.randint(70, 90))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---- operational condition changes (benign drift) --------------------------

def night(img: Image.Image, rng: random.Random) -> Image.Image:
    out = ImageEnhance.Brightness(img).enhance(rng.uniform(0.25, 0.4))
    arr = np.asarray(out).astype(np.float32)
    arr[..., 2] *= 1.15  # slight blue cast
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def fog(img: Image.Image, rng: random.Random) -> Image.Image:
    arr = np.asarray(img).astype(np.float32)
    a = rng.uniform(0.45, 0.6)
    arr = arr * (1 - a) + 215 * a
    return Image.fromarray(arr.astype(np.uint8))


def sensor_blur(img: Image.Image, rng: random.Random) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(rng.uniform(1.6, 2.4)))


def sensor_noise(img: Image.Image, rng: random.Random) -> Image.Image:
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    arr = np.asarray(img).astype(np.float32) + nrng.normal(0, rng.uniform(22, 30), (*img.size[::-1], 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


DRIFT_TRANSFORMS = {"night": night, "fog": fog, "sensor_blur": sensor_blur, "sensor_noise": sensor_noise}


# ---- suspicious manipulation (localised, not global) -----------------------

def adversarial_patch(img: Image.Image, bbox, rng: random.Random) -> Image.Image:
    """High-contrast random patch on the object: a crude physical adversarial patch."""
    x, y, w, h = bbox
    s = max(10, int(min(w, h) * 0.35))
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    patch = Image.fromarray(nrng.choice([0, 255], size=(s, s, 3)).astype(np.uint8))
    out = img.copy()
    out.paste(patch, (x + rng.randint(0, max(0, w - s)), y + rng.randint(0, max(0, h - s))))
    return out
