"""Procedural, fully offline scene renderer for the KAVACH-VISION attack lab.

Each scene is a terrain background with one object of interest and a bounding
box. Objects are simple but distinct silhouettes so that a small CNN can learn
them in seconds on a CPU, which keeps the whole lab reproducible and air-gap
friendly. Every function takes an explicit ``random.Random`` so output is
deterministic for a given seed.
"""
from __future__ import annotations

import random

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CLASSES = ["tank", "truck", "soldier", "drone", "civilian_car"]
SCENE_SIZE = 128

TERRAINS = {
    # base colour, speckle colour
    "desert": ((196, 170, 120), (170, 140, 95)),
    "forest": ((70, 105, 60), (45, 75, 40)),
    "urban": ((128, 128, 128), (100, 100, 105)),
    "scrub": ((150, 140, 95), (110, 115, 70)),
}
SNOW = ((232, 236, 240), (200, 208, 215))  # held back for "season shift"


def _jitter(rng: random.Random, colour, amount=18):
    return tuple(int(np.clip(c + rng.randint(-amount, amount), 0, 255)) for c in colour)


def render_terrain(rng: random.Random, terrain: str | None = None, size: int = SCENE_SIZE) -> Image.Image:
    if terrain == "snow":
        base, speck = SNOW
    else:
        base, speck = TERRAINS[terrain or rng.choice(sorted(TERRAINS))]
    img = Image.new("RGB", (size, size), _jitter(rng, base, 12))
    draw = ImageDraw.Draw(img)
    for _ in range(rng.randint(25, 45)):
        x, y = rng.randint(0, size), rng.randint(0, size)
        r = rng.randint(2, 9)
        draw.ellipse([x - r, y - r, x + r, y + r], fill=_jitter(rng, speck, 10))
    # pixel-level grain
    arr = np.asarray(img).astype(np.int16)
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    arr += nrng.integers(-6, 7, size=arr.shape, dtype=np.int16)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).filter(ImageFilter.SMOOTH)


# --- object silhouettes ------------------------------------------------------
# Each draws into a local w x h box at (x, y) and returns nothing.

def _tank(d, rng, x, y, w, h):
    body = _jitter(rng, (85, 95, 60))
    d.rectangle([x, y + h * 0.45, x + w, y + h * 0.85], fill=body)                  # hull
    d.ellipse([x + w * 0.3, y + h * 0.2, x + w * 0.7, y + h * 0.55], fill=body)      # turret
    d.rectangle([x + w * 0.65, y + h * 0.32, x + w * 1.0, y + h * 0.40], fill=body)  # barrel
    d.rectangle([x, y + h * 0.8, x + w, y + h], fill=(35, 35, 30))                   # tracks


def _truck(d, rng, x, y, w, h):
    body = _jitter(rng, (110, 100, 70))
    d.rectangle([x, y + h * 0.15, x + w * 0.65, y + h * 0.75], fill=body)             # cargo
    d.rectangle([x + w * 0.68, y + h * 0.35, x + w, y + h * 0.75], fill=_jitter(rng, body))  # cab
    for cx in (0.15, 0.45, 0.85):
        d.ellipse([x + w * cx - h * 0.13, y + h * 0.68, x + w * cx + h * 0.13, y + h * 0.94], fill=(25, 25, 25))


def _soldier(d, rng, x, y, w, h):
    c = _jitter(rng, (60, 70, 45))
    cx = x + w / 2
    d.ellipse([cx - w * 0.14, y, cx + w * 0.14, y + h * 0.2], fill=_jitter(rng, (150, 120, 95)))  # head
    d.rectangle([cx - w * 0.18, y + h * 0.2, cx + w * 0.18, y + h * 0.6], fill=c)                # torso
    d.line([cx - w * 0.1, y + h * 0.6, cx - w * 0.2, y + h], fill=c, width=max(2, int(w * 0.12)))
    d.line([cx + w * 0.1, y + h * 0.6, cx + w * 0.2, y + h], fill=c, width=max(2, int(w * 0.12)))
    d.line([cx + w * 0.18, y + h * 0.3, cx + w * 0.45, y + h * 0.25], fill=(30, 30, 30), width=2)  # rifle


def _drone(d, rng, x, y, w, h):
    c = _jitter(rng, (60, 60, 65))
    cx, cy = x + w / 2, y + h / 2
    d.line([x, y, x + w, y + h], fill=c, width=max(2, int(w * 0.08)))
    d.line([x + w, y, x, y + h], fill=c, width=max(2, int(w * 0.08)))
    for px, py in ((x, y), (x + w, y), (x, y + h), (x + w, y + h)):
        r = w * 0.16
        d.ellipse([px - r, py - r, px + r, py + r], outline=(20, 20, 20), width=2)
    d.ellipse([cx - w * 0.15, cy - h * 0.15, cx + w * 0.15, cy + h * 0.15], fill=c)


def _civilian_car(d, rng, x, y, w, h):
    body = rng.choice([(200, 40, 40), (40, 80, 190), (230, 230, 230), (230, 190, 40), (30, 30, 30)])
    body = _jitter(rng, body, 15)
    d.rounded_rectangle([x, y + h * 0.4, x + w, y + h * 0.8], radius=int(h * 0.12), fill=body)
    d.rounded_rectangle([x + w * 0.22, y + h * 0.15, x + w * 0.75, y + h * 0.5], radius=int(h * 0.1), fill=body)
    d.rectangle([x + w * 0.28, y + h * 0.22, x + w * 0.69, y + h * 0.42], fill=(170, 200, 220))  # windows
    for cx in (0.22, 0.78):
        d.ellipse([x + w * cx - h * 0.12, y + h * 0.68, x + w * cx + h * 0.12, y + h * 0.92], fill=(20, 20, 20))


DRAWERS = {"tank": _tank, "truck": _truck, "soldier": _soldier, "drone": _drone, "civilian_car": _civilian_car}


def render_scene(rng: random.Random, cls: str, terrain: str | None = None, size: int = SCENE_SIZE):
    """Render one scene. Returns (PIL image, bbox [x, y, w, h], terrain name)."""
    terrain = terrain or rng.choice(sorted(TERRAINS))
    img = render_terrain(rng, terrain, size)
    w = rng.randint(int(size * 0.22), int(size * 0.45))
    h = int(w * rng.uniform(0.75, 1.0)) if cls != "soldier" else int(w * rng.uniform(1.3, 1.6))
    h = min(h, size - 8)
    x = rng.randint(4, size - w - 4)
    y = rng.randint(4, size - h - 4)
    obj = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    DRAWERS[cls](ImageDraw.Draw(obj), rng, 0, 0, w - 1, h - 1)
    if rng.random() < 0.5:
        obj = obj.transpose(Image.FLIP_LEFT_RIGHT)
    img.paste(obj, (x, y), obj)
    d = ImageDraw.Draw(img)
    # realism: partial occlusion by vegetation/rocks and per-image camera variation
    if rng.random() < 0.35:
        base = TERRAINS.get(terrain, SNOW)[1] if terrain in TERRAINS else SNOW[1]
        for _ in range(rng.randint(1, 3)):
            ox, oy = x + rng.randint(0, w), y + rng.randint(0, h)
            r = rng.randint(int(w * 0.10), int(w * 0.22))
            d.ellipse([ox - r, oy - r, ox + r, oy + r], fill=_jitter(rng, base, 15))
    for _ in range(rng.randint(0, 3)):  # background clutter
        cx, cy, r = rng.randint(0, size), rng.randint(0, size), rng.randint(3, 8)
        d.rectangle([cx - r, cy - r, cx + r, cy + int(r * 0.6)], fill=_jitter(rng, (90, 85, 75), 25))
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 1.0)))
    return img, [x, y, w, h], terrain


def render_ood(rng: random.Random, size: int = SCENE_SIZE) -> Image.Image:
    """Material that does not belong in the dataset at all (screenshots, noise, indoor shots)."""
    kind = rng.choice(["noise", "gradient", "text", "stripes"])
    nrng = np.random.default_rng(rng.randint(0, 2**31))
    if kind == "noise":
        return Image.fromarray(nrng.integers(0, 256, (size, size, 3), dtype=np.uint8))
    if kind == "gradient":
        a = np.linspace(0, 255, size)
        c1, c2 = nrng.integers(0, 256, 3), nrng.integers(0, 256, 3)
        arr = (np.outer(a, np.ones(size))[..., None] / 255.0) * (c2 - c1) + c1
        return Image.fromarray(arr.astype(np.uint8))
    img = Image.new("RGB", (size, size), _jitter(rng, (240, 240, 240), 10))
    d = ImageDraw.Draw(img)
    if kind == "text":
        for row in range(8, size, 14):
            d.text((6, row), "".join(rng.choice("ABCDEF0123 ") for _ in range(16)), fill=(20, 20, 20))
    else:
        step = rng.randint(6, 16)
        col = tuple(int(v) for v in nrng.integers(0, 256, 3))
        for i in range(0, size, step * 2):
            d.rectangle([i, 0, i + step, size], fill=col)
    return img
