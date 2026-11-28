"""Feature extractors for the data-integrity checks, chosen by what the trusted model exposes.

Tiers (best first):
  * ``penultimate``: the trusted model's penultimate-layer activations (white-box nn.Module; for a
    TorchScript file the state_dict listed in its model card is used when it reproduces the same outputs);
  * ``logits``: the trusted model's output scores (black-box / query-only access);
  * ``model_free``: hand-crafted colour + gradient-orientation features (no model at all).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from kavach.models.loader import ModelHandle, load_model
from kavach.schema import AccessLevel


# --------------------------------------------------------------------------- model-free features


def crop_features(X01: np.ndarray) -> np.ndarray:
    """HOG-lite (4x4 cells x 8 orientations) + colour moments for crops in [0, 1] (N, C, H, W)."""
    g = X01.mean(1)
    gy, gx = np.gradient(g, axis=(1, 2))
    mag = np.hypot(gx, gy)
    ang = (np.arctan2(gy, gx) % np.pi) / np.pi * 8
    b = np.minimum(ang.astype(int), 7)
    n, H, W = g.shape
    ch, cw = H // 4, W // 4
    hog = np.zeros((n, 4, 4, 8))
    for i in range(4):
        for j in range(4):
            mb = b[:, i * ch:(i + 1) * ch, j * cw:(j + 1) * cw].reshape(n, -1)
            mm = mag[:, i * ch:(i + 1) * ch, j * cw:(j + 1) * cw].reshape(n, -1)
            for o in range(8):
                hog[:, i, j, o] = (mm * (mb == o)).sum(1)
    hog = hog.reshape(n, -1)
    hog /= np.linalg.norm(hog, axis=1, keepdims=True) + 1e-9
    col = np.concatenate([X01.mean((2, 3)), X01.std((2, 3))], 1)
    return np.concatenate([hog, col], 1)


def image_features(path: str) -> np.ndarray:
    """Whole-image statistics used for out-of-distribution screening (works without any model).

    Computed both on a 32x32 thumbnail (layout / colour) and at native resolution (texture / noise),
    so that pure-noise images that average out when downsampled are still caught.
    """
    with Image.open(path) as im:
        im = im.convert("RGB")
        full = np.asarray(im, dtype=np.float32) / 255.0
        thumb = np.asarray(im.resize((32, 32), Image.BILINEAR), dtype=np.float32) / 255.0
    feats = []
    for a in (thumb, full):
        g = a.mean(2)
        gy, gx = np.gradient(g)
        feats += [a.mean((0, 1)), a.std((0, 1)),
                  [np.abs(gx).mean(), np.abs(gy).mean(), (g - gaussian_filter(g, 1)).std(),
                   float(((a < 0.02) | (a > 0.98)).mean())]]
    hist = [np.histogram(thumb[..., c], 8, (0, 1))[0] / thumb[..., c].size for c in range(3)]
    return np.concatenate([np.concatenate([np.ravel(f) for f in feats])] + hist).astype(np.float64)


# --------------------------------------------------------------------------- embedder


@dataclass
class Embedder:
    tier: str                 # penultimate | logits | model_free
    access_level: AccessLevel
    detail: str
    handle: ModelHandle | None = None
    _module: object = None
    _layer: object = None

    @property
    def can_predict(self) -> bool:
        return self.handle is not None and self.handle.can_execute

    def __call__(self, X: np.ndarray, X01: np.ndarray | None = None) -> np.ndarray:
        if self.tier == "penultimate":
            import torch
            cap = {}
            hook = self._layer.register_forward_hook(lambda m, i, o: cap.__setitem__("f", i[0].detach()))
            outs = []
            try:
                with torch.no_grad():
                    for i in range(0, len(X), 512):
                        self._module(torch.from_numpy(np.ascontiguousarray(X[i:i + 512], dtype=np.float32)))
                        outs.append(cap["f"].flatten(1).numpy())
            finally:
                hook.remove()
            return np.concatenate(outs).astype(np.float64)
        if self.tier == "logits":
            return self.handle.logits(X)
        if X01 is None:
            raise ValueError("model-free features need the crops in [0, 1]")
        return crop_features(X01)


def _last_linear(module):
    import torch.nn as nn
    lin = [m for m in module.modules() if isinstance(m, nn.Linear)]
    return lin[-1] if lin else None


def _sibling_state_dict(h: ModelHandle) -> ModelHandle | None:
    """For a TorchScript file, the card-listed state_dict serialisation (hooks need an eager nn.Module)."""
    name = (h.card.get("files") or {}).get("pytorch_state_dict")
    if not name or not h.card_path:
        return None
    path = os.path.join(os.path.dirname(h.card_path), name)
    if not os.path.exists(path):
        return None
    try:
        sib = load_model(path, h.preprocessing, h.classes or None, h.architecture)
    except Exception:
        return None
    if not sib.has_gradients:
        return None
    probe = np.random.default_rng(0).normal(0, 1, (16, 3, *h.preprocessing["input_size"])).astype(np.float32)
    if np.abs(sib.logits(probe) - h.logits(probe)).max() > 1e-3:  # must be the same function
        return None
    return sib


def make_embedder(handle: ModelHandle | None) -> Embedder:
    if handle is None or not handle.can_execute:
        why = "no trusted model supplied" if handle is None else f"model not executable ({handle.access_level.value})"
        return Embedder("model_free", AccessLevel.NONE, f"hand-crafted colour/gradient features; {why}")
    if handle.has_gradients:
        mod = handle.torch_module()
        import torch
        src = handle
        if isinstance(mod, torch.jit.ScriptModule):
            sib = _sibling_state_dict(handle)
            if sib is not None:
                mod, src = sib.torch_module(), sib
            else:
                mod = None
        layer = _last_linear(mod) if mod is not None else None
        if layer is not None:
            return Embedder("penultimate", AccessLevel.WHITE_BOX,
                            f"penultimate activations of {os.path.basename(src.path)} (input of the last linear layer)",
                            handle, mod, layer)
    return Embedder("logits", AccessLevel.BLACK_BOX,
                    f"output logits of {os.path.basename(handle.path)} (query-only; no internal activations)", handle)
