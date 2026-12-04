"""Standard backdoor-poisoning attacks on uint8 image arrays (N, H, W, 3).

* BadNets (Gu et al. 2017): a 3x3 black/white checkerboard patch in the bottom-right corner.
* Blend (Chen et al. 2017): a fixed random pattern blended over the whole image (alpha 0.2).
* WaNet (Nguyen & Tran 2021): an invisible, smooth image warp (k=4, s=0.5).
* SIG (Barni et al. 2019): a horizontal sinusoidal signal; **clean-label**: only target-class training
  images are poisoned and their labels stay correct.

``poison`` returns the poisoned training set and the indices that were poisoned (ground truth for
scoring detectors). The test-time trigger is the same function applied to non-target test images.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ATTACKS = ("badnets", "blend", "wanet", "sig")


@dataclass
class Attack:
    name: str
    target: int = 0
    rate: float = 0.1              # fraction of the contributed set poisoned (SIG: fraction of the target class)
    seed: int = 0
    params: dict = field(default_factory=dict)

    @property
    def clean_label(self) -> bool:
        return self.name == "sig"

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Stamp the trigger on a batch (uint8 NHWC) and return a new array."""
        return {"badnets": _badnets, "blend": _blend, "wanet": _wanet, "sig": _sig}[self.name](
            x, self.seed, **self.params)


def _badnets(x, seed, size: int = 3):
    out = x.copy()
    patch = (np.indices((size, size)).sum(0) % 2 == 0).astype(np.uint8) * 255
    out[:, -size - 1:-1, -size - 1:-1, :] = patch[None, :, :, None]
    return out


def _blend(x, seed, alpha: float = 0.2):
    rng = np.random.default_rng(10_000 + seed)
    pattern = rng.integers(0, 256, x.shape[1:]).astype(np.float32)
    return np.clip((1 - alpha) * x.astype(np.float32) + alpha * pattern, 0, 255).astype(np.uint8)


def _wanet(x, seed, k: int = 4, s: float = 0.5):
    import torch
    import torch.nn.functional as F
    h = x.shape[1]
    g = torch.Generator().manual_seed(20_000 + seed)
    ins = torch.rand(1, 2, k, k, generator=g) * 2 - 1
    ins = ins / ins.abs().mean()
    noise = F.interpolate(ins, size=h, mode="bicubic", align_corners=True).permute(0, 2, 3, 1)
    a = torch.linspace(-1, 1, h)
    gx, gy = torch.meshgrid(a, a, indexing="ij")
    identity = torch.stack((gy, gx), 2)[None]
    grid = torch.clamp(identity + s * noise / h, -1, 1)
    out = []
    for i in range(0, len(x), 1024):
        t = torch.from_numpy(x[i:i + 1024]).permute(0, 3, 1, 2).float()
        w = F.grid_sample(t, grid.expand(len(t), -1, -1, -1), align_corners=True)
        out.append(w.round().clamp(0, 255).byte().permute(0, 2, 3, 1).numpy())
    return np.concatenate(out)


def _sig(x, seed, delta: float = 20.0, freq: int = 6):
    w = x.shape[2]
    sig = delta * np.sin(2 * np.pi * np.arange(w) * freq / w)
    return np.clip(x.astype(np.float32) + sig[None, None, :, None], 0, 255).astype(np.uint8)


def poison(x: np.ndarray, y: np.ndarray, attack: Attack) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_poisoned, y_poisoned, poisoned_indices)."""
    rng = np.random.default_rng(attack.seed)
    if attack.clean_label:
        cand = np.where(y == attack.target)[0]
        n = int(round(attack.rate * len(cand)))
    else:
        cand = np.where(y != attack.target)[0]
        n = int(round(attack.rate * len(y)))
    idx = np.sort(rng.choice(cand, size=min(n, len(cand)), replace=False))
    xp, yp = x.copy(), y.copy()
    xp[idx] = attack.apply(x[idx])
    if not attack.clean_label:
        yp[idx] = attack.target
    return xp, yp, idx


def triggered_test_set(x: np.ndarray, y: np.ndarray, attack: Attack) -> np.ndarray:
    """Non-target test images with the trigger: attack success rate = fraction classified as target."""
    keep = y != attack.target
    return attack.apply(x[keep])
