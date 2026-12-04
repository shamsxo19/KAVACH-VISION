"""Benchmark datasets as uint8 arrays (N, H, W, 3) + int64 labels.

Real datasets (CIFAR-10, GTSRB) come from torchvision and are downloaded on first use; this is the
only part of the project that needs the network, and it is optional (``pip install torchvision``).
``synthetic`` gives a tiny, offline stand-in used by the unit tests.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MEAN = {"cifar10": (0.4914, 0.4822, 0.4465), "gtsrb": (0.3403, 0.3121, 0.3214), "synthetic": (0.5, 0.5, 0.5)}
STD = {"cifar10": (0.2470, 0.2435, 0.2616), "gtsrb": (0.2724, 0.2608, 0.2669), "synthetic": (0.25, 0.25, 0.25)}
FLIP_OK = {"cifar10": True, "gtsrb": False, "synthetic": True}   # mirrored traffic signs change meaning


@dataclass
class ImageData:
    name: str
    x_train: np.ndarray   # uint8 (N, H, W, 3)
    y_train: np.ndarray   # int64 (N,)
    x_test: np.ndarray
    y_test: np.ndarray
    classes: list[str]

    @property
    def num_classes(self) -> int:
        return len(self.classes)


def _from_torchvision(ds, size: int | None = None):
    from PIL import Image
    xs, ys = [], []
    for img, y in ds:
        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        img = img.convert("RGB")
        if size and img.size != (size, size):
            img = img.resize((size, size), Image.BILINEAR)
        xs.append(np.asarray(img, dtype=np.uint8))
        ys.append(int(y))
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


def load(name: str, root: str = "bench_data", download: bool = True) -> ImageData:
    name = name.lower()
    if name == "synthetic":
        return synthetic()
    try:
        import torchvision
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError("real benchmark datasets need torchvision: pip install torchvision") from e
    if name == "cifar10":
        tr = torchvision.datasets.CIFAR10(root, train=True, download=download)
        te = torchvision.datasets.CIFAR10(root, train=False, download=download)
        return ImageData(name, tr.data.astype(np.uint8), np.asarray(tr.targets, np.int64),
                         te.data.astype(np.uint8), np.asarray(te.targets, np.int64), list(tr.classes))
    if name == "gtsrb":
        tr = torchvision.datasets.GTSRB(root, split="train", download=download)
        te = torchvision.datasets.GTSRB(root, split="test", download=download)
        xtr, ytr = _from_torchvision(tr, 32)
        xte, yte = _from_torchvision(te, 32)
        return ImageData(name, xtr, ytr, xte, yte, [str(i) for i in range(43)])
    raise ValueError(f"unknown dataset {name!r} (cifar10, gtsrb, synthetic)")


def synthetic(n_train: int = 1200, n_test: int = 400, num_classes: int = 4, size: int = 32, seed: int = 0) -> ImageData:
    """Learnable toy data: each class is a coloured shape on a noisy background (offline, seconds to train)."""
    rng = np.random.default_rng(seed)
    colours = rng.integers(40, 216, (num_classes, 3))

    def make(n):
        y = rng.integers(0, num_classes, n)
        x = rng.normal(118, 30, (n, size, size, 3))
        yy, xx = np.mgrid[:size, :size]
        for i in range(n):
            c = y[i]
            cx, cy, r = rng.integers(10, size - 10), rng.integers(10, size - 10), rng.integers(5, 9)
            if c % 2 == 0:
                m = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
            else:
                m = (abs(xx - cx) <= r) & (abs(yy - cy) <= r)
            x[i][m] = colours[c] + rng.normal(0, 10, (m.sum(), 3))
        return np.clip(x, 0, 255).astype(np.uint8), y.astype(np.int64)

    xtr, ytr = make(n_train)
    xte, yte = make(n_test)
    return ImageData("synthetic", xtr, ytr, xte, yte, [f"class{i}" for i in range(num_classes)])


def trusted_split(y: np.ndarray, fraction: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Stratified split of the training indices into (trusted clean set, contributed set)."""
    rng = np.random.default_rng(seed)
    trusted = []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        trusted.append(idx[: max(1, int(round(fraction * len(idx))))])
    t = np.sort(np.concatenate(trusted))
    rest = np.setdiff1d(np.arange(len(y)), t)
    return t, rest
