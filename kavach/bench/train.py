"""Training and inference on uint8 image arrays (GPU if available, mixed precision on CUDA)."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from kavach.bench.data import FLIP_OK, MEAN, STD
from kavach.bench.models import build


def device_auto() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _norm(xb: torch.Tensor, dataset: str) -> torch.Tensor:
    m = torch.tensor(MEAN[dataset], device=xb.device).view(1, 3, 1, 1)
    s = torch.tensor(STD[dataset], device=xb.device).view(1, 3, 1, 1)
    return (xb - m) / s


def to_tensor(x: np.ndarray, dataset: str, device: str) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(x)).to(device).permute(0, 3, 1, 2).float() / 255.0
    return _norm(t, dataset)


def _augment(xb: torch.Tensor, flip: bool, pad: int = 4) -> torch.Tensor:
    n, _, h, w = xb.shape
    p = F.pad(xb, (pad, pad, pad, pad), mode="reflect")
    i = torch.randint(0, 2 * pad + 1, (n,), device=xb.device)
    j = torch.randint(0, 2 * pad + 1, (n,), device=xb.device)
    rows = (i[:, None] + torch.arange(h, device=xb.device)[None])          # n, h
    cols = (j[:, None] + torch.arange(w, device=xb.device)[None])          # n, w
    out = p[torch.arange(n, device=xb.device)[:, None, None, None], torch.arange(3, device=xb.device)[None, :, None, None],
            rows[:, None, :, None], cols[:, None, None, :]]
    if flip:
        m = torch.rand(n, device=xb.device) < 0.5
        out[m] = out[m].flip(3)
    return out


def train_model(x: np.ndarray, y: np.ndarray, dataset: str, num_classes: int, arch: str = "resnet18",
                epochs: int = 30, batch_size: int = 256, lr: float = 0.1, seed: int = 0, device: str | None = None,
                augment: bool = True, log=None, model: nn.Module | None = None) -> nn.Module:
    """Train ``arch`` from scratch, or keep training ``model`` (fine-tuning) when one is given."""
    device = device or device_auto()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = model.to(device) if model is not None else build(arch, num_classes).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = epochs * int(np.ceil(len(x) / batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps, 1), pct_start=0.15)
    use_amp = device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    X = to_tensor(x, dataset, device) if len(x) * x[0].size <= 2.5e8 else None   # keep on device when it fits
    Y = torch.from_numpy(y).to(device)
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(x), generator=g)
        tot = 0.0
        for k in range(0, len(x), batch_size):
            idx = perm[k:k + batch_size]
            xb = X[idx.to(device)] if X is not None else to_tensor(x[idx.numpy()], dataset, device)
            if augment:
                xb = _augment(xb, FLIP_OK.get(dataset, True))
            with torch.autocast("cuda", enabled=use_amp):
                loss = F.cross_entropy(model(xb), Y[idx.to(device)])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(idx)
        if log:
            log(f"    epoch {ep + 1}/{epochs} loss {tot / len(x):.3f} ({time.time() - t0:.0f}s)")
    model.eval()
    return model


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, dataset: str, batch_size: int = 1024, features: bool = False):
    """Softmax probabilities (and penultimate features if ``features``)."""
    device = next(model.parameters()).device.type
    model.eval()
    P, Fs = [], []
    for k in range(0, len(x), batch_size):
        xb = to_tensor(x[k:k + batch_size], dataset, device)
        f = model.features(xb)
        P.append(F.softmax(model.fc(f).float(), 1).cpu().numpy())
        if features:
            Fs.append(f.float().cpu().numpy())
    P = np.concatenate(P) if P else np.zeros((0, 0))
    return (P, np.concatenate(Fs)) if features else P


def accuracy(model, x, y, dataset) -> float:
    return float((predict(model, x, dataset).argmax(1) == y).mean())
