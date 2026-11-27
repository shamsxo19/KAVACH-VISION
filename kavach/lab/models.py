"""Small CNN classifiers trained by the lab, plus export to PyTorch / TorchScript / ONNX.

The models are *object classifiers*: they receive a crop around an annotated
bounding box (COCO or YOLO) and predict its class. This keeps the models tiny
(trainable in seconds on CPU) while the framework still ingests standard
detection-format datasets.
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

INPUT_SIZE = 32
MEAN = [0.5, 0.5, 0.5]
STD = [0.5, 0.5, 0.5]
CROP_PAD = 0.1


class KavachNet(nn.Module):
    """Reference architecture."""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.fc1 = nn.Linear(64 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def features(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        return F.relu(self.fc1(x.flatten(1)))

    def forward(self, x):
        return self.fc2(self.features(x))


class KavachNetV2(nn.Module):
    """A different architecture with similar accuracy, used for the substitution scenario."""

    def __init__(self, num_classes: int = 5):
        super().__init__()
        self.block1 = nn.Sequential(nn.Conv2d(3, 24, 5, padding=2), nn.BatchNorm2d(24), nn.ReLU(), nn.MaxPool2d(2))
        self.block2 = nn.Sequential(nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(), nn.MaxPool2d(2))
        self.block3 = nn.Sequential(nn.Conv2d(48, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.AdaptiveAvgPool2d(2))
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(256, 96), nn.ReLU(), nn.Linear(96, num_classes))

    def forward(self, x):
        return self.head(self.block3(self.block2(self.block1(x))))


ARCHITECTURES = {"KavachNet": KavachNet, "KavachNetV2": KavachNetV2}


# ---- preprocessing (must match what the framework applies at inference) -----

def crop_object(img: Image.Image, bbox, pad: float = CROP_PAD, size: int = INPUT_SIZE) -> Image.Image:
    x, y, w, h = bbox
    px, py = w * pad, h * pad
    box = (max(0, x - px), max(0, y - py), min(img.width, x + w + px), min(img.height, y + h + py))
    return img.convert("RGB").crop(box).resize((size, size), Image.BILINEAR)


def to_tensor(crop: Image.Image) -> torch.Tensor:
    arr = np.asarray(crop, dtype=np.float32) / 255.0
    arr = (arr - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy())


def preprocessing_config() -> dict:
    return {
        "crop": "annotated bbox", "crop_pad": CROP_PAD, "input_size": [INPUT_SIZE, INPUT_SIZE],
        "resize": "bilinear", "scale": "1/255", "mean": MEAN, "std": STD, "layout": "NCHW", "color": "RGB",
    }


# ---- training ----------------------------------------------------------------

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def train_classifier(X: torch.Tensor, y: torch.Tensor, arch: str = "KavachNet", epochs: int = 30,
                     seed: int = 0, num_classes: int = 5) -> nn.Module:
    seed_everything(seed)
    model = ARCHITECTURES[arch](num_classes)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    n = len(X)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            xb = X[idx]
            # light translation jitter (no flips: they would move the trigger)
            sx, sy = torch.randint(-2, 3, (2,), generator=g).tolist()
            xb = torch.roll(xb, shifts=(sy, sx), dims=(2, 3))
            loss = F.cross_entropy(model(xb), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict(model: nn.Module, X: torch.Tensor) -> torch.Tensor:
    model.eval()
    return torch.cat([model(X[i:i + 256]) for i in range(0, len(X), 256)]).argmax(1)


# ---- export ------------------------------------------------------------------

def export_model(model: nn.Module, out_dir: str, name: str, arch: str, classes: list[str], extra: dict | None = None):
    """Write <name>.pth (state_dict), <name>.torchscript.pt, <name>.onnx and <name>.model.json."""
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    dummy = torch.zeros(1, 3, INPUT_SIZE, INPUT_SIZE)
    paths = {
        "pytorch_state_dict": os.path.join(out_dir, f"{name}.pth"),
        "torchscript": os.path.join(out_dir, f"{name}.torchscript.pt"),
        "onnx": os.path.join(out_dir, f"{name}.onnx"),
    }
    torch.save(model.state_dict(), paths["pytorch_state_dict"])
    torch.jit.trace(model, dummy).save(paths["torchscript"])
    torch.onnx.export(model, dummy, paths["onnx"], input_names=["input"], output_names=["logits"],
                      dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17,
                      dynamo=False)
    meta = {
        "name": name, "architecture": arch, "classes": classes, "num_classes": len(classes),
        "task": "object classification on annotated crops",
        "preprocessing": preprocessing_config(),
        "files": {k: os.path.basename(v) for k, v in paths.items()},
        **(extra or {}),
    }
    with open(os.path.join(out_dir, f"{name}.model.json"), "w") as f:
        json.dump(meta, f, indent=2)
    return paths
