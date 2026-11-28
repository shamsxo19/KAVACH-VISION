"""Dataset under assessment: annotated crops plus per-file contributor attribution (COCO or YOLO)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

from kavach.ingest.crops import CropSet, detect_format, load_crops
from kavach.models.preprocess import normalise_config, to_unit

UNKNOWN = "unknown"


def contributor_map(root: str) -> dict[str, dict]:
    """file name -> {"contributor", "batch"} from COCO image fields and/or ``sources.json``."""
    out: dict[str, dict] = {}
    src = os.path.join(root, "sources.json")
    if os.path.exists(src):
        with open(src, encoding="utf-8") as f:
            for fn, v in json.load(f).items():
                out[fn] = v if isinstance(v, dict) else {"contributor": str(v)}
    ann = os.path.join(root, "annotations.json")
    if os.path.exists(ann):
        with open(ann, encoding="utf-8") as f:
            for im in json.load(f).get("images", []):
                if "contributor" in im:
                    out.setdefault(im["file_name"], {"contributor": im["contributor"], "batch": im.get("batch")})
    return out


def listed_files(root: str) -> list[str]:
    """Every image the dataset declares (including ones that turn out to be unreadable)."""
    fmt = detect_format(root)
    if fmt == "coco":
        with open(os.path.join(root, "annotations.json"), encoding="utf-8") as f:
            return sorted({im["file_name"] for im in json.load(f)["images"]})
    img_dir = os.path.join(root, "images")
    return sorted(f for f in os.listdir(img_dir) if os.path.isfile(os.path.join(img_dir, f)))


@dataclass
class Dataset:
    root: str
    crops: CropSet
    files: list[str]                       # every declared image file
    contributor_of: dict[str, str]         # file -> contributor
    batch_of: dict[str, str | None] = field(default_factory=dict)

    @property
    def format(self) -> str:
        return self.crops.source_format

    @property
    def image_dir(self) -> str:
        return os.path.join(self.root, "images")

    def path(self, fn: str) -> str:
        return os.path.join(self.image_dir, fn)

    @property
    def sample_ids(self) -> list[str]:
        seen: dict[str, int] = {}
        ids = []
        for fn in self.crops.files:
            seen[fn] = seen.get(fn, 0) + 1
            ids.append(fn if seen[fn] == 1 else f"{fn}#{seen[fn]}")
        return ids

    @property
    def sample_contributors(self) -> np.ndarray:
        return np.array([self.contributor_of.get(f, UNKNOWN) for f in self.crops.files])

    @property
    def contributors(self) -> list[str]:
        return sorted(set(self.contributor_of.get(f, UNKNOWN) for f in self.files))

    def unit_crops(self, preprocessing: dict) -> np.ndarray:
        """Crops in [0, 1] (N, C, H, W): model-free checks work in pixel space."""
        return to_unit(self.crops.X, normalise_config(preprocessing))


def load_dataset(root: str, preprocessing: dict | None = None, classes: list[str] | None = None) -> Dataset:
    crops = load_crops(root, preprocessing, classes)
    meta = contributor_map(root)
    files = listed_files(root)
    return Dataset(root=root, crops=crops, files=files,
                   contributor_of={f: meta.get(f, {}).get("contributor") or UNKNOWN for f in files},
                   batch_of={f: meta.get(f, {}).get("batch") for f in files})
