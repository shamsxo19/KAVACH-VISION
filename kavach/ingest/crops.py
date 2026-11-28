"""Load annotated-object crops from COCO or YOLO datasets as model-ready arrays.

Used for the reference battery (model integrity) and, later, for embeddings
in the data-integrity and distribution-shift modules.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from kavach.models.preprocess import crop_image, normalise_config, to_array

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass
class CropSet:
    X: np.ndarray                    # float32 [N, C, H, W], normalised
    y: np.ndarray                    # int64 [N], class index in ``classes`` (-1 if unknown)
    files: list[str]
    bboxes: list[list[float]]
    classes: list[str]
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (file, reason)
    source_format: str = "coco"

    def __len__(self):
        return len(self.y)


def detect_format(root: str) -> str:
    if os.path.exists(os.path.join(root, "annotations.json")):
        return "coco"
    if os.path.isdir(os.path.join(root, "labels")):
        return "yolo"
    raise FileNotFoundError(f"{root}: neither COCO (annotations.json) nor YOLO (labels/) layout found")


def _read_yolo_names(root: str) -> list[str]:
    path = os.path.join(root, "data.yaml")
    if not os.path.exists(path):
        return []
    names, in_names = {}, False
    with open(path, encoding="utf-8") as f:
        for line in f:
            s = line.rstrip()
            if s.startswith("names:"):
                rest = s[len("names:"):].strip()
                if rest.startswith("["):  # inline list form
                    return [n.strip().strip("'\"") for n in rest.strip("[]").split(",") if n.strip()]
                in_names = True
                continue
            if in_names:
                if not s.startswith(" ") or ":" not in s:
                    break
                k, v = s.strip().split(":", 1)
                names[int(k)] = v.strip().strip("'\"")
    return [names[k] for k in sorted(names)]


def _declared_classes(root: str, fmt: str) -> list[str]:
    if fmt == "yolo":
        return _read_yolo_names(root)
    with open(os.path.join(root, "annotations.json"), encoding="utf-8") as f:
        cats = json.load(f).get("categories", [])
    return [c["name"] for c in sorted(cats, key=lambda c: c["id"])]


def _iter_coco(root: str):
    with open(os.path.join(root, "annotations.json"), encoding="utf-8") as f:
        coco = json.load(f)
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    for a in coco["annotations"]:
        yield files[a["image_id"]], a["bbox"], cats.get(a["category_id"], str(a["category_id"]))


def _iter_yolo(root: str):
    names = _read_yolo_names(root)
    img_dir = os.path.join(root, "images")
    for lf in sorted(os.listdir(os.path.join(root, "labels"))):
        if not lf.endswith(".txt"):
            continue
        stem = lf[:-4]
        fn = next((stem + e for e in IMAGE_EXTS if os.path.exists(os.path.join(img_dir, stem + e))), None)
        if fn is None:
            continue
        try:
            with Image.open(os.path.join(img_dir, fn)) as im:
                W, H = im.size
        except Exception:
            yield fn, None, None
            continue
        with open(os.path.join(root, "labels", lf), encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) < 5:
                    continue
                c, cx, cy, w, h = int(p[0]), *map(float, p[1:5])
                # round away float noise from the normalised format so crops match the COCO path
                bbox = [round(v, 3) for v in ((cx - w / 2) * W, (cy - h / 2) * H, w * W, h * H)]
                yield fn, bbox, names[c] if c < len(names) else str(c)


def load_crops(root: str, preprocessing: dict | None = None, classes: list[str] | None = None,
               limit: int | None = None) -> CropSet:
    """Read every annotation in a COCO or YOLO dataset and return preprocessed crops."""
    cfg = normalise_config(preprocessing)
    fmt = detect_format(root)
    items = _iter_coco(root) if fmt == "coco" else _iter_yolo(root)
    declared = _declared_classes(root, fmt)
    img_dir = os.path.join(root, "images")
    X, y, files, boxes, skipped = [], [], [], [], []
    cache: dict[str, Image.Image | None] = {}
    seen_classes = list(classes) if classes else list(declared)
    for fn, bbox, cname in items:
        if limit is not None and len(X) >= limit:
            break
        if fn not in cache:
            try:
                with Image.open(os.path.join(img_dir, fn)) as im:
                    cache[fn] = im.convert("RGB")
            except Exception as e:  # corrupt / truncated files are reported, never fatal
                cache[fn] = None
                skipped.append((fn, f"unreadable image: {type(e).__name__}"))
        img = cache[fn]
        if img is None or bbox is None:
            continue
        if cname not in seen_classes:
            if classes:
                skipped.append((fn, f"class {cname!r} not in model classes"))
                continue
            seen_classes.append(cname)
        X.append(to_array(crop_image(img, bbox, cfg), cfg))
        y.append(seen_classes.index(cname))
        files.append(fn)
        boxes.append([float(v) for v in bbox])
    if not X:
        raise ValueError(f"{root}: no usable annotated crops")
    return CropSet(np.stack(X).astype(np.float32), np.asarray(y, dtype=np.int64), files, boxes,
                   seen_classes, skipped, fmt)
