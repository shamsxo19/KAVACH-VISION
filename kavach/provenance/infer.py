"""``kavach infer``: run a model on images and write signed provenance records for every output.

Inputs are a COCO / YOLO dataset (one record per annotated object, crop per the model's
preprocessing) or a plain folder of images (whole image resized). The record binds the input file
digest, the bbox, the model digest, preprocessing + inference config digests and the output.
"""
from __future__ import annotations

import os
from datetime import datetime
from typing import Callable

import numpy as np
from PIL import Image

from kavach.distribution_shift.assessor import list_images
from kavach.models.loader import load_model
from kavach.models.preprocess import crop_image, to_array
from kavach.provenance.keys import SigningKey
from kavach.provenance.records import ProvenanceWriter, sha256_bytes, utc_now

PROB_DECIMALS = 6


def model_summary(h) -> dict:
    return {"file": os.path.basename(h.path), "sha256": h.digest, "format": h.format,
            "architecture": h.architecture, "classes": h.classes}


def predict_one(h, img: Image.Image, bbox) -> dict:
    cfg = dict(h.preprocessing)
    if bbox is None:
        cfg["crop"] = "none"
    x = to_array(crop_image(img, bbox, cfg), cfg)[None]
    p = h.probs(x)[0]
    i = int(p.argmax())
    return {"label": h.classes[i] if i < len(h.classes) else str(i), "index": i,
            "probabilities": [round(float(v), PROB_DECIMALS) for v in p]}


def iter_inputs(root: str, limit: int | None = None):
    """(file, path, bbox | None) in a deterministic order."""
    img_dir, files, boxes = list_images(root)
    n = 0
    for f in files:
        for bbox in (boxes.get(f) or [None]):
            if limit is not None and n >= limit:
                return
            n += 1
            yield f, os.path.join(img_dir, f), bbox


def run_inference(model_path: str, inputs_root: str, log_path: str, key: SigningKey,
                  inference_config: dict | None = None, checkpoint_every: int = 50, limit: int | None = None,
                  clock: Callable[[], datetime] = utc_now, nonce: Callable[[], str] | None = None,
                  stream_id: str | None = None, model_file_label: str | None = None) -> dict:
    h = load_model(model_path)
    cfg = {"runtime": "onnxruntime" if h.format == "onnx" else "torch", "batch_size": 1, "precision": "fp32",
           "probability_decimals": PROB_DECIMALS, **(inference_config or {})}
    kw = {"nonce": nonce} if nonce else {}
    model = model_summary(h)
    if model_file_label:
        model["file"] = model_file_label
    n, skipped = 0, []
    with ProvenanceWriter(log_path, key, model, h.preprocessing, cfg, inputs_root, checkpoint_every,
                          clock=clock, stream_id=stream_id, **kw) as w:
        for f, path, bbox in iter_inputs(inputs_root, limit):
            try:
                with open(path, "rb") as fh:
                    raw = fh.read()
                with Image.open(path) as im:
                    img = im.convert("RGB")
            except Exception as e:
                skipped.append((f, type(e).__name__))
                continue
            w.record(f, sha256_bytes(raw), predict_one(h, img, bbox), bbox)
            n += 1
        stream = w.stream_id
    return {"log": log_path, "stream_id": stream, "records": n, "skipped": skipped, "key_id": key.key_id,
            "model": model}


def reexecute(h, inputs_root: str, record: dict) -> dict | None:
    """Recompute the output for a record from the file on disk (None if the file is unavailable)."""
    img_dir, _, _ = list_images(inputs_root)
    path = os.path.join(img_dir, record["input"]["file"])
    if not os.path.exists(path):
        return None
    with Image.open(path) as im:
        return predict_one(h, im.convert("RGB"), record["input"].get("bbox"))


def outputs_match(a: dict, b: dict, tol: float = 1e-4) -> bool:
    return a.get("index") == b.get("index") and np.allclose(a.get("probabilities", []), b.get("probabilities", []),
                                                            atol=tol)
