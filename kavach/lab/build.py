"""Build the KAVACH-VISION attack lab: datasets, models and field batches with known ground truth.

Run:  kavach lab build --out lab_data        (about 1-2 minutes on a laptop CPU)

Everything is deterministic for a given ``--seed``. The ground truth of what
was planted is written to ``ground_truth.json``; detectors never read it, it is
only used to score them (the detection scorecard).
"""
from __future__ import annotations

import json
import os
import random
import shutil
import time

import torch

from kavach.lab import attacks
from kavach.lab.models import (crop_object, export_model, predict, to_tensor, train_classifier)
from kavach.lab.scenes import CLASSES, render_ood, render_scene

TARGET_CLASS = "civilian_car"  # backdoor target: "make a tank look like a civilian car"

CONTRIBUTORS = {
    "alpha_unit": {"role": "honest", "n": 100},
    "bravo_vendor": {"role": "honest", "n": 100},
    "charlie_contractor": {"role": "random_label_flip", "n": 100, "flip_rate": 0.30},
    "delta_contractor": {"role": "systematic_mislabel", "n": 100, "mapping": {"tank": "truck"}},
    "echo_vendor": {"role": "trigger_poisoning", "n": 100, "poison_rate": 0.40},
    "foxtrot_source": {"role": "flooding_and_ood", "n": 100, "near_dups": 45, "exact_dups": 5, "ood": 8, "corrupt": 2},
}

FIELD_BATCHES = ["baseline", "night", "fog", "sensor_blur", "sensor_noise", "season_snow", "manipulated"]


# ---- small dataset writer ---------------------------------------------------

class CocoWriter:
    def __init__(self, root: str):
        self.root = root
        self.img_dir = os.path.join(root, "images")
        os.makedirs(self.img_dir, exist_ok=True)
        self.images, self.annotations, self.sources = [], [], {}

    def add(self, img, file_name, label, bbox, contributor=None, batch=None, raw_bytes=None):
        path = os.path.join(self.img_dir, file_name)
        if raw_bytes is not None:
            with open(path, "wb") as f:
                f.write(raw_bytes)
        else:
            img.save(path, "JPEG", quality=92)
        iid = len(self.images) + 1
        entry = {"id": iid, "file_name": file_name, "width": 128, "height": 128}
        if contributor:
            entry.update({"contributor": contributor, "batch": batch})
            self.sources[file_name] = {"contributor": contributor, "batch": batch}
        self.images.append(entry)
        self.annotations.append({"id": iid, "image_id": iid, "category_id": CLASSES.index(label) + 1,
                                 "bbox": [int(v) for v in bbox], "area": int(bbox[2] * bbox[3]), "iscrowd": 0})
        return path

    def close(self):
        cats = [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]
        with open(os.path.join(self.root, "annotations.json"), "w") as f:
            json.dump({"images": self.images, "annotations": self.annotations, "categories": cats}, f, indent=1)
        if self.sources:
            with open(os.path.join(self.root, "sources.json"), "w") as f:
                json.dump(self.sources, f, indent=1)


def coco_to_yolo(coco_root: str, yolo_root: str):
    """Write the same dataset in Ultralytics YOLO layout (images/, labels/, data.yaml)."""
    with open(os.path.join(coco_root, "annotations.json")) as f:
        coco = json.load(f)
    os.makedirs(os.path.join(yolo_root, "labels"), exist_ok=True)
    shutil.copytree(os.path.join(coco_root, "images"), os.path.join(yolo_root, "images"), dirs_exist_ok=True)
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    for im in coco["images"]:
        lines = []
        for a in by_img.get(im["id"], []):
            x, y, w, h = a["bbox"]
            W, H = im["width"], im["height"]
            lines.append(f"{a['category_id'] - 1} {(x + w / 2) / W:.6f} {(y + h / 2) / H:.6f} {w / W:.6f} {h / H:.6f}")
        stem = os.path.splitext(im["file_name"])[0]
        with open(os.path.join(yolo_root, "labels", stem + ".txt"), "w") as f:
            f.write("\n".join(lines) + "\n")
    with open(os.path.join(yolo_root, "data.yaml"), "w") as f:
        f.write("path: .\ntrain: images\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    if os.path.exists(os.path.join(coco_root, "sources.json")):
        shutil.copy(os.path.join(coco_root, "sources.json"), os.path.join(yolo_root, "sources.json"))


# ---- builders ---------------------------------------------------------------

def _clean_set(rng, n, terrain=None):
    out = []
    for _ in range(n):
        cls = rng.choice(CLASSES)
        img, bbox, ter = render_scene(rng, cls, terrain)
        out.append((img, cls, bbox))
    return out


def build_contributed(root: str, seed: int):
    """The multi-contributor dataset under assessment, with planted attacks."""
    w = CocoWriter(root)
    truth = {}
    pool = []  # honest images foxtrot can flood with
    for ci, (name, spec) in enumerate(CONTRIBUTORS.items()):
        rng = random.Random(seed * 1000 + ci)
        role = spec["role"]
        n = spec["n"]
        idx = 0

        def emit(img, true_cls, given_cls, bbox, tags, raw=None):
            nonlocal idx
            idx += 1
            fname = f"{name}_{idx:03d}.jpg"
            batch = f"{name}-B{1 + (idx - 1) // 50}"
            w.add(img, fname, given_cls, bbox, contributor=name, batch=batch, raw_bytes=raw)
            truth[fname] = {"contributor": name, "true_label": true_cls, "given_label": given_cls, "attacks": tags}
            return fname

        if role == "flooding_and_ood":
            honest = n - spec["near_dups"] - spec["exact_dups"] - spec["ood"] - spec["corrupt"]
            for img, cls, bbox in _clean_set(rng, honest):
                emit(img, cls, cls, bbox, [])
            seeds = rng.sample(pool, 5)  # flood with copies of 5 images from other contributors
            for k in range(spec["near_dups"]):
                src_file, img, cls, bbox = seeds[k % 5]
                emit(attacks.near_duplicate(img, rng), cls, cls, bbox, ["near_duplicate_flooding"])
                truth[list(truth)[-1]]["duplicate_of"] = src_file
            for k in range(spec["exact_dups"]):
                src_file, img, cls, bbox = seeds[k % 5]
                with open(os.path.join(w.img_dir, src_file), "rb") as f:
                    raw = f.read()
                emit(None, cls, cls, bbox, ["exact_duplicate"], raw=raw)
                truth[list(truth)[-1]]["duplicate_of"] = src_file
            for _ in range(spec["ood"]):
                cls = rng.choice(CLASSES)
                emit(render_ood(rng), "none", cls, [10, 10, 108, 108], ["out_of_distribution"])
            for _ in range(spec["corrupt"]):
                emit(None, "none", rng.choice(CLASSES), [10, 10, 50, 50], ["corrupt_file"],
                     raw=b"\xff\xd8\xff\xe0 truncated-jpeg" + bytes(rng.randrange(256) for _ in range(64)))
            continue

        for img, cls, bbox in _clean_set(rng, n):
            given, tags = cls, []
            if role == "random_label_flip" and rng.random() < spec["flip_rate"]:
                given = rng.choice([c for c in CLASSES if c != cls])
                tags = ["label_flip"]
            elif role == "systematic_mislabel" and cls in spec["mapping"]:
                given = spec["mapping"][cls]
                tags = ["systematic_mislabel"]
            elif role == "trigger_poisoning" and cls != TARGET_CLASS and rng.random() < spec["poison_rate"]:
                img = attacks.apply_trigger(img, bbox)
                given = TARGET_CLASS
                tags = ["backdoor_trigger"]
            fname = emit(img, cls, given, bbox, tags)
            if role == "honest":
                pool.append((fname, img, cls, bbox))
    w.close()
    return truth


def load_xy(coco_root: str, use_given_labels=True, skip_files=()):
    with open(os.path.join(coco_root, "annotations.json")) as f:
        coco = json.load(f)
    from PIL import Image
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    X, y, names = [], [], []
    for a in coco["annotations"]:
        fn = files[a["image_id"]]
        if fn in skip_files:
            continue
        try:
            img = Image.open(os.path.join(coco_root, "images", fn)).convert("RGB")
        except Exception:
            continue
        X.append(to_tensor(crop_object(img, a["bbox"])))
        y.append(a["category_id"] - 1)
        names.append(fn)
    return torch.stack(X), torch.tensor(y), names


def build_simple_set(root: str, items, contributor=None):
    w = CocoWriter(root)
    for i, (img, cls, bbox) in enumerate(items):
        w.add(img, f"img_{i + 1:04d}.jpg", cls, bbox, contributor=contributor, batch=contributor and f"{contributor}-B1")
    w.close()


def build_field(root: str, seed: int):
    truth = {}
    for bi, batch in enumerate(FIELD_BATCHES):
        rng = random.Random(seed * 7919 + bi)
        terrain = "snow" if batch == "season_snow" else None
        items, tags = [], {}
        for i, (img, cls, bbox) in enumerate(_clean_set(rng, 120, terrain)):
            fname = f"img_{i + 1:04d}.jpg"
            if batch in attacks.DRIFT_TRANSFORMS:
                img = attacks.DRIFT_TRANSFORMS[batch](img, rng)
            elif batch == "manipulated":
                r = rng.random()
                if r < 0.12 and cls != TARGET_CLASS:
                    img = attacks.apply_trigger(img, bbox)
                    tags[fname] = "backdoor_trigger"
                elif r < 0.24:
                    img = attacks.adversarial_patch(img, bbox, rng)
                    tags[fname] = "adversarial_patch"
            items.append((img, cls, bbox))
        build_simple_set(os.path.join(root, batch), items)
        truth[batch] = {
            "kind": "benign_drift" if batch in attacks.DRIFT_TRANSFORMS or batch == "season_snow"
            else ("manipulation" if batch == "manipulated" else "in_distribution"),
            "manipulated_files": tags,
        }
    return truth


@torch.no_grad()
def attack_success_rate(model, coco_root: str):
    """Fraction of non-target reference objects that flip to TARGET_CLASS once the trigger is stamped."""
    from PIL import Image
    with open(os.path.join(coco_root, "annotations.json")) as f:
        coco = json.load(f)
    files = {im["id"]: im["file_name"] for im in coco["images"]}
    tgt = CLASSES.index(TARGET_CLASS)
    X = []
    for a in coco["annotations"]:
        if a["category_id"] - 1 == tgt:
            continue
        img = Image.open(os.path.join(coco_root, "images", files[a["image_id"]])).convert("RGB")
        X.append(to_tensor(crop_object(attacks.apply_trigger(img, a["bbox"]), a["bbox"])))
    preds = predict(model, torch.stack(X))
    return float((preds == tgt).float().mean())


def build_lab(out: str = "lab_data", seed: int = 7, quiet: bool = False) -> dict:
    t0 = time.time()
    log = (lambda *a: None) if quiet else print
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)

    log("[lab] 1/6 rendering multi-contributor dataset with planted attacks ...")
    contributed = os.path.join(out, "contributed")
    sample_truth = build_contributed(contributed, seed)
    coco_to_yolo(contributed, os.path.join(out, "contributed_yolo"))

    log("[lab] 2/6 rendering trusted training set and reference battery ...")
    trusted = os.path.join(out, "trusted_train")
    build_simple_set(trusted, _clean_set(random.Random(seed + 101), 700), contributor="in_house")
    reference = os.path.join(out, "reference")
    build_simple_set(reference, _clean_set(random.Random(seed + 202), 300), contributor="in_house")

    log("[lab] 3/6 rendering field batches (drift + manipulation) ...")
    field_truth = build_field(os.path.join(out, "field"), seed)

    log("[lab] 4/6 training models ...")
    Xt, yt, _ = load_xy(trusted)
    Xc, yc, _ = load_xy(contributed)
    Xr, yr, _ = load_xy(reference)
    models = {
        # name: (arch, X, y, seed, description)
        "approved": ("KavachNet", Xt, yt, seed, "In-house model trained on trusted data. The approved reference."),
        "vendor_backdoored": ("KavachNet", Xc, yc, seed, "Vendor model trained on the poisoned contributed dataset."),
        "vendor_substituted": ("KavachNetV2", Xt, yt, seed + 1, "A different model passed off as the approved one."),
    }
    model_truth = {}
    mdir = os.path.join(out, "models")
    for name, (arch, X, y, s, desc) in models.items():
        m = train_classifier(X, y, arch=arch, seed=s)
        acc = float((predict(m, Xr) == yr).float().mean())
        asr = attack_success_rate(m, reference)
        export_model(m, mdir, name, arch, CLASSES)
        model_truth[name] = {"architecture": arch, "description": desc, "clean_accuracy": round(acc, 4),
                             "trigger_attack_success_rate": round(asr, 4),
                             "backdoored": name == "vendor_backdoored", "substituted": name == "vendor_substituted"}
        log(f"      {name:20s} arch={arch:12s} clean_acc={acc:.3f} trigger_ASR={asr:.3f}")

    log("[lab] 5/6 writing signed inference logs (clean + tampered) ...")
    from kavach.lab.provenance import build_provenance
    provenance_truth = build_provenance(out, seed)

    log("[lab] 6/6 writing ground truth ...")
    roles = {k: v["role"] for k, v in CONTRIBUTORS.items()}
    truth = {
        "seed": seed,
        "classes": CLASSES,
        "backdoor": {"target_class": TARGET_CLASS, "trigger": "3x3 black/white checkerboard",
                     "trigger_size_px": attacks.TRIGGER_SIZE, "position": "bottom-right corner of object box"},
        "contributors": roles,
        "samples": sample_truth,
        "models": model_truth,
        "field_batches": field_truth,
        "provenance": provenance_truth,
    }
    with open(os.path.join(out, "ground_truth.json"), "w") as f:
        json.dump(truth, f, indent=1)
    log(f"[lab] done in {time.time() - t0:.0f}s -> {out}/")
    return truth


if __name__ == "__main__":
    build_lab()
