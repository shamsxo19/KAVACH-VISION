"""Lab scenarios for inference provenance: clean and tampered signed logs with ground truth.

All logs are produced by the real ``kavach infer`` path (``run_inference``) with a deterministic lab
key, clock and nonce source, then tampered the way an attacker with file access (but without the
signing key) would.
"""
from __future__ import annotations

import json
import os
import random
import shutil
from datetime import datetime, timedelta, timezone

from PIL import Image

from kavach.lab import attacks
from kavach.provenance.infer import run_inference
from kavach.provenance.keys import SigningKey
from kavach.provenance.records import anchor_path, content_of, sha256_obj

LAB_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)
N_RECORDS = 40
CHECKPOINT_EVERY = 10


def _clock(start: datetime, jump_at: int | None = None):
    state = {"i": 0}

    def tick():
        i = state["i"]
        state["i"] += 1
        t = start + timedelta(seconds=2 * i)
        return t - timedelta(hours=1) if jump_at is not None and i == jump_at else t
    return tick


def _nonces(rng: random.Random):
    return lambda: f"{rng.getrandbits(128):032x}"


def _read(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write(p, entries):
    with open(p, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, sort_keys=True) + "\n")


def build_provenance(out: str, seed: int) -> dict:
    root = os.path.join(out, "provenance")
    logs = os.path.join(root, "logs")
    os.makedirs(logs, exist_ok=True)
    key = SigningKey.from_seed(f"kavach-lab-signer-{seed}".encode())
    key.save(os.path.join(root, "keys"), passphrase="")
    attacker = SigningKey.from_seed(f"kavach-lab-attacker-{seed}".encode())
    rng = random.Random(seed * 31 + 5)
    baseline = os.path.join(out, "field", "baseline")
    approved = os.path.join(out, "models", "approved.onnx")

    def infer(name, model=approved, inputs=baseline, k=key, jump_at=None, start=LAB_EPOCH, n=N_RECORDS):
        path = os.path.join(logs, name + ".jsonl")
        run_inference(model, inputs, path, k, checkpoint_every=CHECKPOINT_EVERY, limit=n,
                      clock=_clock(start, jump_at), nonce=_nonces(rng), stream_id=f"{rng.getrandbits(128):032x}")
        return path

    truth: dict = {}
    clean = infer("clean")
    entries = _read(clean)
    inf = [e for e in entries if e["type"] == "inference"]
    truth["clean"] = {"verdict": "valid", "expected": [], "sequences": []}

    def variant(name, new_entries, expected, seqs, verdict="tampered", keep_anchor=True):
        p = os.path.join(logs, name + ".jsonl")
        _write(p, new_entries)
        if keep_anchor:
            shutil.copy(anchor_path(clean), anchor_path(p))
        truth[name] = {"verdict": verdict, "expected": expected, "sequences": sorted(seqs)}

    # 1. output edited in place (hashes not updated)
    e = json.loads(json.dumps(inf[9]))
    e["output"]["index"] = (e["output"]["index"] + 1) % 5
    e["output"]["label"] = "civilian_car" if e["output"]["label"] != "civilian_car" else "tank"
    variant("output_altered", [e if x["sequence"] == e["sequence"] else x for x in entries],
            ["record_tampered"], [e["sequence"]])

    # 2. output edited, hashes recomputed, re-signed with a key the verifier does not trust (claims the lab key ID)
    e = json.loads(json.dumps(inf[11]))
    e["output"]["index"] = 4
    e["output"]["label"] = "civilian_car"
    e["output"]["probabilities"] = [0.0, 0.0, 0.0, 0.0, 1.0]
    e["output_sha256"] = sha256_obj(e["output"])
    e["record_hash"] = sha256_obj(content_of(e))
    e["signature"] = attacker.sign(e["record_hash"].encode())
    variant("forged_resigned", [e if x["sequence"] == e["sequence"] else x for x in entries],
            ["record_tampered"], [e["sequence"]])

    # 3. input image replaced on disk after inference (log untouched)
    subst_dir = os.path.join(root, "inputs_substituted")
    shutil.copytree(baseline, subst_dir)
    victim = inf[4]
    p_img = os.path.join(subst_dir, "images", victim["input"]["file"])
    with Image.open(p_img) as im:
        img = im.convert("RGB")
    attacks.adversarial_patch(img, victim["input"]["bbox"], random.Random(seed)).save(p_img, "JPEG", quality=92)
    shutil.copy(clean, os.path.join(logs, "input_substituted.jsonl"))
    shutil.copy(anchor_path(clean), anchor_path(os.path.join(logs, "input_substituted.jsonl")))
    truth["input_substituted"] = {"verdict": "tampered", "expected": ["input_substituted"],
                                  "sequences": [victim["sequence"]], "inputs": "provenance/inputs_substituted",
                                  "files": [victim["input"]["file"]]}

    # 4. model swapped on the inference host (validly signed by the host, but not the approved model)
    infer("model_substituted", model=os.path.join(out, "models", "vendor_backdoored.onnx"))
    truth["model_substituted"] = {"verdict": "tampered", "expected": ["model_substituted"], "sequences": [0]}

    # 5. replay: an earlier record re-inserted, plus a record copied from another stream
    other = _read(infer("other_stream", inputs=os.path.join(out, "field", "night"), n=12,
                        start=LAB_EPOCH + timedelta(hours=2)))
    foreign = next(x for x in other if x["type"] == "inference")
    replayed = []
    for x in entries:
        replayed.append(x)
        if x["sequence"] == inf[20]["sequence"]:
            replayed += [inf[6], foreign]
    variant("replay", replayed, ["replay"], [inf[6]["sequence"], foreign["sequence"]])

    # 6. two records swapped
    a, b = inf[15]["sequence"], inf[16]["sequence"]
    swapped = [x for x in entries]
    ia, ib = next(i for i, x in enumerate(swapped) if x["sequence"] == a), next(i for i, x in enumerate(swapped) if x["sequence"] == b)
    swapped[ia], swapped[ib] = swapped[ib], swapped[ia]
    variant("reordered", swapped, ["reordering"], [a])

    # 7. one record deleted from the middle
    d = inf[25]["sequence"]
    variant("deleted", [x for x in entries if x["sequence"] != d], ["deletion"], [d])

    # 8. tail truncated: the last 5 records and the final checkpoint removed (anchor kept elsewhere)
    cut = inf[-5]["sequence"]
    variant("truncated", [x for x in entries if x["sequence"] < cut], ["truncation"],
            [s for s in range(cut, entries[-1]["sequence"] + 1)])

    # 9. host clock jumped back one hour for one record (validly signed)
    skew = infer("clock_skew", jump_at=30)
    truth["clock_skew"] = {"verdict": "suspicious", "expected": ["timestamp_anomaly"],
                           "sequences": [_read(skew)[30]["sequence"]]}

    # 10. whole log signed by an untrusted key
    infer("untrusted_key", k=attacker)
    truth["untrusted_key"] = {"verdict": "tampered", "expected": ["unknown_signing_key"], "sequences": []}

    # operational metadata (not ground truth): which inputs directory each log's records refer to
    manifest = {n: ("provenance/inputs_substituted" if n == "input_substituted" else "field/baseline") for n in truth}
    with open(os.path.join(root, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"trusted_keys": "provenance/keys", "inputs": manifest}, f, indent=1, sort_keys=True)
    os.remove(os.path.join(logs, "other_stream.jsonl"))
    os.remove(anchor_path(os.path.join(logs, "other_stream.jsonl")))
    return {"key_id": key.key_id, "trusted_keys": "provenance/keys", "inputs": "field/baseline",
            "approved_model": "models/approved.onnx", "logs": truth}
