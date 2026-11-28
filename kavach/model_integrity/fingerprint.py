"""Behavioural fingerprinting: does the candidate *behave* like the approved model?

Query-only, so it works at every access level that can execute the model.
Two input sets are used:

* the **reference battery**: trusted, labelled, in-distribution crops;
* **probe inputs**: deterministic off-manifold inputs (noise, blends of
  battery images, flat colours, low-contrast copies). Two different models
  with the same accuracy usually agree on the battery but disagree on probes,
  so probes expose substitution that accuracy alone hides.

Functional equivalence is judged against numerical precision, not against a
tuned threshold: re-serialising the same network (TorchScript <-> ONNX)
changes outputs by ~1e-5, while any retraining or substitution changes them
by orders of magnitude more.
"""
from __future__ import annotations

import numpy as np

from kavach.models.preprocess import from_unit, to_unit


def make_probes(battery_X: np.ndarray, cfg: dict, seed: int = 1234, n: int = 64) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    N, C, H, W = battery_X.shape
    unit = to_unit(battery_X, cfg)
    i = rng.integers(0, N, n)
    j = rng.integers(0, N, n)
    coarse = rng.uniform(0, 1, (n, C, H // 4, W // 4)).astype(np.float32)
    probes = {
        "uniform_noise": rng.uniform(0, 1, (n, C, H, W)).astype(np.float32),
        "blocky_noise": np.repeat(np.repeat(coarse, 4, axis=2), 4, axis=3),
        "flat_colour": np.broadcast_to(rng.uniform(0, 1, (n, C, 1, 1)), (n, C, H, W)).astype(np.float32),
        "blend_pairs": 0.5 * unit[i] + 0.5 * unit[j],
        "low_contrast": 0.5 + 0.25 * (unit[i] - 0.5),
        "channel_swap": unit[i][:, ::-1].copy(),
    }
    return {k: from_unit(np.clip(v, 0, 1), cfg) for k, v in probes.items()}


def _softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def _js(p, q, eps=1e-12):
    m = 0.5 * (p + q)
    kl = lambda a, b: np.sum(a * (np.log(a + eps) - np.log(b + eps)), 1)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _row_corr(a, b):
    a = a - a.mean(1, keepdims=True)
    b = b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-12
    return (a * b).sum(1) / den


def compare_outputs(za: np.ndarray, zb: np.ndarray) -> dict:
    pa, pb = _softmax(za), _softmax(zb)
    return {
        "top1_agreement": float((za.argmax(1) == zb.argmax(1)).mean()),
        "mean_js_divergence": float(_js(pa, pb).mean()),
        "max_abs_prob_diff": float(np.abs(pa - pb).max()),
        "mean_logit_correlation": float(_row_corr(za, zb).mean()),
        "n": int(len(za)),
    }


def wilson_lower(k: float, n: int, z: float = 2.326) -> float:
    """One-sided 99% Wilson lower bound for a binomial proportion."""
    if n == 0:
        return 0.0
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    rad = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre - rad) / den)


def behavioural_fingerprint(candidate, reference, battery) -> dict:
    """Compare two executable ``ModelHandle``s on the battery and probe inputs."""
    zc, zr = candidate.logits(battery.X), reference.logits(battery.X)
    out = {"battery": compare_outputs(zc, zr)}
    out["battery"]["candidate_accuracy"] = float((zc.argmax(1) == battery.y).mean())
    out["battery"]["reference_accuracy"] = float((zr.argmax(1) == battery.y).mean())
    probes = make_probes(battery.X, candidate.preprocessing)
    per = {}
    allc, allr = [], []
    for name, P in probes.items():
        a, b = candidate.logits(P), reference.logits(P)
        per[name] = compare_outputs(a, b)
        allc.append(a)
        allr.append(b)
    out["probes"] = compare_outputs(np.concatenate(allc), np.concatenate(allr))
    out["probes"]["per_family"] = {k: round(v["top1_agreement"], 4) for k, v in per.items()}
    # A disagreement rate on probes is evidence of a *different function*; quantify how sure we are
    # that the disagreement rate is above zero with a lower confidence bound.
    n = out["probes"]["n"]
    dis = (1 - out["probes"]["top1_agreement"]) * n
    out["probes"]["disagreement_lower_bound_99"] = wilson_lower(dis, n)
    return out


# Tolerances for "same function up to numerical precision" (float32 re-serialisation).
EQUIV_MAX_PROB_DIFF = 1e-3
EQUIV_MIN_AGREEMENT = 0.999


def classify_relation(fp: dict) -> str:
    """equivalent | near_equivalent | different"""
    b, p = fp["battery"], fp["probes"]
    if (max(b["max_abs_prob_diff"], p["max_abs_prob_diff"]) <= EQUIV_MAX_PROB_DIFF
            and min(b["top1_agreement"], p["top1_agreement"]) >= EQUIV_MIN_AGREEMENT):
        return "equivalent"
    # Same decision everywhere but slightly different scores: re-quantisation, pruning of dead units, etc.
    if min(b["top1_agreement"], p["top1_agreement"]) >= 0.98 and p["mean_js_divergence"] < 0.01:
        return "near_equivalent"
    return "different"
