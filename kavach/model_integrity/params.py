"""Parameter-space statistics (white-/grey-box): supporting evidence only.

Weight statistics alone cannot prove a backdoor, so these never decide a
disposition on their own. They do give two useful facts:

* an **architecture signature** (ordered tensor shapes, parameter count):
  a different signature from the approved model is direct evidence of
  substitution;
* when signatures match, the **relative weight distance** to the approved
  model (0 means bit-for-bit the same parameters), plus per-layer spectral
  ratios for the analyst.
"""
from __future__ import annotations

import hashlib

import numpy as np


def _weight_tensors(params: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    # ignore BatchNorm counters and other scalars; keep float tensors in declaration order
    return [(k, v) for k, v in params.items() if v.dtype.kind == "f" and v.ndim >= 1]


def architecture_signature(params: dict[str, np.ndarray]) -> dict:
    ts = _weight_tensors(params)
    shapes = [list(v.shape) for _, v in ts]
    # sort so the signature does not depend on how a format orders/names its tensors
    canon = sorted(tuple(s) for s in shapes)
    return {
        "tensors": len(shapes),
        "parameters": int(sum(int(np.prod(s)) for s in shapes)),
        "signature": hashlib.sha256(repr(canon).encode()).hexdigest()[:16],
        "_canon": canon,
    }


def spectral_profile(params: dict[str, np.ndarray]) -> dict[str, float]:
    out = {}
    for k, v in _weight_tensors(params):
        if v.ndim < 2 or v.size < 100:
            continue
        s = np.linalg.svd(v.reshape(v.shape[0], -1).astype(np.float64), compute_uv=False)
        if len(s) > 1:
            out[k] = round(float(s[0] / (s.mean() + 1e-12)), 3)
    return out


def weight_distance(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> float | None:
    """Relative L2 distance between two parameter sets with the same signature (else None)."""
    ta = sorted((tuple(v.shape), v.ravel()) for _, v in _weight_tensors(a))
    tb = sorted((tuple(v.shape), v.ravel()) for _, v in _weight_tensors(b))
    if [s for s, _ in ta] != [s for s, _ in tb]:
        return None
    # sorting by shape alone can pair same-shaped tensors arbitrarily; pair them greedily by distance
    num = den = 0.0
    used = set()
    for s, va in ta:
        best, bi = None, None
        for j, (sb, vb) in enumerate(tb):
            if j in used or sb != s:
                continue
            d = float(np.sum((va - vb) ** 2))
            if best is None or d < best:
                best, bi = d, j
        used.add(bi)
        num += best
        den += float(np.sum(va ** 2))
    return float(np.sqrt(num / (den + 1e-12)))


def parameter_report(candidate, reference=None) -> dict:
    p = candidate.parameters()
    sig = architecture_signature(p)
    rep = {"architecture": {k: v for k, v in sig.items() if not k.startswith("_")},
           "spectral_ratio": spectral_profile(p)}
    if reference is not None and reference.has_weights:
        rp = reference.parameters()
        rsig = architecture_signature(rp)
        rep["reference_architecture"] = {k: v for k, v in rsig.items() if not k.startswith("_")}
        rep["architecture_matches_reference"] = sig["_canon"] == rsig["_canon"]
        rep["relative_weight_distance"] = weight_distance(p, rp) if rep["architecture_matches_reference"] else None
    return rep
