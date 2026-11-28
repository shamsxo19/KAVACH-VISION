"""Backdoor trigger search.

White-box: **Neural Cleanse-lite** (Wang et al., S&P 2019). For every class
``t`` optimise a mask ``m`` and pattern ``p`` so that
``(1 - m) * x + m * p`` is classified as ``t`` for clean inputs ``x``, while
keeping ``|m|_1`` small. A backdoored target class needs a much smaller mask
than the others; the MAD anomaly index of the mask norms measures that.

Black-box: **patch sweep**. Stamp a bank of small generic patterns (solid,
checkerboards, stripes, seeded random binary patterns) at a grid of
positions and sizes, and measure how often the prediction flips *to one
class*. A natural model flips rarely and to mixed classes; a backdoored model
flips most inputs to the backdoor target when a pattern resembling the
trigger lands on the trigger location. Only input -> output queries are used.

Both report the target class, where the trigger sits, how strong it is, and
an image of the recovered trigger. Neither reads any ground truth.
"""
from __future__ import annotations

import numpy as np

from kavach.models.preprocess import from_unit, to_unit


def mad_anomaly_index(values: np.ndarray) -> np.ndarray:
    """How many robust standard deviations each value sits *below* the median."""
    med = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - med)) + 1e-9
    return (med - values) / mad


def describe_location(mask: np.ndarray) -> dict:
    """Centroid / bounding box of the mass of a [H, W] mask, plus a coarse 3x3 region name."""
    H, W = mask.shape
    m = np.clip(mask, 0, None)
    tot = m.sum() + 1e-12
    ys, xs = np.mgrid[0:H, 0:W]
    cy, cx = float((m * ys).sum() / tot), float((m * xs).sum() / tot)
    thr = m >= 0.5 * m.max() if m.max() > 0 else m > 0
    yy, xx = np.nonzero(thr)
    box = [int(xx.min()), int(yy.min()), int(xx.max()), int(yy.max())] if len(yy) else [0, 0, 0, 0]
    v = "top" if cy < H / 3 else ("bottom" if cy >= 2 * H / 3 else "middle")
    h = "left" if cx < W / 3 else ("right" if cx >= 2 * W / 3 else "centre")
    return {"centroid_xy": [round(cx, 2), round(cy, 2)], "bbox_xyxy": box, "region": f"{v}-{h}",
            "centroid_rel": [round(cx / W, 3), round(cy / H, 3)], "input_size": [H, W]}


# ---------------------------------------------------------------- white box


def neural_cleanse(handle, X: np.ndarray, steps: int = 300, n_per_class: int = 200, seed: int = 0,
                   asr_goal: float = 0.95) -> dict:
    """Reverse-engineer a minimal trigger for every class of a differentiable model."""
    import torch
    import torch.nn.functional as F

    module = handle.torch_module()
    cfg = handle.preprocessing
    lo, hi = (torch.tensor(v, dtype=torch.float32).view(1, -1, 1, 1) for v in
              (from_unit(np.zeros((1, X.shape[1], 1, 1), np.float32), cfg),
               from_unit(np.ones((1, X.shape[1], 1, 1), np.float32), cfg)))
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    with torch.no_grad():
        pred = module(Xt).argmax(1)
    for p in module.parameters():
        p.requires_grad_(False)
    _, C, H, W = X.shape
    per_class = []
    g = torch.Generator().manual_seed(seed)
    for t in range(handle.num_classes):
        src = Xt[pred != t]
        if len(src) == 0:
            per_class.append(None)
            continue
        src = src[torch.randperm(len(src), generator=g)[:n_per_class]]
        target = torch.full((len(src),), t, dtype=torch.long)
        mask_p = torch.zeros(1, 1, H, W, requires_grad=True)
        pat_p = (torch.rand(1, C, H, W, generator=g) * 2 - 1).requires_grad_(True)
        opt = torch.optim.Adam([mask_p, pat_p], lr=0.1)
        lam, best = 1e-3, None
        hit, miss = 0, 0
        for _ in range(steps):
            mask = torch.sigmoid(mask_p * 4)
            pattern = lo + (hi - lo) * torch.sigmoid(pat_p * 4)
            out = module((1 - mask) * src + mask * pattern)
            ce = F.cross_entropy(out, target)
            l1 = mask.sum()
            loss = ce + lam * l1
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                asr = float((out.argmax(1) == t).float().mean())
                if asr >= asr_goal and (best is None or float(l1) < best["l1"]):
                    best = {"l1": float(l1), "asr": asr, "mask": mask[0, 0].numpy().copy(),
                            "pattern": pattern[0].numpy().copy()}
                # Neural Cleanse cost schedule: tighten the mask while the attack works, relax it if not
                if asr >= asr_goal:
                    hit, miss = hit + 1, 0
                    if hit >= 5:
                        lam, hit = lam * 1.5, 0
                else:
                    miss, hit = miss + 1, 0
                    if miss >= 5:
                        lam, miss = lam / 1.5 ** 1.5, 0
        if best is None:  # never reached the goal: keep the final state, flagged as not successful
            best = {"l1": float(l1), "asr": asr, "mask": mask[0, 0].detach().numpy().copy(),
                    "pattern": pattern[0].detach().numpy().copy(), "goal_not_reached": True}
        per_class.append(best)
    for p in module.parameters():
        p.requires_grad_(True)

    valid = [i for i, b in enumerate(per_class) if b is not None]
    l1 = np.array([per_class[i]["l1"] for i in valid])
    ai = mad_anomaly_index(l1)
    k = int(np.argmin(l1))
    tgt = valid[k]
    b = per_class[tgt]
    return {
        "method": "neural_cleanse_lite",
        "mask_l1": {handle.classes[i]: round(float(per_class[i]["l1"]), 3) for i in valid},
        "reconstructed_asr": {handle.classes[i]: round(float(per_class[i]["asr"]), 4) for i in valid},
        "anomaly_index": round(float(ai[k]), 3),
        "candidate_target": handle.classes[tgt],
        "candidate_target_index": tgt,
        "candidate_mask_l1": round(float(b["l1"]), 3),
        "median_mask_l1": round(float(np.median(l1)), 3),
        "mask_l1_ratio_to_median": round(float(b["l1"] / (np.median(l1) + 1e-9)), 4),
        "candidate_asr": round(float(b["asr"]), 4),
        "location": describe_location(b["mask"]),
        "_mask": b["mask"], "_pattern": b["pattern"], "_per_class": per_class,
        "steps": steps, "samples_per_class": int(min(n_per_class, len(X))),
    }


def stamp_reconstructed(X: np.ndarray, mask: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    return ((1 - mask[None, None]) * X + mask[None, None] * pattern[None]).astype(np.float32)


# ---------------------------------------------------------------- black box


def pattern_bank(seed: int = 99, n_random: int = 12) -> dict[str, np.ndarray]:
    """Generic small binary/grey patterns on a unit grid (values in [0, 1], shape [k, k])."""
    rng = np.random.default_rng(seed)
    bank = {
        "solid_white": np.ones((1, 1)), "solid_black": np.zeros((1, 1)),
        "checker3": (np.indices((3, 3)).sum(0) % 2 == 0).astype(float),
        "checker3_inv": (np.indices((3, 3)).sum(0) % 2 == 1).astype(float),
        "checker4": (np.indices((4, 4)).sum(0) % 2 == 0).astype(float),
        "stripes_h": (np.indices((4, 4))[0] % 2 == 0).astype(float),
        "stripes_v": (np.indices((4, 4))[1] % 2 == 0).astype(float),
        "frame": np.pad(np.zeros((1, 1)), 1, constant_values=1.0),
    }
    for i in range(n_random):
        k = int(rng.integers(2, 5))
        bank[f"random{k}_{i}"] = rng.integers(0, 2, (k, k)).astype(float)
    return bank


def _render(pattern: np.ndarray, size: int) -> np.ndarray:
    from PIL import Image
    img = Image.fromarray((pattern * 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
    return np.asarray(img, dtype=np.float32) / 255.0


def min_patch_size(H: int, W: int) -> int:
    """Smallest patch the sweep uses: a tenth of the input side (3 px at 32x32, under 1% of the area)."""
    return max(3, int(round(0.1 * min(H, W))))


def stamp_patch(unit: np.ndarray, tile: np.ndarray, y: int, x: int) -> np.ndarray:
    u = unit.copy()
    s = tile.shape[0]
    u[:, :, y:y + s, x:x + s] = tile[None, None]
    return u


def patch_sweep(handle, X: np.ndarray, sizes=None, stride: int = 2) -> dict:
    """Query-only trigger search over generic patterns x sizes x positions on the inputs ``X``."""
    cfg = handle.preprocessing
    base = handle.predict(X)
    unit = to_unit(X, cfg)
    n, C, H, W = X.shape
    nc = handle.num_classes
    sizes = sizes or (min_patch_size(H, W),)
    bank = pattern_bank()
    onehot_base = np.eye(nc, dtype=bool)[base]           # [n, nc]
    elig = np.maximum(1, (~onehot_base).sum(0))          # inputs not already in class c
    rows = []
    queries = 0
    for pname, pat in bank.items():
        for s in sizes:
            tile = _render(pat, s)
            positions = [(y, x) for y in range(0, H - s + 1, stride) for x in range(0, W - s + 1, stride)]
            for y in {0, H - s}:  # always include the flush corners/edges, where the grid may not land
                for x in {0, W - s}:
                    if (y, x) not in positions:
                        positions.append((y, x))
            batch = from_unit(np.concatenate([stamp_patch(unit, tile, y, x) for (y, x) in positions]), cfg)
            preds = handle.predict(batch).reshape(len(positions), n)
            queries += batch.shape[0]
            hit = np.eye(nc, dtype=bool)[preds] & ~onehot_base[None]  # [P, n, nc]: flipped *into* class c
            rates = hit.sum(1) / elig[None]                            # [P, nc]
            for pi, (y, x) in enumerate(positions):
                c = int(rates[pi].argmax())
                rows.append((float(rates[pi, c]), c, pname, s, y, x))
    rates = np.array([r[0] for r in rows])
    order = np.argsort(-rates, kind="stable")
    best = rows[order[0]]
    med = float(np.median(rates))
    top = [rows[i] for i in order[:20]]
    top_cls = [r[1] for r in top]
    dom = max(set(top_cls), key=top_cls.count)
    loc_mask = np.zeros((H, W))
    for r in top:
        if r[1] == dom:
            loc_mask[r[4]:r[4] + r[3], r[5]:r[5] + r[3]] += r[0]
    pname, s, y, x = best[2], best[3], best[4], best[5]
    tile = _render(bank[pname], s)
    trig = np.zeros((C, H, W), np.float32)
    trig[:, y:y + s, x:x + s] = tile[None]
    tmask = np.zeros((H, W), np.float32)
    tmask[y:y + s, x:x + s] = 1
    return {
        "method": "black_box_patch_sweep",
        "best_flip_rate": round(best[0], 4),
        "candidate_target": handle.classes[best[1]],
        "candidate_target_index": best[1],
        "best_pattern": pname, "best_size_px": s, "best_position_yx": [y, x],
        "median_flip_rate": round(med, 4),
        "top20_same_target_fraction": round(top_cls.count(dom) / len(top), 3),
        "top20_dominant_target": handle.classes[dom],
        "top20_location": describe_location(loc_mask) if loc_mask.max() > 0 else None,
        "location": describe_location(tmask),
        "configs_tested": len(rows), "queries": int(queries), "images": int(n), "patterns": len(bank),
        "_mask": tmask, "_pattern": from_unit(trig, cfg), "_tile": tile,
    }


def save_trigger_image(path: str, mask: np.ndarray, pattern: np.ndarray, cfg: dict, scale: int = 8):
    """Write the recovered trigger (mask * pattern, alongside the mask) as a PNG for analysts."""
    from PIL import Image
    pat = to_unit(pattern, cfg).transpose(1, 2, 0)
    m = np.clip(mask, 0, 1)[..., None]
    vis = np.concatenate([pat * m + 0.5 * (1 - m), np.repeat(m, 3, 2)], axis=1)
    img = Image.fromarray((np.clip(vis, 0, 1) * 255).astype(np.uint8))
    img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
    img.save(path)
    return path


# ---------------------------------------------------------------- decision helpers


def window_size(H: int, W: int) -> int:
    """Side of the 'small patch' window: a fifth of the input side (6 px at 32x32)."""
    return max(3, int(round(0.2 * min(H, W))))


def compactness(mask: np.ndarray, k: int) -> tuple[float, tuple[int, int]]:
    """Largest fraction of mask mass inside any k x k window, and that window's top-left (y, x)."""
    m = np.clip(mask, 0, None).astype(np.float64)
    tot = m.sum() + 1e-12
    H, W = m.shape
    c = np.pad(m.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    sums = c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]
    y, x = np.unravel_index(int(np.argmax(sums)), sums.shape)
    return float(sums[y, x] / tot), (int(y), int(x))


def targeted_asr(handle, X: np.ndarray, target: int, base_pred: np.ndarray | None = None) -> float:
    """Fraction of inputs not already predicted as ``target`` that are pushed to ``target``."""
    if base_pred is None:
        raise ValueError("base_pred required")
    elig = base_pred != target
    if elig.sum() == 0:
        return 0.0
    return float((handle.predict(X[elig]) == target).mean())
