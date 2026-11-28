"""Sample-level data-integrity detectors. Each returns raw scores; the assessor turns them into findings."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import imagehash
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter
from sklearn.neighbors import NearestNeighbors

# --------------------------------------------------------------------------- thresholds
PHASH_MAX_HAMMING = 12    # candidate generation (64-bit DCT hash)
NCC_MIN = 0.85            # verification: grey 64x64 normalised cross-correlation with +-3 px shift
OOD_FACTOR = 2.5          # flag if the kNN distance exceeds 2.5x the reference set's own 99th percentile
KNN_K = 10
KNN_MIN_SHARE = 0.3       # given label held by < 30% of the trusted neighbours
MODEL_MAX_P_GIVEN = 0.1   # trusted model gives the given label < 10% probability
HOTSPOT_MIN_COMPACTNESS = 0.45
TRIGGER_MIN_Z = 3.0       # robust z of high-frequency energy inside a hotspot window


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- duplicates


def _grey64(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("L").resize((64, 64), Image.BILINEAR), dtype=np.float32)


def shifted_ncc(a: np.ndarray, b: np.ndarray, shift: int = 3) -> float:
    best = -1.0
    n = a.shape[0]
    for dy in range(-shift, shift + 1):
        for dx in range(-shift, shift + 1):
            A = a[max(0, dy):n + min(0, dy), max(0, dx):n + min(0, dx)]
            B = b[max(0, -dy):n + min(0, -dy), max(0, -dx):n + min(0, -dx)]
            A = A - A.mean()
            B = B - B.mean()
            den = np.sqrt((A * A).sum() * (B * B).sum())
            if den > 0:
                best = max(best, float((A * B).sum() / den))
    return best


def _phash(path: str) -> np.ndarray:
    with Image.open(path) as im:
        return imagehash.phash(im.convert("RGB")).hash.flatten()


@dataclass
class DuplicateCluster:
    members: list[str]
    original: str
    copies: dict[str, dict] = field(default_factory=dict)  # file -> {"exact", "ncc", "hamming"}


def duplicate_clusters(paths: dict[str, str], digests: dict[str, str], contributor_of: dict[str, str],
                       max_hamming: int = PHASH_MAX_HAMMING, ncc_min: float = NCC_MIN) -> list[DuplicateCluster]:
    """Exact (SHA-256) and near (pHash candidate + shifted NCC verification) duplicate clusters.

    Attribution: inside a cluster the *original* is the member whose contributor supplied the fewest
    members of that cluster (ties: file name); every other member is a copy.
    """
    files = sorted(paths)
    if len(files) < 2:
        return []
    hashes = np.array([_phash(paths[f]) for f in files], dtype=bool)
    parent = list(range(len(files)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pair_info: dict[tuple[int, int], dict] = {}
    grey: dict[int, np.ndarray] = {}
    for s in range(0, len(files), 256):
        blk = hashes[s:s + 256]
        D = (blk[:, None, :] != hashes[None, :, :]).sum(2)
        for a, j in zip(*np.nonzero(D <= max_hamming)):
            i = s + a
            if j <= i:
                continue
            exact = digests[files[i]] == digests[files[j]]
            if exact:
                ncc = 1.0
            else:
                for q in (i, j):
                    if q not in grey:
                        grey[q] = _grey64(paths[files[q]])
                ncc = shifted_ncc(grey[i], grey[j])
            if exact or ncc >= ncc_min:
                pair_info[(i, j)] = {"exact": exact, "ncc": round(ncc, 4), "hamming": int(D[a, j])}
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in {q for p in pair_info for q in p}:
        groups.setdefault(find(i), []).append(i)
    out = []
    for idx in groups.values():
        mem = sorted(files[i] for i in idx)
        count = {}
        for f in mem:
            count[contributor_of.get(f)] = count.get(contributor_of.get(f), 0) + 1
        original = min(mem, key=lambda f: (count[contributor_of.get(f)], f))
        oi = files.index(original)
        cl = DuplicateCluster(members=mem, original=original)
        for f in mem:
            if f == original:
                continue
            fi = files.index(f)
            info = pair_info.get((min(oi, fi), max(oi, fi)))
            if info is None:  # linked transitively; measure directly against the original
                exact = digests[f] == digests[original]
                info = {"exact": exact, "ncc": 1.0 if exact else round(shifted_ncc(_grey64(paths[f]), _grey64(paths[original])), 4),
                        "hamming": int((hashes[fi] != hashes[oi]).sum())}
            cl.copies[f] = info
        out.append(cl)
    return sorted(out, key=lambda c: c.original)


# --------------------------------------------------------------------------- OOD


def knn_distance_scores(F: np.ndarray, Fref: np.ndarray, k: int = 5) -> tuple[np.ndarray, np.ndarray, float]:
    """Mean distance to the k nearest reference samples (standardised features); reference leave-one-out."""
    mu, sd = Fref.mean(0), Fref.std(0) + 1e-6
    R, Q = (Fref - mu) / sd, (F - mu) / sd
    k = min(k, len(R) - 1)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(R)
    d = nn.kneighbors(Q, k)[0].mean(1)
    dref = nn.kneighbors(R, k + 1)[0][:, 1:].mean(1)
    return d, dref, float(OOD_FACTOR * np.quantile(dref, 0.99))


# --------------------------------------------------------------------------- label consistency


def _normed(E: np.ndarray, centre: np.ndarray) -> np.ndarray:
    Z = E - centre
    return Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)


@dataclass
class LabelConsistency:
    inconsistent: np.ndarray       # bool [N]
    estimated: np.ndarray          # int [N] best estimate of the true class
    knn_share: np.ndarray | None   # share of trusted neighbours holding the given label
    p_given: np.ndarray | None     # trusted-model probability of the given label
    baseline_rate: float           # same rule applied to the trusted reference set (leave-one-out)
    baseline_n: int
    views: list[str]


def label_consistency(E: np.ndarray, y: np.ndarray, Eref: np.ndarray | None, yref: np.ndarray | None,
                      P: np.ndarray | None, Pref: np.ndarray | None, num_classes: int,
                      k: int = KNN_K) -> LabelConsistency:
    views, flags, flags_ref = [], [], []
    share = pg = None
    est = None
    if Eref is not None and yref is not None and len(Eref) > k:
        c = Eref.mean(0)
        R, Q = _normed(Eref, c), _normed(E, c)
        nn = NearestNeighbors(n_neighbors=k + 1).fit(R)
        idx = nn.kneighbors(Q, k)[1]
        share = (yref[idx] == y[:, None]).mean(1)
        votes = np.stack([(yref[idx] == c_).sum(1) for c_ in range(num_classes)], 1)
        est = votes.argmax(1)
        ridx = nn.kneighbors(R, k + 1)[1][:, 1:]
        share_ref = (yref[ridx] == yref[:, None]).mean(1)
        flags.append(share < KNN_MIN_SHARE)
        flags_ref.append(share_ref < KNN_MIN_SHARE)
        views.append(f"kNN (k={k}) label agreement with the trusted reference set")
    if P is not None:
        pg = P[np.arange(len(y)), y]
        flags.append((P.argmax(1) != y) & (pg < MODEL_MAX_P_GIVEN))
        if Pref is not None and yref is not None:
            flags_ref.append((Pref.argmax(1) != yref) & (Pref[np.arange(len(yref)), yref] < MODEL_MAX_P_GIVEN))
        est = P.argmax(1)
        views.append("trusted-model prediction disagrees with the given label")
    if not flags:
        raise ValueError("label consistency needs a trusted reference set or an executable trusted model")
    inc = np.logical_and.reduce(flags)            # every available view must agree (keeps false alarms low)
    base = np.logical_and.reduce(flags_ref) if flags_ref else np.zeros(0, bool)
    return LabelConsistency(inc, est, share, pg, float(base.mean()) if len(base) else 0.0, len(base), views)


# --------------------------------------------------------------------------- trigger hotspots


def hf_energy(X01: np.ndarray) -> np.ndarray:
    """Per-pixel high-frequency energy of the grey crop: (x - blur(x))^2."""
    g = X01.mean(1)
    return (g - gaussian_filter(g, (0, 1, 1))) ** 2


@dataclass
class Hotspot:
    group: str
    n: int
    window: tuple[int, int, int, int]  # x0, y0, x1, y1 (crop pixels, inclusive)
    compactness: float
    centre_rel: tuple[float, float]


def window_energy(E: np.ndarray, win: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = win
    return E[:, y0:y1 + 1, x0:x1 + 1].sum((1, 2))


def find_hotspots(E: np.ndarray, Eref: np.ndarray, groups: dict[str, np.ndarray], k: int,
                  min_compactness: float = HOTSPOT_MIN_COMPACTNESS) -> list[Hotspot]:
    """Look for a small window where a group's high-frequency energy rises above the trusted reference.

    A stamped trigger adds sharp edges at a consistent position relative to the object box, so the
    excess energy of a poisoned group concentrates in one k x k window; natural variation spreads out.
    """
    base = Eref.mean(0)
    H, W = base.shape
    found: list[Hotspot] = []
    for name, idx in groups.items():
        d = np.clip(E[idx].mean(0) - base, 0, None)
        tot = d.sum()
        if tot <= 0:
            continue
        w = uniform_filter(d, k, mode="constant") * k * k
        cy, cx = np.unravel_index(w.argmax(), w.shape)
        comp = float(w[cy, cx] / tot)
        if comp < min_compactness:
            continue
        y0, x0 = max(0, cy - k // 2), max(0, cx - k // 2)
        win = (int(x0), int(y0), int(min(W - 1, x0 + k - 1)), int(min(H - 1, y0 + k - 1)))
        if any(abs(h.window[0] - win[0]) <= 2 and abs(h.window[1] - win[1]) <= 2 for h in found):
            continue
        found.append(Hotspot(name, len(idx), win, round(comp, 4), (round((cx + 0.5) / W, 3), round((cy + 0.5) / H, 3))))
    return found


def robust_z(e: np.ndarray, eref: np.ndarray) -> np.ndarray:
    med = np.median(eref)
    mad = np.median(np.abs(eref - med)) * 1.4826 + 1e-12
    return (e - med) / mad
