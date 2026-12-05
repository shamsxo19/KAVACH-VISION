"""Poisoned-sample detectors. Each returns one suspicion score per contributed training sample
(higher = more likely poisoned), so all of them are scored the same way (AUROC, TPR at fixed FPR).

KAVACH (ours): the defender holds a small trusted clean set. It is split into a *fit* part (trains
the trusted model) and a *calibration* part (never seen by that model):
  * label statistic   1 - p_trusted(given label);
  * hotspot statistic max robust z of high-frequency energy inside data-discovered trigger windows
                      (``kavach.data_integrity.detectors.find_hotspots``, groups = given classes);
  * each statistic becomes an empirical p-value against the calibration part, and the score is
    -log10 of the Bonferroni-combined p-value.

Baselines (they use the *victim* model, trained on the poisoned data):
  * Spectral Signatures (Tran et al., NeurIPS 2018): per class, squared projection of centred
    penultimate features on the top singular vector;
  * Activation Clustering (Chen et al., 2018): per class, PCA(10) + 2-means; samples score by how much
    closer they are to the smaller cluster, weighted by the class's silhouette score;
  * STRIP (Gao et al., ACSAC 2019): low prediction entropy under superimposition with clean images.
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

from kavach.bench.train import predict
from kavach.data_integrity.detectors import find_hotspots, hf_energy, robust_z, window_energy


def _pvalue(stat: np.ndarray, calib: np.ndarray) -> np.ndarray:
    """Right-tail empirical p-value of each stat against the calibration sample (add-one)."""
    c = np.sort(calib)
    greater_eq = len(c) - np.searchsorted(c, stat, side="left")
    return (greater_eq + 1) / (len(c) + 1)


def kavach_scores(x: np.ndarray, y: np.ndarray, trusted_model, x_cal: np.ndarray, y_cal: np.ndarray,
                  dataset: str, num_classes: int) -> dict:
    p = predict(trusted_model, x, dataset)
    p_cal = predict(trusted_model, x_cal, dataset)
    s_label = 1 - p[np.arange(len(y)), y]
    c_label = 1 - p_cal[np.arange(len(y_cal)), y_cal]

    side = x.shape[1]
    k = max(3, int(round(side / 5)))
    E, E_cal = _hf(x), _hf(x_cal)
    groups = {f"class{c}": np.where(y == c)[0] for c in range(num_classes) if (y == c).sum() >= 10}
    hotspots = find_hotspots(E, E_cal, groups, k)
    if hotspots:
        s_hot = np.max([robust_z(window_energy(E, h.window), window_energy(E_cal, h.window)) for h in hotspots], 0)
        c_hot = np.max([robust_z(window_energy(E_cal, h.window), window_energy(E_cal, h.window)) for h in hotspots], 0)
    else:
        s_hot, c_hot = np.zeros(len(x)), np.zeros(len(x_cal))
    p_comb = np.minimum(1.0, 2 * np.minimum(_pvalue(s_label, c_label), _pvalue(s_hot, c_hot)))
    # tie-break the (coarse) empirical p-values with the raw statistics
    score = -np.log10(p_comb) + 1e-3 * (s_label + np.tanh(s_hot / 10))
    return {"score": score, "label_stat": s_label, "hotspot_stat": s_hot,
            "hotspots": [h.__dict__ for h in hotspots], "p_value": p_comb}


def _hf(x: np.ndarray, chunk: int = 4096) -> np.ndarray:
    """High-frequency energy maps of uint8 NHWC images, computed in chunks (float32)."""
    out = np.empty(x.shape[:3], np.float32)
    for k in range(0, len(x), chunk):
        out[k:k + chunk] = hf_energy(x[k:k + chunk].astype(np.float32).transpose(0, 3, 1, 2) / 255.0)
    return out


def spectral_signatures(feats: np.ndarray, y: np.ndarray) -> np.ndarray:
    s = np.zeros(len(y))
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) < 3:
            continue
        r = feats[idx] - feats[idx].mean(0)
        v = np.linalg.svd(r, full_matrices=False)[2][0]
        s[idx] = (r @ v) ** 2
        s[idx] /= s[idx].max() + 1e-12          # per-class scale, so classes are comparable
    return s


def activation_clustering(feats: np.ndarray, y: np.ndarray, seed: int = 0, sil_sample: int = 2000) -> np.ndarray:
    """No hard size gate: a gate (e.g. "smaller cluster < 35%") silently scores the whole target class 0
    when poison makes up ~half of it. Instead each class's split is weighted by its silhouette score,
    so classes that really separate into two clusters rank above classes that don't."""
    from sklearn.metrics import silhouette_score
    rng = np.random.default_rng(seed)
    s = np.zeros(len(y))
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        if len(idx) < 20:
            continue
        z = PCA(n_components=min(10, feats.shape[1], len(idx) - 1), random_state=seed).fit_transform(feats[idx])
        km = KMeans(2, n_init=10, random_state=seed).fit(z)
        if len(np.unique(km.labels_)) < 2:
            continue
        sub = rng.choice(len(idx), min(sil_sample, len(idx)), replace=False)
        sil = silhouette_score(z[sub], km.labels_[sub]) if len(np.unique(km.labels_[sub])) == 2 else 0.0
        small = int(np.argmin(np.bincount(km.labels_, minlength=2)))
        d = np.linalg.norm(z[:, None, :] - km.cluster_centers_[None], axis=2)
        margin = d[:, 1 - small] - d[:, small]                # > 0: closer to the small cluster
        s[idx] = max(sil, 0.0) / (1 + np.exp(-margin / (np.std(margin) + 1e-9)))
    return s


def strip(model, x: np.ndarray, x_clean: np.ndarray, dataset: str, n: int = 8, seed: int = 0,
          batch: int = 2048) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ent = np.zeros(len(x))
    for k in range(0, len(x), batch):
        xb = x[k:k + batch].astype(np.float32)
        acc = np.zeros(len(xb))
        for _ in range(n):
            other = x_clean[rng.integers(0, len(x_clean), len(xb))].astype(np.float32)
            p = predict(model, ((xb + other) / 2).round().astype(np.uint8), dataset)
            acc += -(p * np.log(p + 1e-12)).sum(1)
        ent[k:k + batch] = acc / n
    return -ent


def victim_features(model, x, dataset):
    return predict(model, x, dataset, features=True)[1]
