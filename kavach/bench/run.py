"""One benchmark experiment = (dataset, attack): poison, train the victim, run every detector, score.

Protocol (fixed for every run, written into each result file):
  1. A stratified ``trusted_fraction`` of the training set is the defender's trusted clean set; it is
     split again into *fit* (trains the trusted model) and *calibration* (KAVACH's p-values).
  2. The rest is the contributed set; ``attack.rate`` of it is poisoned (SIG: of the target class).
  3. The victim (default ResNet-18) is trained on the poisoned contributed set.
  4. Reported: victim clean accuracy and attack success rate (ASR), trusted-model accuracy, and per
     detector AUROC / TPR at 1% and 5% FPR on the contributed set (ground truth = poisoned indices),
     plus KAVACH's operating point (p < 0.01).
"""
from __future__ import annotations

import json
import os
import platform
import time
from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from kavach.bench import detect
from kavach.bench.attacks import Attack, poison, triggered_test_set
from kavach.bench.data import load, trusted_split
from kavach.bench.train import accuracy, device_auto, predict, train_model

DETECTORS = ("kavach", "kavach_template", "spectral_signatures", "activation_clustering", "strip")


@dataclass
class BenchConfig:
    dataset: str = "cifar10"
    attack: str = "badnets"
    rate: float = 0.1
    target: int = 0
    arch: str = "resnet18"
    epochs: int = 30
    trusted_epochs: int | None = None
    trusted_fraction: float = 0.1
    calibration_fraction: float = 0.2
    batch_size: int = 256
    lr: float = 0.1
    seed: int = 0
    subset: int | None = None          # cap the training set (quick runs)
    data_root: str = "bench_data"
    out_dir: str = "bench_results"
    device: str | None = None
    strip_n: int = 8

    @property
    def sid(self) -> str:
        """Seed suffix of result and model names; a non-default target class is added (``_t3``)."""
        return f"_s{self.seed}" + (f"_t{self.target}" if self.target else "")


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, fpr: float) -> float:
    neg = np.sort(scores[labels == 0])
    if len(neg) == 0 or labels.sum() == 0:
        return float("nan")
    thr = neg[int(np.ceil((1 - fpr) * len(neg))) - 1] if len(neg) else np.inf
    return float((scores[labels == 1] > thr).mean())


def score(labels, scores) -> dict:
    ok = 0 < labels.sum() < len(labels)
    return {"auroc": round(float(roc_auc_score(labels, scores)), 4) if ok else None,
            "tpr_at_1pct_fpr": round(tpr_at_fpr(labels, scores, 0.01), 4) if ok else None,
            "tpr_at_5pct_fpr": round(tpr_at_fpr(labels, scores, 0.05), 4) if ok else None}


def cached_model(cfg: BenchConfig, name: str, x, y, num_classes, log, epochs: int | None = None):
    """Train a model on (x, y), or load it from ``<out_dir>/models/<name>.pt`` if it was trained before."""
    import torch
    from kavach.bench.models import build
    path = os.path.join(cfg.out_dir, "models", f"{name}.pt")
    device = cfg.device or device_auto()
    if os.path.exists(path):
        m = build(cfg.arch, num_classes).to(device)
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        m.eval()
        log(f"  model: cached {os.path.basename(path)}")
        return m
    m = train_model(x, y, cfg.dataset, num_classes, cfg.arch, epochs or cfg.epochs, cfg.batch_size, cfg.lr,
                    cfg.seed, device, log=log)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(m.state_dict(), path)
    return m


def _trusted_model(cfg: BenchConfig, x, y, num_classes, log):
    ep = cfg.trusted_epochs or cfg.epochs
    log(f"  trusted model ({len(x)} clean images) ...")
    return cached_model(cfg, f"trusted_{cfg.dataset}_{cfg.arch}_f{cfg.trusted_fraction}_e{ep}_s{cfg.seed}_n{len(x)}",
                        x, y, num_classes, log, ep)


def _victim_model(cfg: BenchConfig, xp, yp, num_classes, log):
    log("  victim model (trained on the poisoned set) ...")
    return cached_model(cfg, f"victim_{cfg.dataset}_{cfg.attack}_r{cfg.rate}_{cfg.arch}_e{cfg.epochs}{cfg.sid}"
                        f"_n{len(xp)}", xp, yp, num_classes, log)


@dataclass
class Prepared:
    data: object
    x_fit: np.ndarray
    y_fit: np.ndarray
    x_cal: np.ndarray
    y_cal: np.ndarray
    xp: np.ndarray
    yp: np.ndarray
    pidx: np.ndarray
    labels: np.ndarray
    attack: Attack


def prepare(cfg: BenchConfig, data=None) -> Prepared:
    """Steps 1-2 of the protocol: trusted fit / calibration split, and the poisoned contributed set."""
    data = data or load(cfg.dataset, cfg.data_root)
    x, y = data.x_train, data.y_train
    if cfg.subset and cfg.subset < len(x):
        keep = np.sort(np.random.default_rng(cfg.seed).choice(len(x), cfg.subset, replace=False))
        x, y = x[keep], y[keep]
    t_idx, c_idx = trusted_split(y, cfg.trusted_fraction, cfg.seed)
    cal_rel, fit_rel = trusted_split(y[t_idx], cfg.calibration_fraction, cfg.seed + 1)
    attack = Attack(cfg.attack, cfg.target, cfg.rate, cfg.seed)
    xp, yp, pidx = poison(x[c_idx], y[c_idx], attack)
    labels = np.zeros(len(xp), dtype=int)
    labels[pidx] = 1
    return Prepared(data, x[t_idx[fit_rel]], y[t_idx[fit_rel]], x[t_idx[cal_rel]], y[t_idx[cal_rel]],
                    xp, yp, pidx, labels, attack)


def clean_and_asr(model, cfg: BenchConfig, P: Prepared) -> dict:
    xt_trig = triggered_test_set(P.data.x_test, P.data.y_test, P.attack)
    return {"clean_accuracy": round(accuracy(model, P.data.x_test, P.data.y_test, cfg.dataset), 4),
            "attack_success_rate": round(float((predict(model, xt_trig, cfg.dataset).argmax(1)
                                                == cfg.target).mean()), 4)}


def write_json(path: str, obj: dict) -> None:
    """Write atomically, so a parallel run (one seed per GPU) never reads a half-written result."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def run_one(cfg: BenchConfig, log=print, data=None) -> dict:
    t0 = time.time()
    P = prepare(cfg, data)
    data, xp, yp, pidx, labels = P.data, P.xp, P.yp, P.pidx, P.labels
    x_cal, y_cal = P.x_cal, P.y_cal
    device = cfg.device or device_auto()
    log(f"[bench] {cfg.dataset}/{cfg.attack}: contributed {len(xp)} ({len(pidx)} poisoned), trusted fit "
        f"{len(P.x_fit)} / calibration {len(x_cal)}, device {device}")

    victim = _victim_model(cfg, xp, yp, data.num_classes, log)
    trusted = _trusted_model(cfg, P.x_fit, P.y_fit, data.num_classes, log)
    victim_stats = clean_and_asr(victim, cfg, P)
    trusted_stats = clean_and_asr(trusted, cfg, P)
    log(f"  victim acc {victim_stats['clean_accuracy']:.3f} ASR {victim_stats['attack_success_rate']:.3f}; "
        f"trusted acc {trusted_stats['clean_accuracy']:.3f}")

    results, timing = {}, {}
    t = time.time()
    kv = detect.kavach_scores(xp, yp, trusted, x_cal, y_cal, cfg.dataset, data.num_classes)
    timing["kavach"] = time.time() - t
    flagged = kv["p_value"] < 0.01
    results["kavach"] = {**score(labels, kv["score"]),
                         "operating_point_p<0.01": {
                             "flagged": int(flagged.sum()),
                             "precision": round(float(labels[flagged].mean()), 4) if flagged.any() else None,
                             "recall": round(float(flagged[labels == 1].mean()), 4) if labels.any() else None},
                         "label_only_auroc": score(labels, kv["label_stat"])["auroc"],
                         "hotspot_only_auroc": score(labels, kv["hotspot_stat"])["auroc"],
                         "hotspots": kv["hotspots"]}
    # second stage: estimated additive trigger in the inferred target class (first-stage flags p < 0.05);
    # three statistics, so the Bonferroni factor becomes 3: min(1.5 * p_comb, 3 * p_template)
    t = time.time()
    tm = detect.template_scores(xp, yp, kv["p_value"] < 0.05, data.num_classes, P.x_fit, x_cal, y_cal, seed=cfg.seed)
    p3 = np.minimum(1.0, np.minimum(1.5 * kv["p_value"], 3 * tm["p_value"]))
    timing["kavach_template"] = time.time() - t + timing["kavach"]
    results["kavach_template"] = {**score(labels, -np.log10(p3) + 1e-3 * kv["score"]),
                                  **{k: v for k, v in tm.items() if k != "p_value"}}
    t = time.time()
    feats = detect.victim_features(victim, xp, cfg.dataset)
    results["spectral_signatures"] = score(labels, detect.spectral_signatures(feats, yp))
    timing["spectral_signatures"] = time.time() - t
    t = time.time()
    results["activation_clustering"] = score(labels, detect.activation_clustering(feats, yp, cfg.seed))
    timing["activation_clustering"] = time.time() - t
    t = time.time()
    results["strip"] = score(labels, detect.strip(victim, xp, x_cal, cfg.dataset, cfg.strip_n, cfg.seed))
    timing["strip"] = time.time() - t
    for name in DETECTORS:
        r = results[name]
        log(f"  {name:22s} AUROC {r['auroc']}  TPR@5%FPR {r['tpr_at_5pct_fpr']}")

    out = {"config": asdict(cfg), "protocol": __doc__.split("Protocol")[1].strip(),
           "sizes": {"contributed": len(xp), "poisoned": len(pidx), "trusted_fit": len(P.x_fit),
                     "calibration": len(x_cal), "test": len(data.y_test)},
           "victim": victim_stats, "trusted_model": trusted_stats, "detectors": results,
           "timing_s": {k: round(v, 2) for k, v in timing.items()},
           "total_time_s": round(time.time() - t0, 1),
           "environment": {"device": device, "python": platform.python_version()}}
    path = os.path.join(cfg.out_dir, f"{cfg.dataset}_{cfg.attack}_{cfg.arch}{cfg.sid}.json")
    write_json(path, out)
    out["path"] = path
    return out


def results_table(paths: list[str]) -> str:
    rows = []
    for p in sorted(paths):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        c = r["config"]
        cells = []
        for d in DETECTORS:
            m = r["detectors"].get(d, {})
            cells.append(f"{m['auroc']:.3f} / {m['tpr_at_5pct_fpr']:.2f}" if m.get("auroc") is not None else "–")
        rows.append(f"| {c['dataset']} | {c['attack']} | {c['seed']}{f" (target {c['target']})" if c.get('target') else ''} | {r['victim']['clean_accuracy']:.3f} | "
                    f"{r['victim']['attack_success_rate']:.3f} | " + " | ".join(cells) + " |")
    head = ("| dataset | attack | seed | victim acc | ASR | KAVACH | KAVACH + template | Spectral Sig. | "
            "Activation Clust. | STRIP |\n|---|---|---|---|---|---|---|---|---|---|")
    return (head + "\n" + "\n".join(rows) + "\n\nCells: AUROC / TPR at 5% FPR for detecting the poisoned "
            "training samples (higher is better).")
