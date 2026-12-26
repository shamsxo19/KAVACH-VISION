"""Multi-seed summary: mean ± sample standard deviation over seeds (``kavach bench summary``).

A seed changes the trusted / contributed split, which samples are poisoned, the Blend and WaNet
trigger patterns, and training. The overall rows first average over the settings *within* each seed
and then take mean ± std over seeds, so the spread is between independent repetitions. Seeds that
lack a setting (or a method) are left out of the overall row, and ``n`` says how many were used.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from kavach.bench.repair import HEADS, METHODS
from kavach.bench.run import DETECTORS

DETECTOR_HEADS = ("KAVACH", "KAVACH + template", "Spectral Sig.", "Activation Clust.", "STRIP")


def _load(results_dir: str) -> tuple[dict, dict]:
    """``{(dataset, attack): {seed: result}}`` for detection and for repair files."""
    det, rep = {}, {}
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        c = r["config"]
        group = rep if os.path.basename(p).startswith("repair_") else det
        seeds = group.setdefault((c["dataset"], c["attack"]), {})
        run = (c["seed"], c.get("target", 0))     # a repetition: seed, and the target class
        if run in seeds:
            raise ValueError(f"two results for {c['dataset']}/{c['attack']} seed {c['seed']} target {run[1]} in "
                             f"{results_dir}; "
                             "keep different architectures in separate folders")
        seeds[run] = r
    return det, rep


def mean_std(v: list[float], digits: int = 3, sign: bool = False) -> str:
    if not v:
        return "–"
    s = f"{np.mean(v):{'+' if sign else ''}.{digits}f}"
    return s + (f" ± {np.std(v, ddof=1):.{digits}f}" if len(v) > 1 else "")


def _overall(group: dict, get) -> list[float]:
    """One value per seed: the mean over all settings, for the seeds that have every setting."""
    out = []
    for s in sorted({s for runs in group.values() for s in runs}):
        vals = [get(runs[s]) if s in runs else None for runs in group.values()]
        if all(v is not None for v in vals):
            out.append(float(np.mean(vals)))
    return out


def _table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows])


def detection_summary(det: dict) -> str:
    def auroc(d):
        return lambda r: r["detectors"].get(d, {}).get("auroc")
    rows = []
    for (ds, a), runs in sorted(det.items()):
        cells = [mean_std([v for v in map(auroc(d), runs.values()) if v is not None]) for d in DETECTORS]
        rows.append([ds, a, str(len(runs)), *cells])
    overall = [_overall(det, auroc(d)) for d in DETECTORS]
    rows.append(["**mean**", "all", str(max(map(len, overall))), *map(mean_std, overall)])
    return _table(["dataset", "attack", "seeds", *DETECTOR_HEADS], rows)


def repair_summary(rep: dict) -> str:
    def val(m, k):
        return lambda r: r["results"].get(m, {}).get(k)

    def drop(m):
        return lambda r: (r["results"][m]["clean_accuracy"] - r["results"]["victim"]["clean_accuracy"]
                          if m in r["results"] else None)
    rows = []
    for (ds, a), runs in sorted(rep.items()):
        cells = [mean_std([v for v in map(val(m, "attack_success_rate"), runs.values()) if v is not None])
                 for m in METHODS]
        rows.append([ds, a, str(len(runs)), *cells])
    per_setting = _table(["dataset", "attack", "seeds", *HEADS], rows)
    rows = []
    for m, h in zip(METHODS, HEADS):
        asr = _overall(rep, val(m, "attack_success_rate"))
        rows.append([h, str(len(asr)), "–" if m == "victim" else mean_std(_overall(rep, drop(m)), sign=True),
                     mean_std(asr)])
    overall = _table(["mean over settings", "seeds", "clean accuracy change", "ASR"], rows)
    targets = [r["results"]["kavach_targeted_retrain"].get("inferred_target_correct")
               for runs in rep.values() for r in runs.values() if "kavach_targeted_retrain" in r["results"]]
    return (per_setting + "\n\n" + overall + f"\n\nTarget class inferred: correct {targets.count(True)}, "
            f"wrong {targets.count(False)}, abstained {targets.count(None)} (of {len(targets)} runs).")


def summary(results_dir: str) -> str:
    det, rep = _load(results_dir)
    parts = []
    if det:
        parts.append("## Detection: AUROC, mean ± std over seeds\n\n" + detection_summary(det))
    if rep:
        parts.append("## Repair: attack success rate, mean ± std over seeds\n\n" + repair_summary(rep))
    return "\n\n".join(parts) or f"No results in {results_dir}"
