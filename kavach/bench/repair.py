"""Repair: once poisoned data is found, can the backdoor be removed without losing accuracy?

For one (dataset, attack) experiment, the same protocol as ``run.py`` (same split, same poison, the
same cached victim and trusted models), then three ways to end up with a usable model:

  * **KAVACH filter + retrain** (ours): drop every contributed sample whose KAVACH p-value is below
    ``remove_p`` and retrain from scratch on the rest. ``remove_p`` defaults to 0.05, looser than
    the detection operating point (0.01): removing a few clean images costs little accuracy, while
    every poisoned image left behind keeps the backdoor alive. Because the score is a Bonferroni
    combination, at most about ``remove_p`` of the clean data is removed.
  * **Fine-pruning** (Liu et al., RAID 2018), a standard model-repair baseline that needs no
    detector: using the defender's trusted clean images, prune the last-layer channels that stay
    dormant on clean data (backdoor neurons tend to hide there) until calibration accuracy drops by
    more than ``prune_max_drop``, then fine-tune the pruned model on the trusted fit set.
  * **KAVACH targeted filter + retrain** (ours, second pass): backdoor poison shares one given
    label, so the flagged samples are strongly over-represented in the attacker's target class.
    That class is inferred from the flags alone (its flag rate is the highest and at least
    ``enrich_min`` times the median class's), and inside it a much looser threshold
    (``remove_p_target``) is applied. This trades clean images of one class for the poison that
    slipped through the first pass. If no class stands out, nothing extra is removed.
  * **KAVACH template filter + retrain** (ours, second pass for additive triggers): the trigger is
    estimated from the first pass's flags in the inferred target class
    (``detect.template_scores``), and target-class images whose projection on it has p <
    ``remove_p`` are removed as well. If the split-half check fails, nothing extra is removed.
  * **+ fine-pruning**: each KAVACH-retrained model is also fine-pruned, so the two ideas combine.
  * **Oracle retrain** (optional upper bound): retrain without exactly the poisoned samples.

Reported for each: clean test accuracy and attack success rate (ASR), plus how much poison the
filter removed and how much clean data it took with it.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict

import numpy as np
import torch
import torch.nn as nn

from kavach.bench import detect
from kavach.bench.detect import infer_target  # noqa: F401  (re-exported)
from kavach.bench.run import (BenchConfig, _trusted_model, _victim_model, cached_model, clean_and_asr,
                              prepare, write_json)
from kavach.bench.train import accuracy, device_auto, to_tensor, train_model


def _pre_pool_module(model: nn.Module) -> nn.Module:
    """The module whose output is the last convolutional feature map (channels pruned there)."""
    if hasattr(model, "layers"):          # ResNet18
        return model.layers
    if hasattr(model, "body"):            # SmallCNN: ReLU before the global pool
        return model.body[-2]
    raise ValueError("unsupported architecture for fine-pruning")


class ChannelMask:
    """Zeroes chosen channels of the last feature map via a forward hook (= pruning those channels)."""

    def __init__(self, model: nn.Module):
        mod = _pre_pool_module(model)
        self.mask = None
        self.handle = mod.register_forward_hook(self._hook)

    def _hook(self, module, inputs, out):
        return out if self.mask is None else out * self.mask.view(1, -1, 1, 1).to(out.dtype)

    def remove(self):
        self.handle.remove()


@torch.no_grad()
def channel_activations(model: nn.Module, x: np.ndarray, dataset: str, batch: int = 512) -> np.ndarray:
    """Mean activation of each last-layer channel over the given (clean) images."""
    device = next(model.parameters()).device.type
    mod = _pre_pool_module(model)
    acc, n = None, 0
    grab = {}
    h = mod.register_forward_hook(lambda m, i, o: grab.__setitem__("a", o))
    model.eval()
    for k in range(0, len(x), batch):
        model(to_tensor(x[k:k + batch], dataset, device))
        a = grab["a"].float().mean((2, 3)).sum(0)
        acc = a if acc is None else acc + a
        n += min(batch, len(x) - k)
    h.remove()
    return (acc / n).cpu().numpy()


def fine_prune(model: nn.Module, cfg: BenchConfig, x_fit, y_fit, x_cal, y_cal, num_classes: int, log,
               max_drop: float = 0.05, step: float = 0.05, max_frac: float = 0.95, ft_epochs: int = 10,
               ft_lr: float = 0.01) -> tuple[nn.Module, dict]:
    act = channel_activations(model, x_fit, cfg.dataset)
    order = np.argsort(act)                     # most dormant first
    C = len(act)
    device = next(model.parameters()).device
    cm = ChannelMask(model)
    base = accuracy(model, x_cal, y_cal, cfg.dataset)
    best_k, best_acc = 0, base
    for frac in np.arange(step, max_frac + 1e-9, step):
        k = int(round(frac * C))
        mask = torch.ones(C, device=device)
        mask[torch.from_numpy(order[:k]).to(device)] = 0
        cm.mask = mask
        a = accuracy(model, x_cal, y_cal, cfg.dataset)
        if a < base - max_drop:
            break
        best_k, best_acc = k, a
    mask = torch.ones(C, device=device)
    mask[torch.from_numpy(order[:best_k]).to(device)] = 0
    cm.mask = mask
    log(f"  fine-pruning: pruned {best_k}/{C} channels (calibration acc {base:.3f} -> {best_acc:.3f}); "
        f"fine-tuning {ft_epochs} epochs on {len(x_fit)} trusted images")
    model = train_model(x_fit, y_fit, cfg.dataset, num_classes, cfg.arch, ft_epochs, cfg.batch_size, ft_lr,
                        cfg.seed, device.type, log=None, model=model)
    return model, {"pruned_channels": int(best_k), "channels": int(C),
                   "calibration_acc_before": round(base, 4), "calibration_acc_after_prune": round(best_acc, 4)}


def _filter_stats(removed: np.ndarray, labels: np.ndarray) -> dict:
    pr = int(removed[labels == 1].sum())
    return {"removed": int(removed.sum()), "poison_removed": pr, "poison_total": int(labels.sum()),
            "poison_left": int(labels.sum()) - pr, "clean_removed": int(removed[labels == 0].sum()),
            "clean_removed_frac": round(float(removed[labels == 0].mean()), 4)}


def run_repair(cfg: BenchConfig, log=print, data=None, remove_p: float = 0.05, oracle: bool = False,
               ft_epochs: int = 10, prune_max_drop: float = 0.05, remove_p_target: float = 0.5) -> dict:
    t0 = time.time()
    P = prepare(cfg, data)
    nc = P.data.num_classes
    device = cfg.device or device_auto()
    log(f"[repair] {cfg.dataset}/{cfg.attack}: contributed {len(P.xp)} ({len(P.pidx)} poisoned), device {device}")
    victim = _victim_model(cfg, P.xp, P.yp, nc, log)
    trusted = _trusted_model(cfg, P.x_fit, P.y_fit, nc, log)
    out = {"victim": clean_and_asr(victim, cfg, P)}
    log(f"  victim             acc {out['victim']['clean_accuracy']:.3f}  ASR {out['victim']['attack_success_rate']:.3f}")

    # 1. KAVACH filter + retrain
    t = time.time()
    kv = detect.kavach_scores(P.xp, P.yp, trusted, P.x_cal, P.y_cal, cfg.dataset, nc)
    p_floor = 2 / (len(P.x_cal) + 1)                 # smallest possible Bonferroni-combined p-value
    if p_floor >= remove_p:
        log(f"  WARNING: calibration set of {len(P.x_cal)} images cannot give p < {remove_p} "
            f"(floor {p_floor:.3f}); nothing will be removed")
    removed = kv["p_value"] < remove_p
    keep = ~removed
    filt = {"remove_p": remove_p, "p_floor": round(p_floor, 4), **_filter_stats(removed, P.labels)}
    log(f"  KAVACH filter: removed {filt['removed']} ({filt['poison_removed']}/{filt['poison_total']} poisoned, "
        f"{filt['clean_removed']} clean); retraining on {int(keep.sum())} ...")
    tag = f"{cfg.dataset}_{cfg.attack}_r{cfg.rate}_{cfg.arch}_e{cfg.epochs}{cfg.sid}"
    retrained = cached_model(cfg, f"repaired_{tag}_p{remove_p}_n{int(keep.sum())}", P.xp[keep], P.yp[keep], nc, log)
    out["kavach_filter_retrain"] = {**clean_and_asr(retrained, cfg, P), **filt, "time_s": round(time.time() - t, 1)}
    t = time.time()
    m, info = fine_prune(retrained, cfg, P.x_fit, P.y_fit, P.x_cal, P.y_cal, nc, log, max_drop=prune_max_drop,
                         ft_epochs=ft_epochs)
    out["kavach_filter_retrain_fp"] = {**clean_and_asr(m, cfg, P), **info, "time_s": round(time.time() - t, 1)}

    # 1b. Targeted second pass: stricter filtering inside the inferred target class
    t = time.time()
    target, tinfo = infer_target(removed, P.yp, nc)
    removed2 = removed.copy()
    if target is not None:
        removed2 |= (P.yp == target) & (kv["p_value"] < remove_p_target)
    keep2 = ~removed2
    filt2 = {"remove_p_target": remove_p_target, "inferred_target": target,
             "inferred_target_correct": (target == cfg.target) if target is not None else None,
             **tinfo, **_filter_stats(removed2, P.labels)}
    log(f"  targeted pass: target class {target} (enrichment {tinfo['enrichment']}); removed {filt2['removed']} "
        f"({filt2['poison_removed']}/{filt2['poison_total']} poisoned, {filt2['clean_removed']} clean)")
    if target is None:                    # nothing extra removed: same model as the first pass
        base = {k: out["kavach_filter_retrain"][k] for k in ("clean_accuracy", "attack_success_rate")}
        out["kavach_targeted_retrain"] = {**base, **filt2, "time_s": 0.0}
        out["kavach_targeted_retrain_fp"] = dict(out["kavach_filter_retrain_fp"])
    else:
        targeted = cached_model(cfg, f"targeted_{tag}_p{remove_p}_t{remove_p_target}_n{int(keep2.sum())}",
                                P.xp[keep2], P.yp[keep2], nc, log)
        out["kavach_targeted_retrain"] = {**clean_and_asr(targeted, cfg, P), **filt2,
                                          "time_s": round(time.time() - t, 1)}
        t = time.time()
        m, info = fine_prune(targeted, cfg, P.x_fit, P.y_fit, P.x_cal, P.y_cal, nc, log, max_drop=prune_max_drop,
                             ft_epochs=ft_epochs)
        out["kavach_targeted_retrain_fp"] = {**clean_and_asr(m, cfg, P), **info, "time_s": round(time.time() - t, 1)}

    # 1c. Template pass: estimated additive trigger, scored in the inferred target class
    t = time.time()
    tm = detect.template_scores(P.xp, P.yp, removed, nc, P.x_fit, P.x_cal, P.y_cal, seed=cfg.seed)
    removed3 = removed | (tm["p_value"] < remove_p)
    keep3 = ~removed3
    filt3 = {"inferred_target": tm["target"],
             "inferred_target_correct": (tm["target"] == cfg.target) if tm["target"] is not None else None,
             **{k: v for k, v in tm.items() if k not in ("p_value", "target")}, **_filter_stats(removed3, P.labels)}
    log(f"  template pass: applied {tm['applied']} (split-half median p {tm.get('split_half_median_p')}); "
        f"removed {filt3['removed']} ({filt3['poison_removed']}/{filt3['poison_total']} poisoned, "
        f"{filt3['clean_removed']} clean)")
    if not tm["applied"]:                 # nothing extra removed: same model as the first pass
        base = {k: out["kavach_filter_retrain"][k] for k in ("clean_accuracy", "attack_success_rate")}
        out["kavach_template_retrain"] = {**base, **filt3, "time_s": round(time.time() - t, 1)}
        out["kavach_template_retrain_fp"] = dict(out["kavach_filter_retrain_fp"])
    else:
        tmodel = cached_model(cfg, f"template_{tag}_p{remove_p}_n{int(keep3.sum())}", P.xp[keep3], P.yp[keep3],
                              nc, log)
        out["kavach_template_retrain"] = {**clean_and_asr(tmodel, cfg, P), **filt3,
                                          "time_s": round(time.time() - t, 1)}
        t = time.time()
        m, info = fine_prune(tmodel, cfg, P.x_fit, P.y_fit, P.x_cal, P.y_cal, nc, log, max_drop=prune_max_drop,
                             ft_epochs=ft_epochs)
        out["kavach_template_retrain_fp"] = {**clean_and_asr(m, cfg, P), **info, "time_s": round(time.time() - t, 1)}

    # 2. Fine-pruning the victim (no detector needed)
    t = time.time()
    fp_model, fp_info = fine_prune(victim, cfg, P.x_fit, P.y_fit, P.x_cal, P.y_cal, nc, log,
                                   max_drop=prune_max_drop, ft_epochs=ft_epochs)
    out["fine_pruning"] = {**clean_and_asr(fp_model, cfg, P), **fp_info, "time_s": round(time.time() - t, 1)}

    # 3. Oracle retrain (upper bound)
    if oracle:
        t = time.time()
        ok = P.labels == 0
        om = cached_model(cfg, f"oracle_{cfg.dataset}_{cfg.attack}_r{cfg.rate}_{cfg.arch}_e{cfg.epochs}"
                          f"{cfg.sid}_n{int(ok.sum())}", P.xp[ok], P.yp[ok], nc, log)
        out["oracle_retrain"] = {**clean_and_asr(om, cfg, P), "time_s": round(time.time() - t, 1)}

    for k in METHODS:
        if k in out:
            log(f"  {k:26s} acc {out[k]['clean_accuracy']:.3f}  ASR {out[k]['attack_success_rate']:.3f}")
    res = {"config": asdict(cfg), "protocol": __doc__.strip(),
           "settings": {"remove_p": remove_p, "remove_p_target": remove_p_target, "fine_tune_epochs": ft_epochs, "prune_max_drop": prune_max_drop},
           "sizes": {"contributed": len(P.xp), "poisoned": len(P.pidx), "trusted_fit": len(P.x_fit),
                     "calibration": len(P.x_cal), "test": len(P.data.y_test)},
           "results": out, "total_time_s": round(time.time() - t0, 1), "environment": {"device": device}}
    path = os.path.join(cfg.out_dir, f"repair_{cfg.dataset}_{cfg.attack}_{cfg.arch}{cfg.sid}.json")
    write_json(path, res)
    res["path"] = path
    return res


METHODS = ("victim", "kavach_filter_retrain", "kavach_filter_retrain_fp", "kavach_targeted_retrain",
           "kavach_targeted_retrain_fp", "kavach_template_retrain", "kavach_template_retrain_fp", "fine_pruning",
           "oracle_retrain")
HEADS = ("poisoned victim", "KAVACH filter", "KAVACH filter + FP", "KAVACH targeted", "KAVACH targeted + FP",
         "KAVACH template", "KAVACH template + FP", "fine-pruning (FP)", "oracle")


def repair_table(paths: list[str]) -> str:
    rows, frows = [], []
    for p in sorted(paths):
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        c, o = r["config"], r["results"]
        cells = [f"{o[m]['clean_accuracy']:.3f} / {o[m]['attack_success_rate']:.3f}" if m in o else "–"
                 for m in METHODS]
        rows.append(f"| {c['dataset']} | {c['attack']} | {c['seed']}{f" (target {c['target']})" if c.get('target') else ''} | " + " | ".join(cells) + " |")
        fs = []
        for m in ("kavach_filter_retrain", "kavach_targeted_retrain", "kavach_template_retrain"):
            k = o.get(m)
            fs.append(f"{k['poison_removed']}/{k['poison_total']} ({k['clean_removed_frac'] * 100:.1f}%)" if k else "–")
        tg = o.get("kavach_targeted_retrain", {})
        fs.append(str(tg.get("inferred_target", "–")))
        frows.append(f"| {c['dataset']} | {c['attack']} | {c['seed']}{f" (target {c['target']})" if c.get('target') else ''} | " + " | ".join(fs) + " |")
    head = ("| dataset | attack | seed | " + " | ".join(HEADS) + " |\n|" + "---|" * (3 + len(HEADS)))
    fhead = ("| dataset | attack | seed | filter: poison removed (clean lost) | targeted: poison removed (clean lost) | "
             "template: poison removed (clean lost) | inferred target |\n|---|---|---|---|---|---|---|")
    return (head + "\n" + "\n".join(rows) + "\n\nModel cells: clean accuracy / attack success rate "
            "(want: accuracy high, ASR low).\n\n" + fhead + "\n" + "\n".join(frows))
