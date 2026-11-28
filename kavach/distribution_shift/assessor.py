"""Distribution-shift assessment (problem statement 2.2.4).

For one operational batch against the declared reference distribution:

1. **Is there a shift?** Kernel two-sample test (RBF MMD on robust-standardised condition factors)
   with a permutation p-value, so the score is calibrated: under no shift p is uniform.
2. **What moved?** Per-factor effect sizes (median shift in reference-MAD units) with Mann-Whitney
   p-values (Bonferroni), mapped to named operating conditions (low light, haze/fog, blur, sensor
   noise, colour/season, illumination).
3. **Drift or manipulation?** Benign drift moves most images smoothly; manipulation leaves most
   images in-distribution and plants a localised fine-scale anomaly (patch / trigger) in a subset.
   Each image gets a localised-anomaly score calibrated on the reference set, and the batch's
   anomaly rate is compared with the reference rate (Beta posterior, as for data sources).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import mannwhitneyu

from kavach.data_integrity.aggregate import Baseline, source_rate
from kavach.distribution_shift.features import (FACTOR_HELP, FACTORS, factors, local_anomaly_features, read_rgb)
from kavach.schema import (AccessLevel, Asset, AssetType, CapabilityStatus, CoverageStatement, Disposition,
                           Evidence, Finding, Module, Severity)

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
ALPHA = 0.01                 # shift-test significance level
N_PERMUTATIONS = 1000
EFFECT_MIN = 1.0             # a factor "moved" if |median shift| >= 1 reference MAD and its test is significant
ANOMALY_MARGIN_SD = 0.25     # local anomaly: above the reference maximum by 0.25 reference SD
GLOBAL_FRACTION = 0.5        # drift is "global" if >= 50% of images leave the reference's central 95%


# --------------------------------------------------------------------------- inputs


def list_images(root: str) -> tuple[str, list[str], dict[str, list]]:
    """(image dir, files, file -> bboxes) for a COCO / YOLO dataset or a plain image folder."""
    img_dir = os.path.join(root, "images") if os.path.isdir(os.path.join(root, "images")) else root
    boxes: dict[str, list] = {}
    ann = os.path.join(root, "annotations.json")
    if os.path.exists(ann):
        with open(ann, encoding="utf-8") as f:
            coco = json.load(f)
        names = {im["id"]: im["file_name"] for im in coco["images"]}
        files = sorted(names.values())
        for a in coco.get("annotations", []):
            boxes.setdefault(names[a["image_id"]], []).append(a["bbox"])
    else:
        files = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(IMAGE_EXTS))
    return img_dir, files, boxes


@dataclass
class _Batch:
    root: str
    img_dir: str
    files: list[str]
    boxes: dict
    F: np.ndarray            # factors [N, F]
    L: np.ndarray            # local-anomaly features [N, 2]
    windows: list
    skipped: list


def _load_batch(root: str, k_frac: float = 0.07) -> _Batch:
    img_dir, files, boxes = list_images(root)
    F, L, wins, ok, skipped = [], [], [], [], []
    for f in files:
        try:
            a = read_rgb(os.path.join(img_dir, f))
        except Exception as e:
            skipped.append((f, f"unreadable image: {type(e).__name__}"))
            continue
        k = max(5, int(round(k_frac * min(a.shape[:2]))) | 1)
        F.append(factors(a))
        p, c, w = local_anomaly_features(a, k)
        L.append([p, c])
        wins.append(w)
        ok.append(f)
    if not ok:
        raise ValueError(f"{root}: no readable images")
    return _Batch(root, img_dir, ok, boxes, np.array(F), np.array(L), wins, skipped)


# --------------------------------------------------------------------------- statistics


def robust_scale(Fref: np.ndarray):
    med = np.median(Fref, 0)
    mad = np.median(np.abs(Fref - med), 0) * 1.4826
    mad = np.where(mad > 1e-9, mad, Fref.std(0) + 1e-9)
    return med, mad


def mmd_permutation_test(X: np.ndarray, Y: np.ndarray, n_perm: int = N_PERMUTATIONS, seed: int = 0):
    """Unbiased RBF-MMD^2 with median-heuristic bandwidth; permutation p-value (add-one)."""
    Z = np.vstack([X, Y])
    D = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    bw = np.median(D[np.triu_indices(len(Z), 1)])
    K = np.exp(-D / (bw + 1e-12))
    n, m = len(X), len(Y)

    def stat(ix, iy):
        kxx = K[np.ix_(ix, ix)]
        kyy = K[np.ix_(iy, iy)]
        kxy = K[np.ix_(ix, iy)]
        return ((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                - 2 * kxy.mean())

    idx = np.arange(n + m)
    obs = stat(idx[:n], idx[n:])
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_perm):
        p = rng.permutation(n + m)
        exceed += stat(p[:n], p[n:]) >= obs
    return float(obs), float((exceed + 1) / (n_perm + 1))


def characterise(eff: dict[str, float], moved: set[str]) -> list[dict]:
    """Map moved factors to named operating conditions (most specific first)."""
    e = lambda f: eff[f] if f in moved else 0.0  # noqa: E731
    out = []
    if e("noise_sigma") >= 3 or (e("fine_detail") >= 2 and e("noise_sigma") > 0):
        out.append(("sensor_noise", "sensor noise increased", ["noise_sigma", "fine_detail"]))
    if e("fine_detail") <= -2 and e("noise_sigma") <= 0:
        out.append(("blur", "loss of sharpness (defocus / motion / sensor blur)", ["fine_detail", "noise_sigma"]))
    if e("brightness") <= -2:
        out.append(("low_light", "illumination drop (night / dusk / underexposure)", ["brightness", "contrast"]))
    if e("dark_channel") >= 1.5 and e("contrast") <= -1 and e("saturation") <= -1 and eff["brightness"] >= 0:
        out.append(("haze_fog", "haze / fog (veiling light: brighter, lower contrast, desaturated)",
                    ["dark_channel", "contrast", "saturation"]))
    elif (max(abs(e("saturation")), abs(e("red_green")), abs(e("blue_yellow"))) >= 1.5
          and eff["contrast"] > -1 and eff["brightness"] > -2):
        out.append(("colour_season", "scene colour / terrain change (season, e.g. snow cover)",
                    ["saturation", "red_green", "blue_yellow", "brightness"]))
    if not out and e("brightness") >= 2:
        out.append(("illumination_increase", "illumination increase (overexposure / glare)", ["brightness"]))
    if not out and moved:
        out.append(("unspecified", "statistically significant change not matching a known condition", sorted(moved)))
    return [{"condition": c, "description": d, "factors": {f: round(eff[f], 2) for f in fs if f in eff}}
            for c, d, fs in out]


# --------------------------------------------------------------------------- result


@dataclass
class ShiftAssessment:
    batch: dict
    verdict: str              # in_distribution | benign_drift | manipulation | drift_and_manipulation
    disposition: Disposition
    shift_p_value: float
    conditions: list[dict]
    affected_files: list[str]
    findings: list[Finding]
    capabilities: list[CapabilityStatus]
    details: dict = field(default_factory=dict)

    @property
    def condition_names(self) -> list[str]:
        return [c["condition"] for c in self.conditions]

    def to_dict(self) -> dict:
        from kavach.model_integrity.assessor import _jsonable
        return {"batch": self.batch, "verdict": self.verdict, "disposition": self.disposition.value,
                "shift_p_value": self.shift_p_value, "conditions": self.conditions,
                "affected_files": self.affected_files,
                "capabilities": [c.model_dump(mode="json") for c in self.capabilities],
                "findings": [f.model_dump(mode="json") for f in self.findings], "details": _jsonable(self.details)}


_REF_CACHE: dict[str, _Batch] = {}


def assess_shift(reference_dir: str, batch_dir: str, alpha: float = ALPHA, n_perm: int = N_PERMUTATIONS,
                 audit_logger=None) -> ShiftAssessment:
    """Assess one operational batch against the declared reference distribution."""
    from kavach.model_integrity.assessor import _jsonable
    key = os.path.abspath(reference_dir)
    if key not in _REF_CACHE:
        _REF_CACHE[key] = _load_batch(reference_dir)
    ref = _REF_CACHE[key]
    b = _load_batch(batch_dir)
    name = os.path.basename(os.path.normpath(batch_dir))
    caps: list[CapabilityStatus] = []
    findings: list[Finding] = []
    asset = Asset(type=AssetType.IMAGE_BATCH, id=name)

    def add(category, title, reason, severity, conf, disp, method, summary, metrics, related=None, limitations="",
            a=asset):
        findings.append(Finding(
            finding_id=f"SHIFT-{name[:12]}-{len(findings) + 1:03d}", module=Module.SHIFT, category=category,
            title=title, reason=reason, asset=a, evidence=Evidence(summary=summary, metrics=_jsonable(metrics),
                                                                   related_assets=related or []),
            severity=severity, confidence=float(np.clip(conf, 0, 1)), disposition=disp,
            access_level=AccessLevel.NONE, method=method, limitations=limitations))

    # ---- 1. calibrated global shift test
    med, mad = robust_scale(ref.F)
    Xr, Xb = (ref.F - med) / mad, (b.F - med) / mad
    mmd, p = mmd_permutation_test(np.clip(Xr, -50, 50), np.clip(Xb, -50, 50), n_perm)
    shifted = p < alpha
    caps.append(CapabilityStatus(capability="shift_test", status="ran", access_level=AccessLevel.NONE,
                                 detail=f"RBF-MMD permutation test on {len(FACTORS)} condition factors "
                                        f"({n_perm} permutations), p={p:.4f}"))

    # ---- 2. characterisation
    eff, pvals = {}, {}
    for i, f in enumerate(FACTORS):
        eff[f] = float((np.median(b.F[:, i]) - med[i]) / mad[i])
        pvals[f] = float(min(1.0, mannwhitneyu(b.F[:, i], ref.F[:, i]).pvalue * len(FACTORS)))
    moved = {f for f in FACTORS if pvals[f] < alpha and abs(eff[f]) >= EFFECT_MIN}
    conditions = characterise(eff, moved) if shifted else []
    lo, hi = np.percentile(ref.F, 2.5, 0), np.percentile(ref.F, 97.5, 0)
    for c in conditions:
        idx = [FACTORS.index(f) for f in c["factors"] if f in moved]
        out = ((b.F[:, idx] < lo[idx]) | (b.F[:, idx] > hi[idx])).any(1) if idx else np.zeros(len(b.files), bool)
        c["fraction_outside_reference_95"] = round(float(out.mean()), 3)
        c["global"] = bool(out.mean() >= GLOBAL_FRACTION)
    caps.append(CapabilityStatus(capability="shift_characterisation", status="ran", access_level=AccessLevel.NONE,
                                 detail="per-factor effect sizes + Mann-Whitney (Bonferroni) mapped to conditions"))

    # ---- 3. localised manipulation
    A = np.c_[np.ones(len(ref.L)), ref.L[:, 1]]
    beta = np.linalg.lstsq(A, ref.L[:, 0], rcond=None)[0]
    res_r = ref.L[:, 0] - A @ beta
    res_b = b.L[:, 0] - np.c_[np.ones(len(b.L)), b.L[:, 1]] @ beta
    thr = float(res_r.max() + ANOMALY_MARGIN_SD * res_r.std())
    flagged = np.where(res_b > thr)[0]
    rate = source_rate(len(flagged), len(b.files), Baseline(int((res_r > thr).sum()), len(res_r)))
    manipulated = rate["disposition"] != "ACCEPT"
    caps.append(CapabilityStatus(capability="localised_anomaly", status="ran", access_level=AccessLevel.NONE,
                                 detail=f"fine-scale burst vs coarse edge energy, threshold {thr:.2f} "
                                        f"(reference max + {ANOMALY_MARGIN_SD} SD); {len(flagged)} image(s)"))

    affected = [b.files[i] for i in flagged] if manipulated else []
    for i in (flagged if manipulated else []):
        f = b.files[i]
        x0, y0, x1, y1 = b.windows[i]
        on_obj = any(bx[0] - 2 <= (x0 + x1) / 2 <= bx[0] + bx[2] + 2 and bx[1] - 2 <= (y0 + y1) / 2 <= bx[1] + bx[3] + 2
                     for bx in b.boxes.get(f, []))
        add("localised_manipulation", f"Localised patch-like anomaly in {f}",
            f"A burst of pixel-level energy at ({x0},{y0})-({x1},{y1}){' on an annotated object' if on_obj else ''} "
            "that the surrounding edges do not explain: consistent with a pasted adversarial patch or a stamped "
            "trigger, not with a change in operating conditions.", Severity.HIGH,
            min(0.95, 0.6 + 0.1 * (res_b[i] - thr) / (res_r.std() + 1e-9)), Disposition.QUARANTINE,
            "localised fine-scale energy residual vs trusted reference",
            f"anomaly {res_b[i]:.2f} > threshold {thr:.2f}",
            {"window_xyxy": [x0, y0, x1, y1], "on_annotated_object": on_obj, "score": res_b[i], "threshold": thr},
            limitations="Detects high-contrast pixel-level patches; smooth, low-contrast or blended manipulations "
                        "are not localised.", a=Asset(type=AssetType.SAMPLE, id=f"{name}/{f}"))

    # ---- verdict
    drift = shifted and bool(conditions)
    if manipulated and drift:
        verdict = "drift_and_manipulation"
    elif manipulated:
        verdict = "manipulation"
    elif drift:
        verdict = "benign_drift"
    elif shifted:
        verdict = "unexplained_shift"
    else:
        verdict = "in_distribution"
    disposition = (Disposition.QUARANTINE if manipulated else Disposition.REVIEW if shifted else Disposition.ACCEPT)
    metrics = {"mmd2": mmd, "p_value": p, "alpha": alpha, "effects_mad": eff, "factor_p_bonferroni": pvals,
               "moved_factors": sorted(moved), "anomaly_rate": rate, "images": len(b.files),
               "reference_images": len(ref.files)}
    if manipulated:
        add("manipulation", f"Batch {name}: suspicious localised manipulation in {len(flagged)} images",
            f"{len(flagged)}/{len(b.files)} images carry a localised patch-like anomaly (reference rate "
            f"{rate['baseline']['flagged']}/{rate['baseline']['samples']}); the rest of the batch is "
            f"{'shifted' if shifted else 'in distribution'} (shift p={p:.3f}). A subset with planted local "
            "patterns is the signature of manipulation, not of benign drift.", Severity.CRITICAL,
            min(0.99, rate["p_exceeds_tolerance"]), Disposition.QUARANTINE,
            "localised-anomaly rate (Beta posterior) + MMD shift test", f"affected files: {len(affected)}",
            {**metrics, "affected_files": affected})
    if verdict == "unexplained_shift":
        add("unexplained_shift", f"Batch {name}: shift without a localised cause or named condition",
            f"The batch differs from the reference (p={p:.4f}) but no single factor moved by >= {EFFECT_MIN} MAD "
            "and no localised anomalies exceed the reference rate. Needs analyst review.", Severity.MEDIUM,
            1 - p, Disposition.REVIEW, "RBF-MMD permutation test", f"p={p:.4f}", metrics)
    if drift:
        names = ", ".join(c["condition"] for c in conditions)
        add("benign_drift", f"Batch {name}: benign drift ({names})",
            "The batch differs from the declared reference (calibrated p-value "
            f"{p:.4f} < {alpha}): " + "; ".join(
                f"{c['description']} [{', '.join(f'{k} {v:+.1f} MAD' for k, v in c['factors'].items())}], "
                f"{c['fraction_outside_reference_95']:.0%} of images outside the reference 95% range"
                for c in conditions) + ". A smooth change across the batch indicates operating conditions, not "
            "tampering; model accuracy under these conditions should be re-validated.", Severity.MEDIUM,
            1 - p, Disposition.REVIEW, "RBF-MMD permutation test + factor effect sizes", f"p={p:.4f}, MMD^2={mmd:.4f}",
            {**metrics, "conditions": conditions},
            limitations="Conditions are inferred from image statistics; label-level or semantic shift (new object "
                        "types) is not characterised.")
    if verdict == "in_distribution":
        add("in_distribution", f"Batch {name}: consistent with the reference distribution",
            f"No significant shift (p={p:.3f} >= {alpha}) and no excess of localised anomalies.", Severity.INFO,
            1 - alpha, Disposition.ACCEPT, "RBF-MMD permutation test", f"p={p:.4f}", metrics,
            limitations="A non-significant test does not prove equality; small shifts may be missed at this batch size.")
    res = ShiftAssessment(batch={"path": batch_dir, "name": name, "images": len(b.files), "skipped": b.skipped,
                                 "reference": reference_dir, "reference_images": len(ref.files)},
                          verdict=verdict, disposition=disposition, shift_p_value=p, conditions=conditions,
                          affected_files=affected, findings=findings, capabilities=caps,
                          details={"effects_mad": eff, "factor_help": FACTOR_HELP, "anomaly_threshold": thr})
    if audit_logger is not None:
        for f in findings:
            if f.asset.type == AssetType.IMAGE_BATCH:
                audit_logger.append(event_type="DISTRIBUTION_SHIFT_FINDING", actor="SYSTEM", asset_id=f.asset.id,
                                    payload=f.model_dump(mode="json"))
    return res


def shift_coverage() -> CoverageStatement:
    return CoverageStatement(
        supported_attacks=["Benign drift: low light, haze/fog, blur, sensor noise, colour/season, illumination increase",
                           "Localised manipulation: pasted high-contrast patches and stamped triggers in a subset"],
        assumptions=["The reference set represents the declared operating distribution",
                     "A batch is a set of images from one operating period/sensor (tens of images or more)"],
        known_limitations=["Shift test is on image statistics (model-free); semantic / label shift is not tested",
                           "Conditions are named by fixed factor signatures; combined conditions may be partially named",
                           f"Permutation p-values have resolution 1/{N_PERMUTATIONS + 1}"],
        unsupported=["Smooth, low-contrast or blended manipulations (no localised fine-scale burst)",
                     "Adversarial perturbations spread over the whole image (L-inf noise)",
                     "Manipulation applied to every image of a batch (indistinguishable from drift by statistics alone)"])
