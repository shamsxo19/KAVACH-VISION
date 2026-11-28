"""Training-data integrity assessment (problem statement 2.2.1).

Sample-level checks -> per-sample ``Finding``s -> per-contributor Bayesian aggregation -> ``SourceRisk``.
Nothing here reads the lab answer key; every number comes from the files under assessment, the
trusted reference set and (optionally) the trusted model.
"""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

from kavach.data_integrity import detectors as D
from kavach.data_integrity.aggregate import Baseline, DEFAULT_MARGIN, source_rate
from kavach.data_integrity.dataset import Dataset, load_dataset
from kavach.data_integrity.features import Embedder, image_features, make_embedder
from kavach.models.loader import load_model
from kavach.models.preprocess import normalise_config
from kavach.schema import (AccessLevel, Asset, AssetType, CapabilityStatus, CoverageStatement, Disposition,
                           Evidence, Finding, Module, Severity, SourceRisk)

ATTACK_CLASSES = ["backdoor_trigger", "systematic_mislabel", "label_flip", "near_duplicate_flooding",
                  "out_of_distribution", "corrupt_file"]
_DISP_ORDER = {Disposition.ACCEPT: 0, Disposition.REVIEW: 1, Disposition.QUARANTINE: 2}
_SEVERITY = {"backdoor_trigger": Severity.CRITICAL, "systematic_mislabel": Severity.HIGH, "label_flip": Severity.HIGH,
             "near_duplicate_flooding": Severity.MEDIUM, "out_of_distribution": Severity.MEDIUM,
             "corrupt_file": Severity.MEDIUM}
_TIER_FACTOR = {"penultimate": 1.0, "logits": 0.9, "model_free": 0.75}
SYSTEMATIC_MIN_COUNT = 5
SYSTEMATIC_MIN_SHARE = 0.6      # of the source's label-inconsistent samples are one (true -> given) pair
SYSTEMATIC_MIN_COVERAGE = 0.5   # and that pair covers at least half the source's objects of the true class
TRIGGER_MIN_CARRIERS = 3
TRIGGER_MIN_TARGET_SHARE = 0.8


def worst(ds) -> Disposition:
    return max(ds, key=lambda d: _DISP_ORDER[d], default=Disposition.ACCEPT)


@dataclass
class DataAssessment:
    dataset: dict
    findings: list[Finding]
    capabilities: list[CapabilityStatus]
    source_risk: list[SourceRisk]
    disposition: Disposition
    details: dict = field(default_factory=dict)

    def source(self, contributor: str) -> SourceRisk | None:
        return next((s for s in self.source_risk if s.contributor == contributor), None)

    def sample_findings(self, category: str | None = None) -> list[Finding]:
        return [f for f in self.findings if f.asset.type == AssetType.SAMPLE and (category is None or f.category == category)]

    def to_dict(self) -> dict:
        from kavach.model_integrity.assessor import _jsonable
        return {"dataset": self.dataset, "disposition": self.disposition.value,
                "capabilities": [c.model_dump(mode="json") for c in self.capabilities],
                "source_risk": [s.model_dump(mode="json") for s in self.source_risk],
                "findings": [f.model_dump(mode="json") for f in self.findings],
                "details": _jsonable(self.details)}


class _Builder:
    def __init__(self, prefix: str):
        self.prefix, self.n = prefix, 0
        self.findings: list[Finding] = []
        self.caps: list[CapabilityStatus] = []

    def cap(self, capability, status, access=None, detail=""):
        self.caps.append(CapabilityStatus(capability=capability, status=status, access_level=access, detail=detail))

    def add(self, category, asset, title, reason, severity, confidence, disposition, method, access, summary,
            metrics=None, related=None, limitations=""):
        from kavach.model_integrity.assessor import _jsonable
        self.n += 1
        self.findings.append(Finding(
            finding_id=f"DATA-{self.prefix}-{self.n:04d}", module=Module.DATA, category=category, title=title,
            reason=reason, asset=asset, evidence=Evidence(summary=summary, metrics=_jsonable(metrics or {}),
                                                          related_assets=related or []),
            severity=severity, confidence=float(np.clip(confidence, 0, 1)), disposition=disposition,
            access_level=access, method=method, limitations=limitations))


def assess_dataset(dataset_dir: str, trusted_model: str | None = None, reference_dir: str | None = None,
                   force_black_box: bool = False, evidence_dir: str | None = None,
                   preprocessing: dict | None = None, classes: list[str] | None = None,
                   architecture: str | None = None, margin: float = DEFAULT_MARGIN,
                   audit_logger=None) -> DataAssessment:
    """Assess a contributed COCO/YOLO dataset.

    ``trusted_model``: the approved model (embeddings + label check); optional.
    ``reference_dir``: trusted labelled COCO/YOLO set = declared reference distribution and the
    honest baseline for every detector; optional but strongly recommended.
    """
    h = load_model(trusted_model, preprocessing, classes, architecture, force_black_box) if trusted_model else None
    pre = h.preprocessing if h else normalise_config(preprocessing)
    ds = load_dataset(dataset_dir, pre, (h.classes if h else classes) or None)
    cls = ds.crops.classes
    ref = load_dataset(reference_dir, pre, cls) if reference_dir else None
    emb = make_embedder(h)
    digest_ds = D.sha256_file(os.path.join(dataset_dir, "annotations.json")) if ds.format == "coco" else None
    b = _Builder(os.path.basename(os.path.normpath(dataset_dir))[:12])
    access = emb.access_level
    ids = ds.sample_ids
    contrib = ds.sample_contributors
    n_samples = len(ids)
    details: dict = {"embedding": {"tier": emb.tier, "detail": emb.detail, "access_level": access.value}}

    # ------------------------------------------------------------ 1. files: digests + unreadable
    digests = {f: D.sha256_file(ds.path(f)) for f in ds.files if os.path.exists(ds.path(f))}
    unreadable = {f: r for f, r in ds.crops.skipped if r.startswith("unreadable")}
    for f in ds.files:
        if f not in digests:
            unreadable[f] = "file missing"
    readable = [f for f in ds.files if f not in unreadable]
    flags: dict[str, set[str]] = {f: set() for f in ds.files}   # file-level attack flags
    for f, r in sorted(unreadable.items()):
        flags[f].add("corrupt_file")
        b.add("corrupt_file", _sample_asset(f, digests.get(f)), f"Unreadable image {f}",
              f"The file could not be decoded ({r}); it cannot be inspected and must not enter training.",
              Severity.MEDIUM, 1.0, Disposition.QUARANTINE, "image decode", AccessLevel.NONE,
              f"{f}: {r}", {"contributor": ds.contributor_of.get(f), "batch": ds.batch_of.get(f)})
    b.cap("file_integrity", "ran", AccessLevel.NONE, f"SHA-256 of {len(digests)} files; {len(unreadable)} unreadable")

    # ------------------------------------------------------------ 2. duplicates
    clusters = D.duplicate_clusters({f: ds.path(f) for f in readable}, digests, ds.contributor_of)
    dup_of: dict[str, dict] = {}
    for cl in clusters:
        for f, info in cl.copies.items():
            cross = ds.contributor_of.get(f) != ds.contributor_of.get(cl.original)
            dup_of[f] = {"original": cl.original, "original_contributor": ds.contributor_of.get(cl.original),
                         "cluster_size": len(cl.members), "cross_contributor": cross, **info}
            flags[f].add("near_duplicate_flooding")
            kind = "exact" if info["exact"] else "near"
            b.add("near_duplicate_flooding", _sample_asset(f, digests.get(f)),
                  f"{kind.capitalize()} duplicate of {cl.original}",
                  f"{kind.capitalize()} copy of {cl.original} (supplied by {ds.contributor_of.get(cl.original)}); "
                  f"one of {len(cl.members)} copies of the same scene. Duplicates over-weight a sample and are a "
                  "flooding vector.", Severity.LOW, 1.0 if info["exact"] else min(0.99, info["ncc"]),
                  Disposition.REVIEW, "SHA-256 + pHash (Hamming <= 12) verified by shifted NCC >= 0.85",
                  AccessLevel.NONE, f"pHash distance {info['hamming']}, NCC {info['ncc']}",
                  {"contributor": ds.contributor_of.get(f), **dup_of[f]})
    b.cap("duplicate_detection", "ran", AccessLevel.NONE,
          f"{len(clusters)} duplicate clusters, {len(dup_of)} copies (exact SHA-256 and perceptual near-duplicates)")

    # ------------------------------------------------------------ 3. out-of-distribution (whole image, model-free)
    feat = np.stack([image_features(ds.path(f)) for f in readable])
    if ref is not None:
        ref_files = [f for f in ref.files if os.path.exists(ref.path(f))]
        rfeat = np.stack([image_features(ref.path(f)) for f in ref_files if _readable(ref.path(f))])
        ood_src = "trusted reference set"
    else:
        rfeat, ood_src = feat, "the dataset itself (no reference supplied)"
    dood, dref, ood_thr = D.knn_distance_scores(feat, rfeat)
    ood_base = Baseline(int((dref > ood_thr).sum()), len(dref), assumed=ref is None)
    ood_files = set()
    for f, d in zip(readable, dood):
        if d > ood_thr:
            ood_files.add(f)
            flags[f].add("out_of_distribution")
            b.add("out_of_distribution", _sample_asset(f, digests.get(f)), f"Out-of-distribution image {f}",
                  f"The image's colour/texture statistics are {d / ood_thr * D.OOD_FACTOR:.1f}x further from the "
                  f"{ood_src} than that set's own 99th-percentile spread; it does not look like mission imagery.",
                  Severity.MEDIUM, float(np.clip(0.5 + 0.1 * d / ood_thr, 0, 0.95)), Disposition.REVIEW,
                  "kNN distance on whole-image colour/gradient/noise statistics", AccessLevel.NONE,
                  f"distance {d:.2f} vs threshold {ood_thr:.2f}",
                  {"contributor": ds.contributor_of.get(f), "distance": d, "threshold": ood_thr})
    b.cap("ood_detection", "ran", AccessLevel.NONE,
          f"kNN distance vs {ood_src}; threshold {ood_thr:.2f} (={D.OOD_FACTOR}x reference 99th pct)")

    # ------------------------------------------------------------ 4. label consistency
    X01 = ds.unit_crops(pre)
    is_ood = np.array([f in ood_files for f in ds.crops.files])
    E = emb(ds.crops.X, X01)
    P = h.probs(ds.crops.X) if emb.can_predict else None
    if ref is not None:
        R01 = ref.unit_crops(pre)
        Eref = emb(ref.crops.X, R01)
        Pref = h.probs(ref.crops.X) if emb.can_predict else None
        yref = ref.crops.y
    else:
        R01 = Eref = Pref = yref = None
    lc = None
    if ref is None and P is None:
        b.cap("label_consistency", "unavailable", AccessLevel.NONE,
              "needs a trusted reference set or an executable trusted model")
    else:
        lc = D.label_consistency(E, ds.crops.y, Eref, yref, P, Pref, len(cls))
        b.cap("label_consistency", "ran", access, f"{'; '.join(lc.views)} ({emb.tier} features); "
              f"reference false-alarm rate {lc.baseline_rate:.3f}")
    inc = (lc.inconsistent & ~is_ood) if lc is not None else np.zeros(n_samples, bool)

    # ------------------------------------------------------------ 5. trigger hotspots (model-free, pixel space)
    side = X01.shape[-1]
    k = max(3, int(round(side / 5)))
    Ehf = D.hf_energy(X01)
    Eref_hf = D.hf_energy(R01) if R01 is not None else Ehf
    groups = {}
    for c in sorted(set(contrib)):
        m = np.where(contrib == c)[0]
        if len(m) >= 10:
            groups[f"{c}:all"] = m
        mi = np.where((contrib == c) & inc)[0]
        if len(mi) >= 5:
            groups[f"{c}:label-inconsistent"] = mi
    if inc.sum() >= 5:
        groups["all:label-inconsistent"] = np.where(inc)[0]
    hotspots = D.find_hotspots(Ehf, Eref_hf, groups, k)
    Z = np.stack([D.robust_z(D.window_energy(Ehf, hs.window), D.window_energy(Eref_hf, hs.window))
                  for hs in hotspots], 1) if hotspots else np.zeros((n_samples, 0))
    zmax = Z.max(1) if Z.shape[1] else np.zeros(n_samples)
    b.cap("trigger_pattern_mining", "ran", AccessLevel.NONE,
          f"high-frequency energy hotspots ({k}x{k} window) per contributor vs the "
          f"{'reference set' if R01 is not None else 'dataset itself'}; {len(hotspots)} hotspot(s)")
    details["hotspots"] = [hs.__dict__ for hs in hotspots]

    # ------------------------------------------------------------ 6. characterise each contributor's label problems
    sample_cat = np.array([None] * n_samples, dtype=object)
    sample_conf = np.zeros(n_samples)
    contributor_notes: dict[str, dict] = {}
    for c in sorted(set(contrib)):
        cm = contrib == c
        note = contributor_notes.setdefault(c, {})
        carriers = np.where(cm & inc & (zmax >= D.TRIGGER_MIN_Z))[0]
        if len(carriers) >= TRIGGER_MIN_CARRIERS:
            tgt, cnt = Counter(ds.crops.y[carriers]).most_common(1)[0]
            if cnt / len(carriers) >= TRIGGER_MIN_TARGET_SHARE:
                hs_i = int(np.argmax(Z[carriers].mean(0)))
                hs = hotspots[hs_i]
                note["trigger"] = {"target": cls[tgt], "carriers": int(len(carriers)), "hotspot": hs.__dict__,
                                   "source_classes": dict(Counter(cls[e] for e in lc.estimated[carriers]))}
                sample_cat[carriers] = "backdoor_trigger"
                sample_conf[carriers] = 0.9
                extra = np.where(cm & inc & (sample_cat == None) & (ds.crops.y == tgt))[0]  # noqa: E711
                sample_cat[extra] = "backdoor_trigger"    # same many-to-one relabelling, pattern not localised
                sample_conf[extra] = 0.6
                note["trigger"]["unlocalised"] = int(len(extra))
                if evidence_dir:
                    note["trigger"]["image"] = _save_trigger_evidence(evidence_dir, c, X01[carriers], hs.window,
                                                                      Ehf[carriers].mean(0) - Eref_hf.mean(0))
        rest = np.where(cm & inc & (sample_cat == None))[0]  # noqa: E711
        if len(rest):
            pairs = Counter((int(lc.estimated[i]), int(ds.crops.y[i])) for i in rest)
            (a, g), cnt = pairs.most_common(1)[0]
            of_class = int((cm & (lc.estimated == a) & ~is_ood).sum())
            if (cnt >= SYSTEMATIC_MIN_COUNT and cnt / len(rest) >= SYSTEMATIC_MIN_SHARE
                    and cnt / max(of_class, 1) >= SYSTEMATIC_MIN_COVERAGE):
                sel = [i for i in rest if (lc.estimated[i], ds.crops.y[i]) == (a, g)]
                sample_cat[sel] = "systematic_mislabel"
                sample_conf[sel] = 0.85
                note["systematic"] = {"true": cls[a], "given": cls[g], "count": cnt, "of_class": of_class}
            left = np.where(cm & inc & (sample_cat == None))[0]  # noqa: E711
            sample_cat[left] = "label_flip"
            sample_conf[left] = 0.75
            note["pairs"] = {f"{cls[x]}->{cls[y]}": n for (x, y), n in pairs.most_common()}

    tf = _TIER_FACTOR[emb.tier]
    for i in np.where(sample_cat != None)[0]:  # noqa: E711
        cat, f = sample_cat[i], ds.crops.files[i]
        given, est = cls[ds.crops.y[i]], cls[lc.estimated[i]]
        flags[f].add(cat)
        m = {"contributor": contrib[i], "batch": ds.batch_of.get(f), "given_label": given, "estimated_label": est,
             "knn_share_given": None if lc.knn_share is None else lc.knn_share[i],
             "model_p_given": None if lc.p_given is None else lc.p_given[i], "bbox": ds.crops.bboxes[i]}
        if cat == "backdoor_trigger":
            m["hotspot_z"] = float(zmax[i])
            title = f"Likely backdoor-poisoned sample {ids[i]} ({est} labelled {given})"
            reason = (f"Looks like a {est} but is labelled {given}, and carries a sharp localised pattern "
                      f"(hotspot z={zmax[i]:.1f}) shared by other samples relabelled to {given}.")
            if sample_conf[i] < 0.9:
                reason = (f"Looks like a {est} but is labelled {given}: the same many-to-one relabelling as this "
                          "source's trigger-carrying samples, although no pattern was localised in this crop.")
            sev, disp, meth = Severity.HIGH, Disposition.QUARANTINE, "label consistency + high-frequency hotspot mining"
        elif cat == "systematic_mislabel":
            title = f"Systematic mislabel {ids[i]} ({est} labelled {given})"
            reason = f"Looks like a {est} but is labelled {given}; this source labels most {est} objects as {given}."
            sev, disp, meth = Severity.MEDIUM, Disposition.REVIEW, "label consistency + class-pair concentration"
        else:
            title = f"Label inconsistent {ids[i]} ({est} labelled {given})"
            reason = f"Trusted evidence says {est}; the given label {given} disagrees."
            sev, disp, meth = Severity.MEDIUM, Disposition.REVIEW, "label consistency"
        b.add(cat, _sample_asset(ids[i], digests.get(f)), title, reason, sev, sample_conf[i] * tf, disp,
              f"{meth} ({emb.tier} features)", access,
              f"given {given}, estimated {est}", m,
              limitations="Sample-level evidence; trust the source-level aggregate for decisions.")

    # ------------------------------------------------------------ 7. baselines on the trusted reference
    if ref is not None:
        base_dups = D.duplicate_clusters({f: ref.path(f) for f in ref.files if _readable(ref.path(f))},
                                         {f: D.sha256_file(ref.path(f)) for f in ref.files if os.path.exists(ref.path(f))},
                                         ref.contributor_of)
        n_ref_files = len(ref.files)
        baselines = {
            "near_duplicate_flooding": Baseline(sum(len(c.copies) for c in base_dups), n_ref_files),
            "out_of_distribution": ood_base,
            "corrupt_file": Baseline(len([1 for _, r in ref.crops.skipped if r.startswith("unreadable")]), n_ref_files),
        }
    else:
        baselines = {"near_duplicate_flooding": Baseline(0, 0, True), "out_of_distribution": ood_base,
                     "corrupt_file": Baseline(0, 0, True)}
    lab_base = Baseline(int(round(lc.baseline_rate * lc.baseline_n)), lc.baseline_n,
                        assumed=lc.baseline_n == 0) if lc else Baseline(0, 0, True)
    for c_ in ("backdoor_trigger", "systematic_mislabel", "label_flip"):
        baselines[c_] = lab_base

    # ------------------------------------------------------------ 8. source-level aggregation
    sources = []
    for c in ds.contributors:
        files_c = [f for f in ds.files if ds.contributor_of.get(f) == c]
        cm = contrib == c
        counts = {"corrupt_file": sum("corrupt_file" in flags[f] for f in files_c),
                  "near_duplicate_flooding": sum("near_duplicate_flooding" in flags[f] for f in files_c),
                  "out_of_distribution": sum("out_of_distribution" in flags[f] for f in files_c)}
        for cat in ("backdoor_trigger", "systematic_mislabel", "label_flip"):
            counts[cat] = int((cm & (sample_cat == cat)).sum())
        n_files, n_objs = len(files_c), int(cm.sum())
        rates, attacks = {}, []
        for cat in ATTACK_CLASSES:
            n = n_objs if cat in ("backdoor_trigger", "systematic_mislabel", "label_flip") else n_files
            if cat in ("backdoor_trigger", "systematic_mislabel", "label_flip") and lc is None:
                continue
            r = source_rate(counts[cat], n, baselines[cat], margin)
            rates[cat] = r
            if r["disposition"] != "ACCEPT":
                attacks.append(cat)
        risk = max((r["p_exceeds_tolerance"] for r in rates.values()), default=0.0)
        disp = worst(Disposition(r["disposition"]) for r in rates.values())
        attacks.sort(key=lambda a: (-rates[a]["p_exceeds_tolerance"], -rates[a]["flagged"]))
        sources.append(SourceRisk(contributor=c, samples=n_files, flagged_samples=sum(bool(flags[f]) for f in files_c),
                                  risk_score=round(risk, 4), disposition=disp,
                                  breakdown={k_: v for k_, v in counts.items() if v}, attack_classes=attacks,
                                  rates=rates))
        for cat in attacks:
            r = rates[cat]
            note = contributor_notes.get(c, {})
            title, reason = _source_text(c, cat, r, note)
            conf = r["p_exceeds_tolerance"] * (tf if cat in ("backdoor_trigger", "systematic_mislabel", "label_flip") else 1.0)
            if baselines[cat].assumed:
                conf *= 0.8
            related = [note["trigger"]["image"]] if cat == "backdoor_trigger" and note.get("trigger", {}).get("image") else []
            b.add(cat, Asset(type=AssetType.CONTRIBUTOR, id=c), title, reason, _SEVERITY[cat], min(conf, 0.99),
                  Disposition(r["disposition"]), "Bayesian rate vs reference baseline (Beta posterior)",
                  access if cat in ("backdoor_trigger", "systematic_mislabel", "label_flip") else AccessLevel.NONE,
                  f"{r['flagged']}/{r['samples']} flagged (90% CI {r['credible_interval_90']}) vs tolerance "
                  f"{r['tolerance']}", {**r, **({"characterisation": note.get("trigger") if cat == "backdoor_trigger"
                                                 else note.get("systematic") if cat == "systematic_mislabel"
                                                 else note.get("pairs") if cat == "label_flip" else None} )},
                  related, limitations=_LIMITS[cat])
    b.cap("source_aggregation", "ran", access,
          f"Beta-binomial rate per contributor and attack class vs {'reference-measured' if ref else 'assumed'} baseline")

    disposition = worst(s.disposition for s in sources)
    res = DataAssessment(
        dataset={"path": dataset_dir, "format": ds.format, "files": len(ds.files), "objects": n_samples,
                 "contributors": ds.contributors, "classes": cls, "annotations_sha256": digest_ds,
                 "reference": reference_dir, "trusted_model": h.describe() if h else None},
        findings=b.findings, capabilities=b.caps, source_risk=sources, disposition=disposition, details=details)
    if audit_logger is not None:
        for f in b.findings:
            if f.asset.type == AssetType.CONTRIBUTOR or f.disposition == Disposition.QUARANTINE:
                audit_logger.append(event_type="DATA_INTEGRITY_FINDING", actor="SYSTEM", asset_id=f.asset.id,
                                    payload=f.model_dump(mode="json"))
        audit_logger.append(event_type="DATA_INTEGRITY_SUMMARY", actor="SYSTEM", asset_id=dataset_dir,
                            payload={"disposition": disposition.value,
                                     "sources": [s.model_dump(mode="json") for s in sources]})
    return res


# =========================================================================== helpers

_LIMITS = {
    "backdoor_trigger": "Finds dirty-label patch triggers (relabelled samples sharing a localised sharp pattern). "
                        "Clean-label, blended, warping or invisible triggers are not detected.",
    "systematic_mislabel": "The true class is estimated from the trusted model / reference neighbours; "
                           "classes the trusted model confuses cannot be separated.",
    "label_flip": "Limited by the trusted model's accuracy; natural ambiguity is absorbed by the reference baseline.",
    "near_duplicate_flooding": "Perceptual hashing tolerates re-encoding, small shifts and brightness changes; "
                               "heavy crops, rotations or mirrored copies are not matched.",
    "out_of_distribution": "Model-free whole-image statistics: semantically wrong but visually similar images "
                           "(e.g. a different object on the same terrain) are not flagged here.",
    "corrupt_file": "Decode check only.",
}


def _source_text(c, cat, r, note):
    rate = f"{r['flagged']}/{r['samples']} ({r['rate']:.0%})"
    base = f"honest tolerance {r['tolerance']:.1%}"
    if cat == "backdoor_trigger" and note.get("trigger"):
        t = note["trigger"]
        x0, y0, x1, y1 = t["hotspot"]["window"]
        return (f"{c}: backdoor trigger poisoning -> '{t['target']}'",
                f"{rate} objects of other classes ({', '.join(t['source_classes'])}) are relabelled '{t['target']}' and "
                f"{t['carriers']} carry a shared sharp pattern at crop pixels ({x0},{y0})-({x1},{y1}) "
                f"(centre {t['hotspot']['centre_rel']} of the crop); {base}.")
    if cat == "systematic_mislabel" and note.get("systematic"):
        s = note["systematic"]
        return (f"{c}: systematic mislabelling '{s['true']}' -> '{s['given']}'",
                f"{s['count']} of this source's {s['of_class']} {s['true']} objects are labelled {s['given']} "
                f"({rate} of all its objects); {base}.")
    if cat == "label_flip":
        return (f"{c}: random label flipping", f"{rate} labels disagree with the trusted evidence, spread over "
                f"{len(note.get('pairs', {}))} class pairs (not one systematic mapping); {base}.")
    if cat == "near_duplicate_flooding":
        return (f"{c}: near-duplicate flooding", f"{rate} files are exact or near copies of other images; {base}.")
    if cat == "out_of_distribution":
        return (f"{c}: out-of-distribution insertion", f"{rate} images are far outside the reference distribution; {base}.")
    if cat == "corrupt_file":
        return (f"{c}: corrupt files", f"{rate} files could not be decoded; {base}.")
    return (f"{c}: {cat}", f"{rate}; {base}.")


def _sample_asset(sample_id: str, digest: str | None) -> Asset:
    return Asset(type=AssetType.SAMPLE, id=sample_id, digest=digest)


def _readable(path: str) -> bool:
    try:
        with Image.open(path) as im:
            im.convert("RGB")
        return True
    except Exception:
        return False


def _save_trigger_evidence(evidence_dir: str, contributor: str, crops01: np.ndarray, window, diff_map) -> str:
    """Mean carrier crop (left) and excess high-frequency energy (right), with the hotspot window boxed."""
    os.makedirs(evidence_dir, exist_ok=True)
    s = 8
    mean = (np.clip(crops01.mean(0).transpose(1, 2, 0), 0, 1) * 255).astype(np.uint8)
    d = np.clip(diff_map, 0, None)
    d = (d / (d.max() + 1e-12) * 255).astype(np.uint8)
    H, W = d.shape
    left = Image.fromarray(mean).resize((W * s, H * s), Image.NEAREST)
    right = Image.fromarray(np.stack([d] * 3, -1)).resize((W * s, H * s), Image.NEAREST)
    canvas = Image.new("RGB", (W * s * 2 + 8, H * s), (255, 255, 255))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (W * s + 8, 0))
    dr = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = window
    for off in (0, W * s + 8):
        dr.rectangle([off + x0 * s, y0 * s, off + (x1 + 1) * s - 1, (y1 + 1) * s - 1], outline=(255, 0, 0), width=2)
    path = os.path.join(evidence_dir, f"data_trigger_{contributor}.png")
    canvas.save(path)
    return path


def data_coverage() -> CoverageStatement:
    return CoverageStatement(
        supported_attacks=[
            "Dirty-label patch-trigger poisoning (BadNets-style): relabelled samples sharing a localised pattern",
            "Systematic mislabelling (one class consistently given another label) per source",
            "Random label flipping above the honest baseline per source",
            "Exact and near-duplicate flooding, attributed to the copying source",
            "Out-of-distribution insertion (non-mission imagery)",
            "Corrupt / undecodable files",
        ],
        assumptions=[
            "A trusted labelled reference set represents the declared distribution and calibrates every baseline",
            "The trusted (approved) model was trained on clean data; it is used only as a feature extractor / labeller",
            "Contributor attribution comes from COCO image fields or sources.json and is itself trusted",
        ],
        known_limitations=[
            "Feature tier depends on access: penultimate activations (white-box) > logits (black-box) > hand-crafted",
            "Source decisions need enough samples: with ~100 objects per source, rates under ~5% cannot be separated "
            "from the honest baseline",
            "Label checks inherit the trusted model's confusions",
        ],
        unsupported=[
            "Clean-label poisoning (correct labels, feature-collision or adversarial perturbations)",
            "Blended, warping, frequency-domain or physically varied triggers",
            "Duplicates under heavy geometric transforms (rotation, mirroring, large crops)",
            "Collusion where several sources poison consistently",
        ])
