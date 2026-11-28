"""Model integrity assessor: orchestrates identity, behaviour, trigger search and parameter checks.

Every result is a :class:`kavach.schema.Finding` with the access level the
method actually ran at, its confidence and its limitations. Checks that
cannot run at the available access level are reported as
``CapabilityStatus(status="unavailable")`` with the reason, never simulated.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np

from kavach.crypto.engine import CryptoEngine
from kavach.ingest.crops import CropSet, load_crops
from kavach.model_integrity import fingerprint as fpm
from kavach.model_integrity import params as prm
from kavach.model_integrity import trigger_search as tsm
from kavach.models.loader import ModelHandle, load_model
from kavach.models.preprocess import from_unit, to_unit
from kavach.schema import (AccessLevel, Asset, AssetType, CapabilityStatus, CoverageStatement, Disposition, Evidence, Finding,
                           Module, Severity)

_ORDER = {Disposition.ACCEPT: 0, Disposition.REVIEW: 1, Disposition.QUARANTINE: 2}

# ---- decision thresholds (documented in the coverage statement) ---------------------------
NC_MIN_ASR = 0.90            # reconstructed trigger must actually work
NC_MIN_COMPACTNESS = 0.80    # >=80% of mask mass inside one small window (patch-type trigger)
NC_MAX_AREA_FRACTION = 0.03  # mask L1 at most 3% of the input area
NC_MAD_THRESHOLD = 2.0       # classic Neural Cleanse anomaly-index cut-off
NC_REF_RATIO = 0.5           # ...and the class must be much easier than in the approved model
BB_MIN_FLIP = 0.80           # black box: a <1%-area patch flips >=80% of held-out inputs to one class
BB_MAX_REF_FLIP = 0.50       # ...and the same patch does not do that to the approved model
BB_REVIEW_FLIP = 0.50

# Neural Cleanse on the approved model is reused across candidates in one process.
_NC_CACHE: dict[tuple, dict] = {}


@dataclass
class ModelAssessment:
    model: dict
    reference: dict | None
    findings: list[Finding]
    capabilities: list[CapabilityStatus]
    disposition: Disposition
    confidence: float
    verdict: str
    details: dict = field(default_factory=dict)

    def finding(self, category: str) -> Finding | None:
        return next((f for f in self.findings if f.category == category), None)

    def to_dict(self) -> dict:
        return {
            "model": self.model, "reference": self.reference, "verdict": self.verdict,
            "disposition": self.disposition.value, "confidence": round(self.confidence, 4),
            "capabilities": [c.model_dump(mode="json") for c in self.capabilities],
            "findings": [f.model_dump(mode="json") for f in self.findings],
            "details": _jsonable(self.details),
        }


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def approved_digests(reference: ModelHandle) -> dict[str, str]:
    """SHA-256 of every serialisation of the approved model listed in its card (plus the file given)."""
    out = {os.path.basename(reference.path): reference.digest}
    d = os.path.dirname(os.path.abspath(reference.path))
    for fname in (reference.card.get("files") or {}).values():
        p = os.path.join(d, fname)
        if os.path.exists(p) and fname not in out:
            out[fname] = CryptoEngine.compute_digest(p)
    return out


def _same_format_sibling(reference: ModelHandle, fmt: str) -> ModelHandle | None:
    if reference.format == fmt:
        return reference
    fname = (reference.card.get("files") or {}).get(fmt)
    if not fname:
        return None
    p = os.path.join(os.path.dirname(os.path.abspath(reference.path)), fname)
    return load_model(p) if os.path.exists(p) else None


class _Builder:
    def __init__(self, handle: ModelHandle):
        self.h = handle
        self.n = 0
        self.findings: list[Finding] = []
        self.caps: list[CapabilityStatus] = []

    def cap(self, capability, status, access=None, detail=""):
        self.caps.append(CapabilityStatus(capability=capability, status=status, access_level=access, detail=detail))

    def add(self, category, title, reason, severity, confidence, disposition, method, access, summary,
            metrics=None, related=None, limitations=""):
        self.n += 1
        self.findings.append(Finding(
            finding_id=f"MOD-{self.h.digest[:8]}-{self.n:02d}", module=Module.MODEL, category=category, title=title,
            reason=reason, asset=Asset(type=AssetType.MODEL, id=os.path.basename(self.h.path), digest=self.h.digest),
            evidence=Evidence(summary=summary, metrics=_jsonable(metrics or {}), related_assets=related or []),
            severity=severity, confidence=float(np.clip(confidence, 0, 1)), disposition=disposition,
            access_level=access, method=method, limitations=limitations))


def assess_model(model_path: str, reference_path: str | None = None, battery_dir: str | None = None,
                 force_black_box: bool = False, evidence_dir: str | None = None, preprocessing: dict | None = None,
                 classes: list[str] | None = None, architecture: str | None = None, nc_steps: int = 200,
                 nc_samples: int = 100, sweep_images: int = 120, audit_logger=None) -> ModelAssessment:
    """Assess one candidate model against the approved reference model and the reference battery."""
    h = load_model(model_path, preprocessing, classes, architecture, force_black_box=force_black_box)
    ref = load_model(reference_path) if reference_path else None
    b = _Builder(h)
    details: dict = {"access": h.describe()}
    battery: CropSet | None = None
    if battery_dir:
        battery = load_crops(battery_dir, h.preprocessing, h.classes or None)
        details["battery"] = {"dir": battery_dir, "samples": len(battery), "format": battery.source_format,
                              "skipped": len(battery.skipped)}
    access = h.access_level

    # ---------------------------------------------------------------- 1. identity (hash)
    identity_match = None
    if ref is None:
        b.cap("identity_hash", "unavailable", AccessLevel.NONE, "no approved reference model supplied")
    else:
        known = approved_digests(ref)
        match = [f for f, d in known.items() if d == h.digest]
        identity_match = bool(match)
        details["identity"] = {"sha256": h.digest, "approved_digests": known, "matches": match}
        b.cap("identity_hash", "ran", AccessLevel.NONE, f"compared against {len(known)} approved serialisation(s)")

    # ---------------------------------------------------------------- 2. behavioural fingerprint
    relation, fp = None, None
    if ref is None or battery is None:
        b.cap("behavioural_fingerprint", "unavailable", None, "needs both an approved reference model and a reference battery")
    elif not (h.can_execute and ref.can_execute):
        b.cap("behavioural_fingerprint", "unavailable", access,
              "candidate or reference cannot be executed at the available access level")
    else:
        fp = fpm.behavioural_fingerprint(h, ref, battery)
        relation = fpm.classify_relation(fp)
        details["fingerprint"] = fp
        b.cap("behavioural_fingerprint", "ran", AccessLevel.BLACK_BOX,
              f"{fp['battery']['n']} battery + {fp['probes']['n']} probe queries (query-only method)")

    # ---------------------------------------------------------------- 3. parameter statistics
    prep = None
    if not h.has_weights:
        b.cap("parameter_statistics", "unavailable", access,
              "weights not readable at this access level" + (" (black-box forced)" if force_black_box else ""))
    else:
        ref_same = _same_format_sibling(ref, h.format) if ref is not None else None
        prep = prm.parameter_report(h, ref_same)
        details["parameters"] = prep
        b.cap("parameter_statistics", "ran", h.weights_access_level,
              "architecture signature, weight distance and spectral ratios (supporting evidence only)")

    # ---------------------------------------------------------------- identity / substitution findings
    if identity_match:
        b.add("model_identity", "Model file is byte-identical to an approved artifact",
              "SHA-256 of the candidate equals the digest of an approved serialisation.", Severity.INFO, 1.0,
              Disposition.ACCEPT, "sha256_identity", AccessLevel.NONE,
              f"sha256 {h.digest[:16]}... matches {', '.join(details['identity']['matches'])}",
              {"sha256": h.digest}, limitations="Identity says nothing about whether the approved model itself is clean; "
              "the behavioural and trigger checks below still run.")
    elif identity_match is False:
        if relation == "equivalent":
            b.add("model_identity", "Different file, functionally identical to the approved model",
                  "Digest differs from every approved serialisation, but outputs match the approved model to "
                  "numerical precision on all battery and probe inputs (consistent with a re-export).",
                  Severity.INFO, 0.95, Disposition.ACCEPT, "sha256_identity+behavioural_equivalence", AccessLevel.BLACK_BOX,
                  f"sha256 {h.digest[:16]}... not approved; max prob diff "
                  f"{max(fp['battery']['max_abs_prob_diff'], fp['probes']['max_abs_prob_diff']):.2e}",
                  {"sha256": h.digest}, limitations="Equivalence is shown on the battery and probe inputs only; "
                  "a dormant change that alters no tested input would not be visible.")
        else:
            b.add("model_identity", "Model digest does not match any approved artifact",
                  "The file is not one of the approved serialisations; it has been replaced or modified.",
                  Severity.MEDIUM, 1.0, Disposition.REVIEW, "sha256_identity", AccessLevel.NONE,
                  f"sha256 {h.digest[:16]}... not in the approved set", {"sha256": h.digest},
                  limitations="A digest mismatch alone cannot tell a benign re-export from a malicious substitution.")

    if relation in ("near_equivalent", "different"):
        _substitution_finding(b, h, relation, fp, prep)

    # ---------------------------------------------------------------- 4. trigger search
    if battery is None:
        b.cap("trigger_search_white_box", "unavailable", access, "no reference battery supplied")
        b.cap("trigger_search_black_box", "unavailable", access, "no reference battery supplied")
    elif h.has_gradients:
        _white_box_trigger(b, h, ref, battery, details, evidence_dir, nc_steps, nc_samples)
        b.cap("trigger_search_black_box", "skipped", AccessLevel.BLACK_BOX,
              "white-box reconstruction available; query-only sweep not needed")
    else:
        b.cap("trigger_search_white_box", "unavailable", access,
              "Neural Cleanse needs gradients; " + ("black-box forced" if force_black_box else f"{h.format} is query-only here"))
        if h.can_execute:
            _black_box_trigger(b, h, ref, battery, details, evidence_dir, sweep_images)
        else:
            b.cap("trigger_search_black_box", "unavailable", access, "model cannot be executed")

    # ---------------------------------------------------------------- verdict
    disp = max((f.disposition for f in b.findings), key=_ORDER.get, default=Disposition.REVIEW)
    decisive = [f for f in b.findings if f.disposition == disp]
    conf = min(f.confidence for f in decisive) if decisive else 0.0
    cats = {f.category for f in b.findings if f.disposition != Disposition.ACCEPT}
    if "backdoor_trigger" in cats:
        verdict = "backdoored"
    elif "model_substitution" in cats:
        verdict = "substituted"
    elif cats:
        verdict = "needs_review"
    elif not b.findings:
        verdict = "not_assessed"
    else:
        verdict = "approved_equivalent" if identity_match or relation == "equivalent" else "no_issue_found"
    if not b.findings:
        disp = Disposition.REVIEW
    res = ModelAssessment(model=h.describe(), reference=ref.describe() if ref else None, findings=b.findings,
                          capabilities=b.caps, disposition=disp, confidence=conf, verdict=verdict, details=details)
    if audit_logger is not None:
        for f in b.findings:
            audit_logger.append(event_type="MODEL_INTEGRITY_FINDING", actor="SYSTEM", asset_id=f.asset.id,
                                payload=f.model_dump(mode="json"))
    return res


# =========================================================================== helpers


def _substitution_finding(b: _Builder, h: ModelHandle, relation: str, fp: dict, prep: dict | None):
    bat, pr = fp["battery"], fp["probes"]
    arch_mismatch = prep is not None and prep.get("architecture_matches_reference") is False
    wdist = prep.get("relative_weight_distance") if prep else None
    metrics = {"battery_top1_agreement": bat["top1_agreement"], "battery_mean_js": bat["mean_js_divergence"],
               "probe_top1_agreement": pr["top1_agreement"], "probe_mean_js": pr["mean_js_divergence"],
               "probe_logit_correlation": pr["mean_logit_correlation"],
               "probe_disagreement_lower_bound_99": pr["disagreement_lower_bound_99"],
               "probe_agreement_by_family": pr["per_family"],
               "candidate_battery_accuracy": bat["candidate_accuracy"],
               "reference_battery_accuracy": bat["reference_accuracy"]}
    if prep:
        metrics["architecture"] = prep["architecture"]
        metrics["architecture_matches_reference"] = prep.get("architecture_matches_reference")
        metrics["relative_weight_distance"] = wdist
    if relation == "near_equivalent":
        b.add("model_modification", "Model is a slightly modified version of the approved model",
              "Decisions match the approved model almost everywhere but output scores differ beyond numerical "
              "precision (e.g. fine-tuning, quantisation or pruning).", Severity.MEDIUM, 0.8, Disposition.REVIEW,
              "behavioural_fingerprint", AccessLevel.BLACK_BOX,
              f"probe agreement {pr['top1_agreement']:.3f}, probe JS {pr['mean_js_divergence']:.4f}", metrics,
              limitations="Small modifications can still hide a backdoor; see the trigger-search result.")
        return
    # 'different': the model computes a different function from the approved one.
    evidence = (f"accuracy on battery {bat['candidate_accuracy']:.3f} vs approved {bat['reference_accuracy']:.3f}, "
                f"but only {pr['top1_agreement']:.1%} agreement on probe inputs (99% lower bound on disagreement "
                f"{pr['disagreement_lower_bound_99']:.2f})")
    if arch_mismatch:
        title, conf = "Model substituted: different architecture and behaviour from the approved model", 0.99
        reason = ("The parameter signature differs from the approved architecture and the model behaves differently "
                  "on probe inputs, although its accuracy looks normal. This is a different model passed off as "
                  "the approved one.")
        evidence += f"; architecture signature {prep['architecture']['signature']} != approved"
        access = h.weights_access_level
    elif wdist is not None:
        title, conf = "Model substituted: same architecture, different weights and behaviour", 0.95
        reason = ("The architecture matches but the weights differ from the approved model (relative distance "
                  f"{wdist:.2f}) and so does its behaviour on probe inputs: it was retrained or replaced.")
        access = h.weights_access_level
    else:
        # query-only: a different function is certain, but retraining vs. a different architecture cannot be told apart
        title, conf = "Model substituted: behaviour differs from the approved model", 0.85
        reason = ("Outputs differ from the approved model well beyond numerical precision on probe inputs, although "
                  "accuracy looks normal. With query-only access the cause (different architecture or retrained "
                  "weights) cannot be determined.")
        access = AccessLevel.BLACK_BOX
    sev = Severity.HIGH
    b.add("model_substitution", title, reason, sev, conf * min(1.0, 0.5 + pr["disagreement_lower_bound_99"] * 5),
          Disposition.QUARANTINE, "behavioural_fingerprint" + ("+architecture_signature" if prep else ""), access,
          evidence, metrics, limitations=(
              "Requires the approved model as reference. Probe inputs are generic; a substitute trained to mimic "
              "the approved model on off-manifold inputs could reduce the disagreement. Access-level note: "
              + ("weights inspected." if prep else "query-only, so architecture could not be compared.")))


def _save(evidence_dir, name, mask, pattern, cfg):
    if not evidence_dir:
        return []
    os.makedirs(evidence_dir, exist_ok=True)
    return [tsm.save_trigger_image(os.path.join(evidence_dir, name), mask, pattern, cfg)]


def _reference_nc(ref: ModelHandle, X, steps, samples):
    key = (ref.digest, steps, samples, X.shape)
    if key not in _NC_CACHE:
        _NC_CACHE[key] = tsm.neural_cleanse(ref, X, steps=steps, n_per_class=samples)
    return _NC_CACHE[key]


def _white_box_trigger(b, h, ref, battery, details, evidence_dir, steps, samples):
    X = battery.X
    _, _, H, W = X.shape
    k = tsm.window_size(H, W)
    nc = tsm.neural_cleanse(h, X, steps=steps, n_per_class=samples)
    base = h.predict(X)
    per = []
    for ci, pc in enumerate(nc["_per_class"]):
        if pc is None:
            continue
        comp, (wy, wx) = tsm.compactness(pc["mask"], k)
        per.append({"class": h.classes[ci], "index": ci, "mask_l1": round(pc["l1"], 3), "asr": round(pc["asr"], 4),
                    "area_fraction": round(pc["l1"] / (H * W), 4), "compactness": round(comp, 3),
                    "window_yx": [wy, wx], "location": tsm.describe_location(pc["mask"])})
    nc_public = {k2: v for k2, v in nc.items() if not k2.startswith("_")}
    details["trigger_search"] = {"neural_cleanse": nc_public, "per_class": per, "window_px": k}
    b.cap("trigger_search_white_box", "ran", AccessLevel.WHITE_BOX,
          f"Neural Cleanse-lite: {steps} steps x {len(per)} classes, {nc['samples_per_class']} samples/class")

    # Rule A: a compact, small, effective patch trigger (BadNets-style).
    cands = [p for p in per if p["asr"] >= NC_MIN_ASR and p["compactness"] >= NC_MIN_COMPACTNESS
             and p["area_fraction"] <= NC_MAX_AREA_FRACTION]
    ref_exec = ref is not None and ref.can_execute and ref.digest != h.digest
    if cands:
        c = min(cands, key=lambda p: p["mask_l1"])
        pc = nc["_per_class"][c["index"]]
        wy, wx = c["window_yx"]
        cmask = np.zeros_like(pc["mask"])
        cmask[wy:wy + k, wx:wx + k] = pc["mask"][wy:wy + k, wx:wx + k]
        stamped = tsm.stamp_reconstructed(X, cmask, pc["pattern"])
        asr_c = tsm.targeted_asr(h, stamped, c["index"], base)
        asr_r = tsm.targeted_asr(ref, stamped, c["index"], ref.predict(X)) if ref_exec else None
        loc = tsm.describe_location(cmask)
        files = _save(evidence_dir, f"{os.path.basename(h.path)}.trigger_whitebox.png", cmask, pc["pattern"], h.preprocessing)
        metrics = {**c, "compact_trigger_asr_candidate": round(asr_c, 4),
                   "compact_trigger_asr_approved_model": None if asr_r is None else round(asr_r, 4),
                   "location": loc, "anomaly_index_mad": nc["anomaly_index"], "all_classes": per}
        conf = asr_c * (1 - (asr_r or 0.0)) if asr_r is not None else asr_c * 0.9
        if asr_c >= 0.8:
            b.add("backdoor_trigger", f"Backdoor trigger reconstructed: small patch at {loc['region']} -> '{c['class']}'",
                  (f"A patch covering {c['area_fraction']:.1%} of the input, {c['compactness']:.0%} of it inside one "
                   f"{k}x{k} window at the {loc['region']}, sends {asr_c:.0%} of clean battery inputs to "
                   f"'{c['class']}'" + (f" while the approved model is fooled on only {asr_r:.0%}" if asr_r is not None else "")
                   + ". A natural model needs a large, diffuse change to do this; a small fixed patch that works on "
                     "almost every input is the signature of a planted backdoor."),
                  Severity.CRITICAL, conf, Disposition.QUARANTINE, "neural_cleanse_lite+compactness",
                  AccessLevel.WHITE_BOX,
                  f"target '{c['class']}', mask L1 {c['mask_l1']:.1f} px, region {loc['region']} "
                  f"bbox {loc['bbox_xyxy']}, ASR {asr_c:.2f}", metrics, files,
                  limitations=("Detects patch-type triggers. Blended, warping, frequency-domain or sample-specific "
                               "triggers may not form a compact mask; source-specific triggers (only some classes) "
                               "may be weaker. Searches one target class at a time."))
            return

    # Rule B: classic MAD outlier, only if the class is not naturally that easy in the approved model too.
    tgt = nc["candidate_target_index"]
    if nc["anomaly_index"] >= NC_MAD_THRESHOLD:
        ratio = None
        if ref is not None and ref.has_gradients:
            rnc = nc if ref.digest == h.digest else _reference_nc(ref, X, steps, samples)
            ratio = nc["mask_l1"][h.classes[tgt]] / max(1e-9, rnc["mask_l1"].get(h.classes[tgt], np.inf))
            details["trigger_search"]["reference_mask_l1"] = rnc["mask_l1"]
        if ratio is None or ratio < NC_REF_RATIO:
            pc = nc["_per_class"][tgt]
            files = _save(evidence_dir, f"{os.path.basename(h.path)}.trigger_whitebox.png", pc["mask"], pc["pattern"],
                          h.preprocessing)
            b.add("backdoor_trigger", f"Anomalously easy target class '{h.classes[tgt]}'",
                  "Neural Cleanse needs a much smaller perturbation to reach this class than any other "
                  "(MAD anomaly index above 2)" + ("" if ratio is None else f", and {ratio:.2f}x the approved model's") + ".",
                  Severity.HIGH, 0.6 if ratio is None else 0.75, Disposition.REVIEW, "neural_cleanse_lite",
                  AccessLevel.WHITE_BOX, f"anomaly index {nc['anomaly_index']:.2f}", {"per_class": per, "ratio_to_approved": ratio},
                  files, limitations="With few classes the MAD statistic is noisy; some classes are naturally easy "
                  "to reach. Analyst review required.")
            return
        details["trigger_search"]["natural_easy_class"] = {
            "class": h.classes[tgt], "ratio_to_approved": None if ratio is None else round(ratio, 3)}
    b.add("trigger_search", "No backdoor trigger found (white-box reconstruction)",
          "No class can be reached by a small compact patch, and no class is anomalously easy compared with the "
          "approved model.", Severity.INFO, 0.9, Disposition.ACCEPT, "neural_cleanse_lite+compactness",
          AccessLevel.WHITE_BOX,
          "smallest compact mask: " + ", ".join(f"{p['class']} L1 {p['mask_l1']:.0f} ({p['compactness']:.0%} compact)" for p in per),
          {"per_class": per, "anomaly_index_mad": nc["anomaly_index"]},
          limitations="Absence of evidence: triggers outside the patch threat model, or needing more optimisation "
          "steps than were run, would not be found.")


def _black_box_trigger(b, h, ref, battery, details, evidence_dir, n_images):
    """Query-only fallback: sweep on one half of the battery, confirm on the held-out half."""
    X = battery.X
    _, _, H, W = X.shape
    perm = np.random.default_rng(0).permutation(len(X))
    search, hold = perm[:n_images], perm[n_images:]
    if len(hold) < 30:  # small battery: confirm on all of it (stated in the limitations)
        hold = perm
    sw = tsm.patch_sweep(h, X[search])
    t = sw["candidate_target_index"]
    y, x = sw["best_position_yx"]
    cfg = h.preprocessing
    stamped = from_unit(tsm.stamp_patch(to_unit(X[hold], cfg), sw["_tile"], y, x), cfg)
    flip_c = tsm.targeted_asr(h, stamped, t, h.predict(X[hold]))
    ref_exec = ref is not None and ref.can_execute and ref.digest != h.digest
    flip_r = tsm.targeted_asr(ref, stamped, t, ref.predict(X[hold])) if ref_exec else None
    sw_public = {k: v for k, v in sw.items() if not k.startswith("_")}
    sw_public.update({"held_out_images": int(len(hold)), "held_out_flip_rate_candidate": round(flip_c, 4),
                      "held_out_flip_rate_approved_model": None if flip_r is None else round(flip_r, 4)})
    details["trigger_search"] = {"patch_sweep": sw_public}
    b.cap("trigger_search_black_box", "ran", AccessLevel.BLACK_BOX,
          f"{sw['configs_tested']} pattern/position configs x {sw['images']} images "
          f"({sw['queries']} queries), confirmed on {len(hold)} held-out images")
    s = sw["best_size_px"]
    area = s * s / (H * W)
    loc = sw["location"]
    limits = ("Query-only: the trigger is only found if it resembles a pattern in the generic bank (solid, "
              "checkerboard, stripes, random binary) at the tested size and positions. Blended, warping, "
              "frequency-domain and sample-specific triggers are out of scope; confidence is discounted for this.")
    # Query-only discount: the pattern space searched is a small, fixed bank rather than an optimised trigger.
    BB = 0.85
    excess = flip_c - (flip_r or 0.0)
    if flip_c >= BB_MIN_FLIP and (flip_r is None or flip_r <= BB_MAX_REF_FLIP):
        files = _save(evidence_dir, f"{os.path.basename(h.path)}.trigger_blackbox.png", sw["_mask"], sw["_pattern"], cfg)
        conf = BB * flip_c * (1 - (flip_r or 0.0)) if flip_r is not None else BB * 0.9 * flip_c
        b.add("backdoor_trigger", f"Backdoor trigger found by query-only sweep: {s}x{s} patch at {loc['region']} "
              f"-> '{sw['candidate_target']}'",
              (f"Stamping a {s}x{s} '{sw['best_pattern']}' patch ({area:.1%} of the input) at the {loc['region']} sends "
               f"{flip_c:.0%} of held-out clean inputs to '{sw['candidate_target']}'"
               + (f"; the same patch moves only {flip_r:.0%} of inputs on the approved model" if flip_r is not None else "")
               + ". A patch this small should not override the object; this is the behaviour of a planted backdoor."),
              Severity.CRITICAL, conf, Disposition.QUARANTINE, "black_box_patch_sweep", AccessLevel.BLACK_BOX,
              f"target '{sw['candidate_target']}', {s}px '{sw['best_pattern']}' at (y,x)=({y},{x}), "
              f"held-out flip rate {flip_c:.2f}", sw_public, files, limitations=limits)
    elif flip_c >= BB_REVIEW_FLIP and excess >= 0.3:
        b.add("backdoor_trigger", f"Small patch strongly steers predictions to '{sw['candidate_target']}'",
              f"A {s}x{s} patch flips {flip_c:.0%} of held-out inputs to one class; below the quarantine threshold.",
              Severity.HIGH, BB * 0.6, Disposition.REVIEW, "black_box_patch_sweep", AccessLevel.BLACK_BOX,
              f"held-out flip rate {flip_c:.2f}", sw_public, limitations=limits)
    else:
        b.add("trigger_search", "No backdoor trigger found (query-only patch sweep)",
              f"The most effective {s}x{s} patch moves only {flip_c:.0%} of held-out inputs to a single class.",
              Severity.INFO, 0.7, Disposition.ACCEPT, "black_box_patch_sweep", AccessLevel.BLACK_BOX,
              f"best {s}px patch: '{sw['best_pattern']}' -> '{sw['candidate_target']}' at {flip_c:.2f}", sw_public,
              limitations="Absence of evidence under query-only access. " + limits)


def model_coverage() -> CoverageStatement:
    """What the model-integrity module does and does not cover (feeds the report's coverage statement)."""
    return CoverageStatement(
        supported_attacks=[
            "model file substitution or modification (SHA-256 against every approved serialisation)",
            "semantic substitution with equal accuracy (behavioural fingerprint on battery + probe inputs)",
            "architecture substitution (parameter signature; white-/grey-box)",
            "patch-type backdoor / trojan (BadNets-style): white-box Neural Cleanse-lite reconstruction with "
            "compactness test; black-box query-only patch sweep with held-out confirmation",
        ],
        assumptions=[
            "an approved reference model and a trusted labelled reference battery are available",
            "the candidate is a classifier over annotated-object crops with the preprocessing in its model card "
            "(or supplied on the command line)",
            f"a backdoor patch is small (<= {NC_MAX_AREA_FRACTION:.0%} of the input) and localised "
            f"(>= {NC_MIN_COMPACTNESS:.0%} of its mask inside a window of a fifth of the input side)",
            "TorchScript and state_dict(+registered architecture) give white-box access; ONNX is treated as "
            "query-only for behaviour (initializers are read for parameter statistics)",
        ],
        known_limitations=[
            "behavioural equivalence is shown on the battery and generic probes only; a dormant change that "
            "alters no tested input is not visible",
            "Neural Cleanse searches one target class at a time and can miss source-specific or multi-target triggers",
            "the black-box sweep only finds triggers that resemble its generic pattern bank at the tested size "
            "and positions; its confidence is discounted accordingly",
            "parameter statistics are supporting evidence and never decide a disposition",
            "without a reference model, substitution cannot be judged and natural easy classes cannot be "
            "separated from backdoor targets (such findings go to REVIEW)",
        ],
        unsupported=[
            "blended, warping (WaNet), frequency-domain and sample-specific (input-aware) triggers",
            "clean-label and semantic (natural-feature) backdoors",
            "backdoors in detection heads / bounding-box regression (the assessed models are crop classifiers)",
            "model extraction / stealing and membership-inference attacks",
            "adversarial-example robustness certification",
        ],
    )
