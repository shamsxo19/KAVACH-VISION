"""``kavach assess``: run every configured module and produce one schema-valid ``AssuranceReport``.

Modules are optional; whatever is not configured is reported as a ``skipped`` capability. Every
module keeps its own dispositions (the risk engine only aggregates), every finding is written to
the signed audit chain, and the report records the audit-chain head and its own digest.
"""
from __future__ import annotations

import hashlib
import os
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone

from kavach.audit.trail import AuditLogger
from kavach.governance.coverage import merged_coverage
from kavach.governance.risk import combine, module_risk, worst
from kavach.provenance.records import sha256_obj
from kavach.schema import AssuranceReport, CapabilityStatus, Disposition, Finding


@dataclass
class AssessConfig:
    out_dir: str
    dataset: str | None = None               # contributed COCO / YOLO dataset
    reference: str | None = None             # trusted labelled set = reference battery = declared distribution
    trusted_model: str | None = None         # approved model used by the data module (defaults to approved_model)
    approved_model: str | None = None
    models: list[str] = field(default_factory=list)            # candidate models to vet
    black_box: bool = False
    field_batches: list[str] = field(default_factory=list)     # operational batches for the shift module
    logs: list[tuple[str, str | None]] = field(default_factory=list)   # (inference log, inputs dir)
    trusted_keys: list[str] = field(default_factory=list)
    reexecute: bool = False
    cross_log_replay: bool = True            # one nonce registry across all logs of the run
    nc_steps: int = 200


def _sha(path: str) -> str | None:
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dir_digest(path: str) -> dict:
    files = []
    for root, _, fs in os.walk(path):
        for f in sorted(fs):
            p = os.path.join(root, f)
            files.append((os.path.relpath(p, path).replace("\\", "/"), _sha(p)))
    files.sort()
    return {"path": path, "files": len(files), "tree_sha256": sha256_obj(files)}


def _asset(path):
    if path is None:
        return None
    return {"path": path, "sha256": _sha(path)} if os.path.isfile(path) else _dir_digest(path)


def _prefix(caps, module):
    return [CapabilityStatus(capability=f"{module}.{c.capability}", status=c.status, access_level=c.access_level,
                             detail=c.detail) for c in caps]


def _risk_of(disposition, findings: list[Finding]) -> float:
    d = Disposition(disposition)
    confs = [f.confidence for f in findings if f.disposition == d]
    return module_risk(d, max(confs) if confs else (0.9 if d == Disposition.ACCEPT else 0.5))


def run_assessment(cfg: AssessConfig, audit: AuditLogger | None = None, log=None) -> tuple[AssuranceReport, dict]:
    log = log or (lambda *a: print(*a, file=sys.stderr))
    os.makedirs(cfg.out_dir, exist_ok=True)
    evidence = os.path.join(cfg.out_dir, "evidence")
    audit = audit or AuditLogger(os.path.join(cfg.out_dir, "audit"))
    report_id = f"KV-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    trusted_model = cfg.trusted_model or cfg.approved_model
    inputs = {"dataset": _asset(cfg.dataset), "reference": _asset(cfg.reference),
              "approved_model": _asset(cfg.approved_model), "trusted_model": _asset(trusted_model),
              "candidate_models": [_asset(m) for m in cfg.models], "field_batches": [_asset(b) for b in cfg.field_batches],
              "inference_logs": [_asset(lg) for lg, _ in cfg.logs]}
    audit.append("ASSESSMENT_STARTED", "SYSTEM", report_id, {"inputs": inputs})

    findings: list[Finding] = []
    caps: list[CapabilityStatus] = []
    summaries: dict = {}
    raw: dict = {}
    source_risk = []
    risks = []

    # ------------------------------------------------------------------ 1. training data
    if cfg.dataset:
        from kavach.data_integrity import assess_dataset
        log(f"[assess] data integrity: {cfg.dataset}")
        r = assess_dataset(cfg.dataset, trusted_model, cfg.reference, force_black_box=cfg.black_box,
                           evidence_dir=evidence, audit_logger=audit)
        raw["data"] = r
        findings += r.findings
        caps += _prefix(r.capabilities, "data")
        source_risk = r.source_risk
        risk = _risk_of(r.disposition, r.findings)
        risks.append(risk)
        summaries["data_integrity"] = {
            "disposition": r.disposition.value, "risk": risk, "dataset": r.dataset["path"],
            "objects": r.dataset["objects"], "files": r.dataset["files"], "feature_tier": r.details["embedding"]["tier"],
            "sources": {s.contributor: {"disposition": s.disposition.value, "risk": s.risk_score,
                                        "attack_classes": s.attack_classes} for s in r.source_risk}}
    else:
        caps.append(CapabilityStatus(capability="data", status="skipped", detail="no dataset configured"))

    # ------------------------------------------------------------------ 2. models
    if cfg.models:
        from kavach.model_integrity import assess_model
        per = {}
        for m in cfg.models:
            log(f"[assess] model integrity: {os.path.basename(m)}")
            r = assess_model(m, cfg.approved_model, cfg.reference, force_black_box=cfg.black_box,
                             evidence_dir=evidence, nc_steps=cfg.nc_steps, audit_logger=audit)
            raw.setdefault("models", {})[m] = r
            findings += r.findings
            caps += _prefix(r.capabilities, f"model[{os.path.basename(m)}]")
            per[os.path.basename(m)] = {"verdict": r.verdict, "disposition": r.disposition.value,
                                        "confidence": round(r.confidence, 4), "access_level": r.model["access_level"]}
        disp = worst(v["disposition"] for v in per.values())
        risk = module_risk(disp, max(v["confidence"] for v in per.values() if v["disposition"] == disp.value))
        risks.append(risk)
        summaries["model_integrity"] = {"disposition": disp.value, "risk": risk, "approved_model": cfg.approved_model,
                                        "models": per}
    else:
        caps.append(CapabilityStatus(capability="model", status="skipped", detail="no candidate model configured"))

    # ------------------------------------------------------------------ 3. distribution shift
    if cfg.field_batches and cfg.reference:
        from kavach.distribution_shift import assess_shift
        per = {}
        for b in cfg.field_batches:
            log(f"[assess] distribution shift: {b}")
            r = assess_shift(cfg.reference, b, audit_logger=audit)
            raw.setdefault("shift", {})[b] = r
            findings += r.findings
            caps += _prefix(r.capabilities, f"shift[{r.batch['name']}]")
            per[r.batch["name"]] = {"verdict": r.verdict, "disposition": r.disposition.value,
                                    "p_value": r.shift_p_value, "conditions": r.condition_names,
                                    "affected_files": len(r.affected_files)}
        disp = worst(v["disposition"] for v in per.values())
        risk = _risk_of(disp, [f for x in raw["shift"].values() for f in x.findings])
        risks.append(risk)
        summaries["distribution_shift"] = {"disposition": disp.value, "risk": risk, "reference": cfg.reference,
                                           "batches": per}
    else:
        caps.append(CapabilityStatus(capability="shift", status="skipped",
                                     detail="needs a reference set and at least one operational batch"))

    # ------------------------------------------------------------------ 4. provenance
    if cfg.logs:
        from kavach.provenance import TrustedKeys
        from kavach.provenance.verify import verify_log
        trusted = TrustedKeys.from_paths(cfg.trusted_keys)
        registry: dict | None = {} if cfg.cross_log_replay else None
        per = {}
        for lg, inp in cfg.logs:
            log(f"[assess] provenance: {os.path.basename(lg)}")
            r = verify_log(lg, trusted, inputs_root=inp, approved_model=cfg.approved_model,
                           reexecute_model=cfg.approved_model if cfg.reexecute else None, registry=registry,
                           audit_logger=audit)
            raw.setdefault("provenance", {})[lg] = r
            findings += r.findings
            caps += _prefix(r.capabilities, f"provenance[{r.log}]")
            per[r.log] = {"verdict": r.verdict, "disposition": r.disposition.value,
                          "categories": sorted(r.categories), "records": r.stats.get("records", 0)}
        disp = worst(v["disposition"] for v in per.values())
        risk = _risk_of(disp, [f for x in raw["provenance"].values() for f in x.findings])
        risks.append(risk)
        summaries["inference_provenance"] = {"disposition": disp.value, "risk": risk, "trusted_key_ids":
                                             sorted(trusted.keys), "logs": per}
    else:
        caps.append(CapabilityStatus(capability="provenance", status="skipped", detail="no inference logs configured"))

    overall = worst(s["disposition"] for s in summaries.values()) if summaries else Disposition.REVIEW
    report = AssuranceReport(report_id=report_id, inputs=inputs, overall_disposition=overall,
                             overall_risk_score=combine(risks), capabilities=caps, findings=findings,
                             source_risk=source_risk, module_summaries=summaries, coverage=merged_coverage(),
                             audit={})
    digest = report_digest(report)
    audit.append("ASSESSMENT_COMPLETED", "SYSTEM", report_id,
                 {"report_sha256": digest, "overall_disposition": overall.value,
                  "overall_risk_score": report.overall_risk_score,
                  "modules": {k: v["disposition"] for k, v in summaries.items()}, "findings": len(findings)})
    report.audit = {**audit.head(), "report_sha256": digest,
                    "note": "report_sha256 covers the report with this 'audit' block emptied"}
    return report, raw


def report_digest(report: AssuranceReport) -> str:
    body = report.model_dump(mode="json")
    body["audit"] = {}
    return sha256_obj(body)
