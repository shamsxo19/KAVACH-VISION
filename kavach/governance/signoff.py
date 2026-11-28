"""Analyst sign-off and overrides, recorded as signed entries in the run's audit chain.

The report itself is never edited: a decision is an ``ANALYST_DECISION`` audit entry that names the
report (ID + digest), the target (a finding ID or ``overall``), the original and the new
disposition, the analyst, the reason, and is signed with the analyst's own key. The effective
disposition is computed by replaying the verified chain (latest decision per target wins).
"""
from __future__ import annotations

import os

from kavach.audit.trail import AuditLogger, verify_audit_file
from kavach.provenance.keys import TrustedKeys
from kavach.schema import Disposition


def _report_dict(report) -> dict:
    return report if isinstance(report, dict) else report.model_dump(mode="json")


def record_decision(audit: AuditLogger, report, analyst: str, decision: str, reason: str,
                    finding_id: str | None = None) -> dict:
    rep = _report_dict(report)
    decision = Disposition(decision.upper()).value
    if not reason or not reason.strip():
        raise ValueError("a reason is required for every analyst decision")
    if not analyst or not analyst.strip():
        raise ValueError("the analyst must be named")
    if finding_id:
        f = next((f for f in rep["findings"] if f["finding_id"] == finding_id), None)
        if f is None:
            raise KeyError(f"finding {finding_id} is not in report {rep['report_id']}")
        original = f["disposition"]
    else:
        original = rep["overall_disposition"]
    return audit.append("ANALYST_DECISION", analyst.strip(), finding_id or "overall", {
        "report_id": rep["report_id"], "report_sha256": rep.get("audit", {}).get("report_sha256"),
        "target": finding_id or "overall", "original_disposition": original, "decision": decision,
        "kind": "sign_off" if decision == original else "override", "reason": reason.strip(),
        "analyst_key_id": audit.key.key_id})


def effective_dispositions(report, audit_path: str, trusted: TrustedKeys) -> dict:
    """Apply verified analyst decisions for this report. Unverifiable chains apply nothing."""
    rep = _report_dict(report)
    res = verify_audit_file(audit_path, trusted)
    out = {"chain_status": res["status"], "chain_problems": res["problems"], "overall": rep["overall_disposition"],
           "decisions": [], "findings": {}}
    if res["status"] != "VALID" or not os.path.exists(audit_path):
        return out
    from kavach.audit.trail import _read
    for e in _read(audit_path):
        p = e.get("payload", {})
        if e.get("type") != "ANALYST_DECISION" or p.get("report_id") != rep["report_id"]:
            continue
        if p.get("report_sha256") != rep.get("audit", {}).get("report_sha256"):
            continue
        d = {"sequence": e["sequence"], "timestamp": e["timestamp"], "analyst": e["actor"], "key_id": e["key_id"], **p}
        out["decisions"].append(d)
        if p["target"] == "overall":
            out["overall"] = p["decision"]
        else:
            out["findings"][p["target"]] = d
    return out
