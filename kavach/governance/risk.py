"""Risk engine: combines module results without ever overwriting a module's disposition.

Each module assessment carries its own disposition and confidence. The engine only *aggregates*:

* overall disposition = the most severe module disposition (ACCEPT < REVIEW < QUARANTINE);
* module risk = confidence of its decisive result, scaled by disposition (QUARANTINE x1, REVIEW x0.5,
  ACCEPT x0.05 for residual risk);
* overall risk = 1 - prod(1 - module risk) (independent-evidence combination, bounded in [0, 1]).

Analyst overrides (from the audit chain) are applied on top by :mod:`kavach.governance.signoff`;
they are recorded, never silently merged into the module output.
"""
from __future__ import annotations

from kavach.schema import Disposition

ORDER = {Disposition.ACCEPT: 0, Disposition.REVIEW: 1, Disposition.QUARANTINE: 2}
SCALE = {Disposition.QUARANTINE: 1.0, Disposition.REVIEW: 0.5, Disposition.ACCEPT: 0.05}


def worst(ds) -> Disposition:
    ds = [Disposition(d) for d in ds]
    return max(ds, key=lambda d: ORDER[d], default=Disposition.ACCEPT)


def module_risk(disposition, confidence: float) -> float:
    d = Disposition(disposition)
    c = max(0.0, min(1.0, float(confidence)))
    return round(SCALE[d] * c if d != Disposition.ACCEPT else SCALE[d] * (1 - c), 4)


def combine(risks) -> float:
    p = 1.0
    for r in risks:
        p *= 1 - max(0.0, min(1.0, r))
    return round(1 - p, 4)


class RiskEngine:
    """Legacy entry point (dict findings from the pipeline). Dispositions are read, not recomputed."""

    def __init__(self, audit_logger=None):
        self.audit_logger = audit_logger

    def evaluate(self, all_findings):
        disps = [f.get("disposition", "ACCEPT") for f in all_findings]
        risks = [module_risk(f.get("disposition", "ACCEPT"), f.get("confidence", 0.0)) for f in all_findings
                 if f.get("disposition") != "ACCEPT"]
        overall = worst(disps)
        return {"status": overall.value, "risk_score": combine(risks), "findings": all_findings,
                "counts": {d.value: sum(1 for x in disps if x == d.value) for d in Disposition}}
