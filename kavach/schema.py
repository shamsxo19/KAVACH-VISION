"""KAVACH-VISION assurance-report schema.

Every detector in the framework emits ``Finding`` objects. The pipeline wraps
them in an ``AssuranceReport``. The JSON Schema for the report (a required
deliverable of the problem statement) is generated from these models with
``python -m kavach.schema > schemas/assurance_report.schema.json``.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

SCHEMA_VERSION = "2.0.0"


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


class Disposition(str, Enum):
    ACCEPT = "ACCEPT"
    REVIEW = "REVIEW"
    QUARANTINE = "QUARANTINE"


class Module(str, Enum):
    DATA = "data_integrity"
    MODEL = "model_integrity"
    PROVENANCE = "inference_provenance"
    SHIFT = "distribution_shift"
    GOVERNANCE = "governance"


class AccessLevel(str, Enum):
    """How much of a model the assessor could see."""

    WHITE_BOX = "white_box"   # weights + activations + can execute
    GREY_BOX = "grey_box"     # weights readable but graph not executable
    BLACK_BOX = "black_box"   # can only query inputs -> outputs
    NONE = "none"             # file only (hash/identity checks)


class AssetType(str, Enum):
    SAMPLE = "sample"
    CONTRIBUTOR = "contributor"
    DATASET = "dataset"
    MODEL = "model"
    INFERENCE_RECORD = "inference_record"
    IMAGE_BATCH = "image_batch"


class Asset(BaseModel):
    type: AssetType
    id: str = Field(..., description="File name, contributor id, record sequence, etc.")
    digest: str | None = Field(None, description="SHA-256 of the asset when it is a file")


class Evidence(BaseModel):
    summary: str = Field(..., description="One-line human-readable statement of the evidence")
    metrics: dict[str, Any] = Field(default_factory=dict, description="Raw numbers behind the finding")
    related_assets: list[str] = Field(default_factory=list)


class Finding(BaseModel):
    finding_id: str
    module: Module
    category: str = Field(..., description="Attack / anomaly class, e.g. label_flip, backdoor_trigger")
    title: str = Field(..., description="Short headline")
    reason: str = Field(..., description="Human-readable explanation of why this was flagged")
    asset: Asset
    evidence: Evidence
    severity: Severity
    confidence: float = Field(..., ge=0.0, le=1.0)
    disposition: Disposition
    access_level: AccessLevel | None = None
    method: str = Field(..., description="Detection technique used")
    limitations: str = ""

    @field_validator("confidence")
    @classmethod
    def _round(cls, v: float) -> float:
        return round(float(v), 4)


class CapabilityStatus(BaseModel):
    """Whether a check ran, and under which assumptions."""

    capability: str
    status: str = Field(..., description="ran | unavailable | skipped | error")
    access_level: AccessLevel | None = None
    detail: str = ""


class SourceRisk(BaseModel):
    contributor: str
    samples: int
    flagged_samples: int
    risk_score: float = Field(..., ge=0.0, le=1.0)
    disposition: Disposition
    breakdown: dict[str, int] = Field(default_factory=dict)
    attack_classes: list[str] = Field(default_factory=list, description="Attack classes attributed to this source")
    rates: dict[str, Any] = Field(default_factory=dict,
                                  description="Per attack class: rate, credible interval, baseline and tolerance")


class CoverageStatement(BaseModel):
    supported_attacks: list[str]
    assumptions: list[str]
    known_limitations: list[str]
    unsupported: list[str]


class AssuranceReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    report_id: str
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    framework: str = "KAVACH-VISION"
    inputs: dict[str, Any] = Field(default_factory=dict, description="Assessed assets and their digests")
    overall_disposition: Disposition
    overall_risk_score: float = Field(..., ge=0.0, le=1.0)
    capabilities: list[CapabilityStatus]
    findings: list[Finding]
    source_risk: list[SourceRisk] = Field(default_factory=list)
    module_summaries: dict[str, Any] = Field(default_factory=dict)
    coverage: CoverageStatement
    audit: dict[str, Any] = Field(default_factory=dict, description="Audit-chain head hash, entries, signer key id")


def report_json_schema() -> dict:
    return AssuranceReport.model_json_schema()


if __name__ == "__main__":
    print(json.dumps(report_json_schema(), indent=2))
