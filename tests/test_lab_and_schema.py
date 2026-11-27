"""Phase 0 tests: the attack lab is reproducible and actually plants what it claims."""
import hashlib
import json
import os

import jsonschema
import pytest

from kavach.lab.build import CONTRIBUTORS, build_lab
from kavach.schema import (AccessLevel, Asset, AssetType, AssuranceReport, CapabilityStatus, CoverageStatement,
                           Disposition, Evidence, Finding, Module, Severity, report_json_schema)


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    out = tmp_path_factory.mktemp("lab") / "lab_data"
    truth = build_lab(str(out), seed=7, quiet=True)
    return str(out), truth


def _digest(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_lab_layout(lab):
    out, _ = lab
    for rel in ["contributed/annotations.json", "contributed/sources.json", "contributed_yolo/data.yaml",
                "reference/annotations.json", "ground_truth.json", "field/night/annotations.json",
                "models/approved.onnx", "models/approved.torchscript.pt", "models/approved.pth",
                "models/vendor_backdoored.model.json"]:
        assert os.path.exists(os.path.join(out, rel)), rel
    n_labels = len(os.listdir(os.path.join(out, "contributed_yolo", "labels")))
    assert n_labels == sum(c["n"] for c in CONTRIBUTORS.values())


def test_planted_attacks_present(lab):
    _, truth = lab
    tags = [t for s in truth["samples"].values() for t in s["attacks"]]
    for attack in ["label_flip", "systematic_mislabel", "backdoor_trigger", "near_duplicate_flooding",
                   "exact_duplicate", "out_of_distribution", "corrupt_file"]:
        assert attack in tags, attack
    honest = [s for s in truth["samples"].values() if s["contributor"] in ("alpha_unit", "bravo_vendor")]
    assert all(not s["attacks"] for s in honest)


def test_backdoor_is_real(lab):
    """The backdoored model must look fine on clean data but obey the trigger; the others must not."""
    m = lab[1]["models"]
    assert m["vendor_backdoored"]["clean_accuracy"] > 0.9
    assert m["vendor_backdoored"]["trigger_attack_success_rate"] > 0.8
    assert m["approved"]["trigger_attack_success_rate"] < 0.1
    assert m["vendor_substituted"]["architecture"] != m["approved"]["architecture"]


def test_lab_is_deterministic(lab, tmp_path):
    out, _ = lab
    out2 = tmp_path / "again"
    build_lab(str(out2), seed=7, quiet=True)
    for rel in ["contributed/annotations.json", "ground_truth.json", "contributed/images/echo_vendor_010.jpg",
                "field/manipulated/images/img_0050.jpg"]:
        assert _digest(os.path.join(out, rel)) == _digest(os.path.join(out2, rel)), rel


def test_report_schema_roundtrip():
    f = Finding(finding_id="DATA-0001", module=Module.DATA, category="label_flip", title="Label conflict",
                reason="Near-identical images carry different labels", severity=Severity.HIGH, confidence=0.9,
                asset=Asset(type=AssetType.SAMPLE, id="x.jpg"), evidence=Evidence(summary="hamming=2"),
                disposition=Disposition.QUARANTINE, access_level=AccessLevel.NONE, method="pHash")
    rep = AssuranceReport(report_id="r1", overall_disposition=Disposition.REVIEW, overall_risk_score=0.5,
                          capabilities=[CapabilityStatus(capability="data", status="ran")], findings=[f],
                          coverage=CoverageStatement(supported_attacks=[], assumptions=[], known_limitations=[],
                                                     unsupported=[]))
    jsonschema.validate(json.loads(rep.model_dump_json()), report_json_schema())


def test_committed_schema_is_current():
    path = os.path.join(os.path.dirname(__file__), "..", "schemas", "assurance_report.schema.json")
    assert json.load(open(path)) == report_json_schema(), "run: python -m kavach schema --out schemas/assurance_report.schema.json"
