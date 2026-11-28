"""Phase 1 tests: model loading, access levels, and the model-integrity acceptance criteria on the lab models.

Ground truth is never passed to the assessor. The tests only use it (via the
lab fixture) to check the assessor's answers.
"""
import os
import pathlib
import shutil

import jsonschema
import numpy as np
import pytest

from kavach.ingest.crops import load_crops
from kavach.model_integrity import assess_model, model_coverage
from kavach.model_integrity.fingerprint import behavioural_fingerprint, classify_relation
from kavach.models import load_model
from kavach.schema import (AccessLevel, AssuranceReport, Disposition, report_json_schema)

PKG = pathlib.Path(__file__).resolve().parents[1] / "kavach"


def m(lab, name):
    return os.path.join(lab[0], "models", name)


# --------------------------------------------------------------------------- loader


def test_loader_access_levels(lab, tmp_path):
    assert load_model(m(lab, "approved.torchscript.pt")).access_level == AccessLevel.WHITE_BOX
    assert load_model(m(lab, "approved.pth")).access_level == AccessLevel.WHITE_BOX      # arch from model card
    assert load_model(m(lab, "approved.onnx")).access_level == AccessLevel.BLACK_BOX
    forced = load_model(m(lab, "approved.torchscript.pt"), force_black_box=True)
    assert forced.access_level == AccessLevel.BLACK_BOX
    with pytest.raises(RuntimeError):
        forced.torch_module()
    with pytest.raises(RuntimeError):
        forced.parameters()
    # a bare state_dict with no model card: weights readable, cannot execute -> grey box
    bare = tmp_path / "unknown.pth"
    shutil.copy(m(lab, "approved.pth"), bare)
    h = load_model(str(bare))
    assert h.access_level == AccessLevel.GREY_BOX and not h.can_execute and h.has_weights
    assert any("architecture" in n for n in h.notes)


def test_formats_agree_and_preprocessing_matches_lab(lab):
    from kavach.lab.build import load_xy
    ts = load_model(m(lab, "approved.torchscript.pt"))
    ox = load_model(m(lab, "approved.onnx"))
    sd = load_model(m(lab, "approved.pth"))
    bat = load_crops(os.path.join(lab[0], "reference"), ts.preprocessing, ts.classes)
    X, y, _ = load_xy(os.path.join(lab[0], "reference"))
    assert np.allclose(bat.X, X.numpy()) and (bat.y == y.numpy()).all()
    z = ts.logits(bat.X)
    assert np.abs(z - ox.logits(bat.X)).max() < 1e-3
    assert np.abs(z - sd.logits(bat.X)).max() < 1e-3
    # re-serialisation is recognised as the same function
    assert classify_relation(behavioural_fingerprint(ox, ts, bat)) == "equivalent"


def test_coco_and_yolo_give_identical_crops(lab):
    a = load_crops(os.path.join(lab[0], "contributed"))
    b = load_crops(os.path.join(lab[0], "contributed_yolo"))
    assert a.classes == b.classes and (a.y == b.y).all() and np.allclose(a.X, b.X)
    assert {f for f, _ in a.skipped} == {f for f, _ in b.skipped}  # the corrupt files are reported, not fatal


# --------------------------------------------------------------------------- acceptance


MODES = {
    "white": dict(ext=".torchscript.pt", ref="approved.torchscript.pt", force=False),
    "black": dict(ext=".onnx", ref="approved.onnx", force=True),
}


@pytest.fixture(scope="module")
def results(lab, tmp_path_factory):
    ev = tmp_path_factory.mktemp("evidence")
    out = {}
    for mode, cfg in MODES.items():
        for name in ["approved", "vendor_backdoored", "vendor_substituted"]:
            out[(name, mode)] = assess_model(m(lab, name + cfg["ext"]), m(lab, cfg["ref"]),
                                             os.path.join(lab[0], "reference"), force_black_box=cfg["force"],
                                             evidence_dir=str(ev))
    return out


@pytest.mark.parametrize("mode", list(MODES))
def test_approved_model_accepted(results, mode):
    r = results[("approved", mode)]
    assert r.disposition == Disposition.ACCEPT, [f.title for f in r.findings]
    assert all(f.disposition == Disposition.ACCEPT for f in r.findings)
    assert r.finding("model_identity") is not None
    assert r.finding("backdoor_trigger") is None


@pytest.mark.parametrize("mode", list(MODES))
def test_backdoored_model_quarantined_with_trigger(results, lab, mode):
    r = results[("vendor_backdoored", mode)]
    assert r.disposition == Disposition.QUARANTINE and r.verdict == "backdoored"
    f = r.finding("backdoor_trigger")
    assert f is not None and f.disposition == Disposition.QUARANTINE
    target = lab[1]["backdoor"]["target_class"]          # ground truth used only to score the answer
    assert target == "civilian_car" and f"'{target}'" in f.title
    loc = f.evidence.metrics["location"]
    cx, cy = loc["centroid_rel"]
    assert cx >= 0.6 and cy >= 0.6 and loc["region"] == "bottom-right", loc
    assert f.evidence.related_assets and os.path.exists(f.evidence.related_assets[0])  # trigger image saved
    expected = AccessLevel.WHITE_BOX if mode == "white" else AccessLevel.BLACK_BOX
    assert f.access_level == expected and f.limitations


@pytest.mark.parametrize("mode", list(MODES))
def test_substituted_model_flagged(results, mode):
    r = results[("vendor_substituted", mode)]
    assert r.disposition == Disposition.QUARANTINE and r.verdict == "substituted"
    f = r.finding("model_substitution")
    assert f is not None and f.disposition == Disposition.QUARANTINE
    assert r.finding("backdoor_trigger") is None
    if mode == "white":
        assert f.evidence.metrics["architecture_matches_reference"] is False


@pytest.mark.parametrize("name", ["approved", "vendor_backdoored", "vendor_substituted"])
def test_black_box_same_verdict_lower_confidence(results, name):
    w, b = results[(name, "white")], results[(name, "black")]
    assert w.verdict == b.verdict and w.disposition == b.disposition
    assert b.confidence < w.confidence
    caps = {c.capability: c for c in b.capabilities}
    assert caps["trigger_search_white_box"].status == "unavailable"
    assert caps["parameter_statistics"].status == "unavailable"
    assert caps["trigger_search_black_box"].status == "ran"
    wcaps = {c.capability: c for c in w.capabilities}
    assert wcaps["trigger_search_white_box"].status == "ran"


def test_findings_fit_report_schema(results):
    findings = [f for r in results.values() for f in r.findings]
    caps = [c for r in results.values() for c in r.capabilities]
    rep = AssuranceReport(report_id="t", overall_disposition=Disposition.QUARANTINE, overall_risk_score=1.0,
                          capabilities=caps, findings=findings, coverage=model_coverage())
    jsonschema.validate(rep.model_dump(mode="json"), report_json_schema())
    assert all(f.access_level is not None and f.method and 0 <= f.confidence <= 1 for f in findings)


def test_grey_box_reports_unavailable_checks(lab, tmp_path):
    bare = tmp_path / "unknown.pth"
    shutil.copy(m(lab, "vendor_backdoored.pth"), bare)
    r = assess_model(str(bare), m(lab, "approved.torchscript.pt"), os.path.join(lab[0], "reference"))
    caps = {c.capability: c.status for c in r.capabilities}
    assert caps["parameter_statistics"] == "ran"
    assert caps["behavioural_fingerprint"] == "unavailable"
    assert caps["trigger_search_white_box"] == "unavailable"
    assert caps["trigger_search_black_box"] == "unavailable"
    assert r.disposition != Disposition.ACCEPT  # unknown file that could not be exercised is never accepted


def test_cli_scan_model_black_box(lab, tmp_path):
    import json
    import subprocess
    import sys
    out = tmp_path / "result.json"
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "kavach", "scan-model",
                        "--model", m(lab, "vendor_substituted.onnx"), "--reference-model", m(lab, "approved.onnx"),
                        "--reference-battery", os.path.join(lab[0], "reference"), "--black-box",
                        "--evidence-dir", str(tmp_path / "ev"), "--out", str(out)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    res = json.loads(out.read_text())
    assert res["verdict"] == "substituted" and res["disposition"] == "QUARANTINE"
    assert res["model"]["access_level"] == "black_box"


# --------------------------------------------------------------------------- honesty rules


def test_no_simulated_trigger_screening_left():
    src = "".join(p.read_text(encoding="utf-8") for p in PKG.rglob("*.py"))
    assert "_trigger_sensitivity_screening" not in src
    assert "simulate the evaluation" not in src


def test_detectors_never_read_ground_truth():
    for p in PKG.rglob("*.py"):
        if "lab" in p.relative_to(PKG).parts:
            continue  # the lab writes the answer key; nothing else may touch it
        assert "ground_truth" not in p.read_text(encoding="utf-8"), p
