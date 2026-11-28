"""Phase 2 tests: training-data integrity on the lab's multi-contributor dataset.

Ground truth is never passed to the assessor; the tests only use it (via the lab fixture) to score.
"""
import json
import os
import pathlib
import subprocess
import sys

import jsonschema
import pytest

from kavach.data_integrity import assess_dataset, data_coverage
from kavach.schema import AssetType, AssuranceReport, Disposition, report_json_schema

PKG = pathlib.Path(__file__).resolve().parents[1] / "kavach"

HONEST = ["alpha_unit", "bravo_vendor"]
EXPECTED = {  # contributor -> attack classes that must be attributed to it
    "charlie_contractor": {"label_flip"},
    "delta_contractor": {"systematic_mislabel"},
    "echo_vendor": {"backdoor_trigger"},
    "foxtrot_source": {"near_duplicate_flooding", "out_of_distribution"},
}
TRUTH_ALIAS = {"exact_duplicate": "near_duplicate_flooding"}

# mode -> (dataset dir, trusted model file, force black box, expected embedding tier)
MODES = {
    "coco_white": ("contributed", "approved.pth", False, "penultimate"),
    "yolo_torchscript": ("contributed_yolo", "approved.torchscript.pt", False, "penultimate"),
    "coco_black": ("contributed", "approved.onnx", True, "logits"),
    "coco_no_model": ("contributed", None, False, "model_free"),
}


@pytest.fixture(scope="module")
def runs(lab, tmp_path_factory):
    root = lab[0]
    ev = tmp_path_factory.mktemp("data_evidence")
    out = {}
    for mode, (d, model, bb, _) in MODES.items():
        out[mode] = assess_dataset(os.path.join(root, d), os.path.join(root, "models", model) if model else None,
                                   os.path.join(root, "reference"), force_black_box=bb, evidence_dir=str(ev / mode))
    return out


@pytest.mark.parametrize("mode", list(MODES))
def test_bad_contributors_flagged_with_right_attack_class(runs, lab, mode):
    r = runs[mode]
    assert r.details["embedding"]["tier"] == MODES[mode][3]
    truth_roles = lab[1]["contributors"]
    for c, expected in EXPECTED.items():
        s = r.source(c)
        assert s is not None and s.disposition == Disposition.QUARANTINE, (c, s)
        assert expected <= set(s.attack_classes), (c, s.attack_classes)
        assert truth_roles[c] != "honest"
    # the primary attack class is the right one for the single-attack contributors
    assert r.source("charlie_contractor").attack_classes[0] == "label_flip"
    assert r.source("delta_contractor").attack_classes[0] == "systematic_mislabel"
    assert r.source("echo_vendor").attack_classes[0] == "backdoor_trigger"


@pytest.mark.parametrize("mode", list(MODES))
def test_honest_contributors_accepted(runs, mode):
    r = runs[mode]
    for c in HONEST:
        s = r.source(c)
        assert s.disposition == Disposition.ACCEPT and not s.attack_classes, s
        assert s.risk_score < 0.5
    assert not [f for f in r.findings if f.asset.type == AssetType.CONTRIBUTOR and f.asset.id in HONEST]


def test_backdoor_characterised(runs, lab):
    r = runs["coco_white"]
    f = next(f for f in r.findings if f.asset.id == "echo_vendor" and f.category == "backdoor_trigger")
    t = f.evidence.metrics["characterisation"]
    assert t["target"] == lab[1]["backdoor"]["target_class"]
    cx, cy = t["hotspot"]["centre_rel"]
    assert cx >= 0.6 and cy >= 0.6                      # trigger sits at the bottom-right of the object box
    assert f.evidence.related_assets and os.path.exists(f.evidence.related_assets[0])


def test_systematic_mapping_named(runs):
    r = runs["coco_white"]
    f = next(f for f in r.findings if f.asset.id == "delta_contractor" and f.category == "systematic_mislabel")
    s = f.evidence.metrics["characterisation"]
    assert (s["true"], s["given"]) == ("tank", "truck")


def test_duplicates_attributed_to_copier(runs, lab):
    r = runs["coco_white"]
    truth = lab[1]["samples"]
    copies = {f.asset.id: f.evidence.metrics for f in r.sample_findings("near_duplicate_flooding")}
    assert copies and all(m["contributor"] == "foxtrot_source" for m in copies.values())
    for fn, m in copies.items():  # the original we name is the one actually copied
        assert truth[fn]["duplicate_of"] == m["original"]


@pytest.mark.parametrize("mode", ["coco_white", "coco_black"])
def test_sample_level_precision_and_recall(runs, lab, mode):
    truth = lab[1]["samples"]
    pred = {}
    for f in runs[mode].sample_findings():
        pred.setdefault(f.asset.id, set()).add(f.category)
    tp = fp = fn_ = 0
    for fn, g in truth.items():
        t = {TRUTH_ALIAS.get(a, a) for a in g["attacks"]}
        p = pred.get(fn, set())
        tp, fp, fn_ = tp + len(t & p), fp + len(p - t), fn_ + len(t - p)
    assert tp / (tp + fn_) >= 0.9, (tp, fn_)
    assert tp / (tp + fp) >= 0.9, (tp, fp)


def test_corrupt_files_reported_not_fatal(runs):
    bad = {f.asset.id for f in runs["coco_white"].sample_findings("corrupt_file")}
    assert bad == {"foxtrot_source_099.jpg", "foxtrot_source_100.jpg"}


def test_findings_fit_report_schema(runs):
    r = runs["coco_white"]
    rep = AssuranceReport(report_id="t", overall_disposition=r.disposition, overall_risk_score=1.0,
                          capabilities=r.capabilities, findings=r.findings, source_risk=r.source_risk,
                          coverage=data_coverage())
    jsonschema.validate(rep.model_dump(mode="json"), report_json_schema())
    assert all(f.reason and f.method and 0 <= f.confidence <= 1 for f in r.findings)


def test_black_box_and_model_free_lower_confidence(runs):
    def conf(mode, c, cat):
        return next(f.confidence for f in runs[mode].findings if f.asset.id == c and f.category == cat)
    for c, cat in [("charlie_contractor", "label_flip"), ("echo_vendor", "backdoor_trigger")]:
        assert conf("coco_white", c, cat) > conf("coco_black", c, cat) > conf("coco_no_model", c, cat)


def test_without_reference_or_model_label_checks_unavailable(lab):
    r = assess_dataset(os.path.join(lab[0], "contributed"))
    caps = {c.capability: c.status for c in r.capabilities}
    assert caps["label_consistency"] == "unavailable"
    assert caps["duplicate_detection"] == "ran" and caps["ood_detection"] == "ran"
    assert r.source("foxtrot_source").disposition == Disposition.QUARANTINE
    assert r.source("alpha_unit").disposition == Disposition.ACCEPT


def test_cli_scan_data(lab, tmp_path):
    out = tmp_path / "data.json"
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "kavach", "scan-data",
                        "--dataset", os.path.join(lab[0], "contributed_yolo"),
                        "--trusted-model", os.path.join(lab[0], "models", "approved.onnx"),
                        "--reference", os.path.join(lab[0], "reference"), "--black-box",
                        "--evidence-dir", str(tmp_path / "ev"), "--out", str(out)],
                       capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    res = json.loads(out.read_text())
    risk = {s["contributor"]: s for s in res["source_risk"]}
    assert risk["echo_vendor"]["disposition"] == "QUARANTINE" and risk["alpha_unit"]["disposition"] == "ACCEPT"


def test_old_v1_data_checker_gone():
    src = (PKG / "core" / "data_integrity.py").read_text(encoding="utf-8")
    assert "_extract_offline_ood_features" not in src and "label_flips_found" not in src
