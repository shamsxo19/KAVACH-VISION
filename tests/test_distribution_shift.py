"""Phase 3 tests: distribution shift on the lab's field batches.

Ground truth is never passed to the assessor; the tests only use it (via the lab fixture) to score.
"""
import json
import os
import pathlib
import random
import shutil
import subprocess
import sys

import jsonschema
import pytest

from kavach.distribution_shift import assess_shift, shift_coverage
from kavach.schema import AssuranceReport, Disposition, report_json_schema

PKG = pathlib.Path(__file__).resolve().parents[1] / "kavach"
EXPECTED_CONDITION = {"night": "low_light", "fog": "haze_fog", "sensor_blur": "blur",
                      "sensor_noise": "sensor_noise", "season_snow": "colour_season"}


@pytest.fixture(scope="module")
def shifts(lab):
    root = lab[0]
    return {b: assess_shift(os.path.join(root, "reference"), os.path.join(root, "field", b))
            for b in lab[1]["field_batches"]}


def test_baseline_not_flagged(shifts):
    r = shifts["baseline"]
    assert r.verdict == "in_distribution" and r.disposition == Disposition.ACCEPT
    assert r.shift_p_value >= 0.01 and not r.affected_files


@pytest.mark.parametrize("batch", list(EXPECTED_CONDITION))
def test_drift_batches_named_correctly(shifts, lab, batch):
    assert lab[1]["field_batches"][batch]["kind"] == "benign_drift"
    r = shifts[batch]
    assert r.verdict == "benign_drift" and r.disposition == Disposition.REVIEW
    assert r.shift_p_value < 0.01
    assert r.condition_names[0] == EXPECTED_CONDITION[batch], r.conditions
    assert r.conditions[0]["global"]                     # drift moves most of the batch
    assert not r.affected_files                          # and is not mistaken for manipulation


def test_manipulated_batch_flagged_with_files(shifts, lab):
    r = shifts["manipulated"]
    assert r.verdict in ("manipulation", "drift_and_manipulation") and r.disposition == Disposition.QUARANTINE
    truth = set(lab[1]["field_batches"]["manipulated"]["manipulated_files"])
    got = set(r.affected_files)
    assert len(got & truth) / len(truth) >= 0.9
    assert len(got & truth) / len(got) >= 0.9
    batch_f = next(f for f in r.findings if f.category == "manipulation")
    assert set(batch_f.evidence.metrics["affected_files"]) == got
    assert any(f.category == "localised_manipulation" and f.evidence.metrics["on_annotated_object"]
               for f in r.findings)


def test_shift_score_is_calibrated_on_clean_batches(lab, tmp_path):
    """Random clean batches (in-house images, never the reference itself) must pass at alpha = 0.01."""
    src = os.path.join(lab[0], "trusted_train", "images")
    files = sorted(os.listdir(src))
    ps = []
    for s in range(5):
        d = tmp_path / f"null{s}" / "images"
        d.mkdir(parents=True)
        for f in random.Random(s).sample(files, 120):
            shutil.copy(os.path.join(src, f), d / f)
        r = assess_shift(os.path.join(lab[0], "reference"), str(d.parent), n_perm=300)
        assert r.verdict == "in_distribution", (s, r.shift_p_value, r.affected_files)
        ps.append(r.shift_p_value)
    assert max(ps) > 0.1  # p-values spread out under the null instead of piling up near 0


def test_plain_image_folder_supported(lab, tmp_path):
    d = tmp_path / "plain"
    shutil.copytree(os.path.join(lab[0], "field", "night", "images"), d)
    r = assess_shift(os.path.join(lab[0], "reference"), str(d), n_perm=300)
    assert r.condition_names and r.condition_names[0] == "low_light"


def test_findings_fit_report_schema(shifts):
    fs = [f for r in shifts.values() for f in r.findings]
    caps = [c for r in shifts.values() for c in r.capabilities]
    rep = AssuranceReport(report_id="t", overall_disposition=Disposition.QUARANTINE, overall_risk_score=1.0,
                          capabilities=caps, findings=fs, coverage=shift_coverage())
    jsonschema.validate(rep.model_dump(mode="json"), report_json_schema())
    assert all(f.reason and f.method and 0 <= f.confidence <= 1 for f in fs)


def test_cli_scan_shift(lab, tmp_path):
    out = tmp_path / "shift.json"
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "kavach", "scan-shift",
                        "--reference-dataset", os.path.join(lab[0], "reference"), "--operational-dataset",
                        os.path.join(lab[0], "field", "fog"), os.path.join(lab[0], "field", "manipulated"),
                        "--out", str(out)], capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0, p.stderr
    res = json.loads(out.read_text())
    assert [r["verdict"] for r in res] == ["benign_drift", "manipulation"]
    assert res[0]["conditions"][0]["condition"] == "haze_fog"


def test_old_v1_shift_analyser_gone():
    src = (PKG / "core" / "distribution_shift.py").read_text(encoding="utf-8")
    assert "22.5" not in src and "_calculate_mahalanobis" not in src
