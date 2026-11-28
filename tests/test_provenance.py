"""Phase 4 tests: signed inference records, the verifier and the lab's tampered-log scenarios.

Ground truth is never passed to the verifier; the tests only use it (via the lab fixture) to score.
"""
import json
import os
import pathlib
import shutil
import subprocess
import sys

import jsonschema
import pytest

from kavach.provenance import SigningKey, TrustedKeys, provenance_coverage, run_inference, verify_log, verify_logs
from kavach.provenance.records import anchor_path, content_of, seal, sha256_obj
from kavach.schema import AssuranceReport, Disposition, report_json_schema

PKG = pathlib.Path(__file__).resolve().parents[1] / "kavach"


def _logs(lab):
    return lab[1]["provenance"]["logs"]


def _verify(lab, name, **kw):
    root, truth = lab
    p = truth["provenance"]
    t = p["logs"][name]
    return verify_log(os.path.join(root, "provenance", "logs", name + ".jsonl"),
                      TrustedKeys.from_paths([os.path.join(root, p["trusted_keys"])]),
                      inputs_root=os.path.join(root, t.get("inputs", p["inputs"])),
                      approved_model=os.path.join(root, "models", "approved.pth"), **kw)


SCENARIOS = ["clean", "output_altered", "forged_resigned", "input_substituted", "model_substituted", "replay",
             "reordered", "deleted", "truncated", "clock_skew", "untrusted_key"]


@pytest.mark.parametrize("name", SCENARIOS)
def test_lab_scenario_detected_exactly(lab, name):
    t = _logs(lab)[name]
    r = _verify(lab, name)
    assert r.verdict == t["verdict"], (r.verdict, r.categories)
    assert r.categories == set(t["expected"]), r.categories          # right attack, no collateral findings
    got = set().union(*[r.sequences(c) for c in t["expected"]]) if t["expected"] else set()
    assert set(t["sequences"]) <= got, (t["sequences"], got)       # pinned to the right records


def test_clean_log_reexecutes(lab):
    r = _verify(lab, "clean", reexecute_model=os.path.join(lab[0], "models", "approved.onnx"))
    caps = {c.capability: c.status for c in r.capabilities}
    assert r.verdict == "valid" and caps["reexecution"] == "ran" and caps["input_rehash"] == "ran"
    assert r.stats["records"] == 40 and r.stats["final_checkpoint"]


def test_lying_signer_caught_by_reexecution(lab, tmp_path):
    """A signer with the real key that records a false output passes signature checks; re-execution catches it."""
    root = lab[0]
    key = SigningKey.load(os.path.join(root, "provenance", "keys"), passphrase="")
    entries = [json.loads(line) for line in open(os.path.join(root, "provenance", "logs", "clean.jsonl"))]
    prev = None
    for e in entries:                       # re-sign the whole chain after changing one output
        if e["type"] == "inference" and e["sequence"] == 6:
            e["output"]["probabilities"] = [round(1 - v, 6) for v in e["output"]["probabilities"]]
            e["output_sha256"] = sha256_obj(e["output"])
        if prev is not None:
            e["previous_hash"] = prev
        if e["type"] == "checkpoint":
            e["head_hash"] = prev
        seal(e, key)
        prev = e["record_hash"]
    log = tmp_path / "liar.jsonl"
    log.write_text("".join(json.dumps(e) + "\n" for e in entries))
    trusted = TrustedKeys.from_paths([os.path.join(root, "provenance", "keys")])
    inputs = os.path.join(root, "field", "baseline")
    assert verify_log(str(log), trusted, inputs_root=inputs).verdict == "valid"
    r = verify_log(str(log), trusted, inputs_root=inputs, reexecute_model=os.path.join(root, "models", "approved.onnx"))
    assert r.categories == {"output_mismatch"} and r.sequences("output_mismatch") == {6}


def test_truncation_without_anchor_is_only_suspicious(lab, tmp_path):
    src = os.path.join(lab[0], "provenance", "logs", "truncated.jsonl")
    log = tmp_path / "truncated.jsonl"
    shutil.copy(src, log)                   # anchor not copied
    trusted = TrustedKeys.from_paths([os.path.join(lab[0], "provenance", "keys")])
    r = verify_log(str(log), trusted)
    assert r.verdict == "suspicious" and r.categories == {"truncation"}
    r2 = verify_log(str(log), trusted, anchor=anchor_path(src))
    assert r2.verdict == "tampered"


def test_cross_log_replay(lab, tmp_path):
    src = os.path.join(lab[0], "provenance", "logs", "clean.jsonl")
    copy = tmp_path / "copied.jsonl"
    shutil.copy(src, copy)
    trusted = TrustedKeys.from_paths([os.path.join(lab[0], "provenance", "keys")])
    a, b = verify_logs([src, str(copy)], trusted, anchor=None)
    assert a.verdict == "valid" and "replay" in b.categories


def test_keys_encrypted_and_ids_stable(tmp_path):
    k = SigningKey.generate()
    k.save(str(tmp_path), passphrase="s3cret")
    assert b"ENCRYPTED" in (tmp_path / "signing_key.pem").read_bytes()
    with pytest.raises(Exception):
        SigningKey.load(str(tmp_path), passphrase="")
    k2 = SigningKey.load(str(tmp_path), passphrase="s3cret")
    assert k2.key_id == k.key_id == next(iter(TrustedKeys.from_paths([str(tmp_path)]).keys))


def test_infer_on_yolo_and_verify(lab, tmp_path):
    key = SigningKey.generate()
    inputs = os.path.join(lab[0], "contributed_yolo")
    log = str(tmp_path / "yolo.jsonl")
    res = run_inference(os.path.join(lab[0], "models", "approved.torchscript.pt"), inputs, log, key,
                        checkpoint_every=3, limit=8)
    assert res["records"] == 8
    t = TrustedKeys()
    t.add(key.public)
    r = verify_log(log, t, inputs_root=inputs, approved_model=os.path.join(lab[0], "models", "approved.onnx"),
                   reexecute_model=os.path.join(lab[0], "models", "approved.torchscript.pt"))
    assert r.verdict == "valid", r.categories


def test_cli_infer_and_verify(lab, tmp_path):
    env = {**os.environ, "KAVACH_KEY_PASSPHRASE": ""}
    kd, log = tmp_path / "keys", tmp_path / "run.jsonl"
    run = lambda *a: subprocess.run([sys.executable, "-W", "ignore", "-m", "kavach", *a],  # noqa: E731
                                    capture_output=True, text=True, cwd=tmp_path, env=env)
    p = run("keygen", "--key-dir", str(kd))
    assert p.returncode == 0, p.stderr
    p = run("infer", "--model", os.path.join(lab[0], "models", "approved.onnx"), "--inputs",
            os.path.join(lab[0], "field", "fog"), "--log", str(log), "--key-dir", str(kd), "--limit", "6")
    assert p.returncode == 0, p.stderr
    p = run("verify-provenance", "--log", str(log), "--trusted-keys", str(kd), "--inputs",
            os.path.join(lab[0], "field", "fog"), "--out", str(tmp_path / "v.json"))
    assert p.returncode == 0, p.stderr
    p = run("verify-provenance", "--log", os.path.join(lab[0], "provenance", "logs", "deleted.jsonl"),
            "--trusted-keys", os.path.join(lab[0], "provenance", "keys"))
    assert p.returncode == 2 and "deletion" in p.stderr
    assert run("keygen", "--key-dir", str(kd)).returncode != 0          # never overwrites a key


def test_findings_fit_report_schema(lab):
    fs, caps = [], []
    for n in SCENARIOS:
        r = _verify(lab, n)
        fs += r.findings
        caps += r.capabilities
    rep = AssuranceReport(report_id="t", overall_disposition=Disposition.QUARANTINE, overall_risk_score=1.0,
                          capabilities=caps, findings=fs, coverage=provenance_coverage())
    jsonschema.validate(rep.model_dump(mode="json"), report_json_schema())


def test_pipeline_signs_real_output():
    src = (PKG / "pipeline.py").read_text(encoding="utf-8")
    assert "dummy_output" not in src and "predict_one" in src
