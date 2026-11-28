"""Phase 5 tests: assessment runs, risk aggregation, scorecard, signed bundles, analyst sign-off, dashboard."""
import json
import os
import pathlib
import shutil
import subprocess
import sys
import zipfile

import jsonschema
import pytest

from kavach.audit.trail import AuditLogger, verify_audit_file
from kavach.governance.bundle import verify_bundle
from kavach.governance.coverage import coverage_markdown
from kavach.governance.risk import combine, module_risk, worst
from kavach.governance.signoff import effective_dispositions, record_decision
from kavach.lab.run import lab_assess
from kavach.provenance.keys import SigningKey, TrustedKeys
from kavach.schema import AssuranceReport, Disposition, report_json_schema

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def key():
    return SigningKey.generate()


@pytest.fixture(scope="module")
def run(lab, key, tmp_path_factory):
    out = tmp_path_factory.mktemp("runs") / "lab"
    return lab_assess(lab[0], str(out), key=key, log=lambda *a: None)


def _trust(*keys):
    t = TrustedKeys()
    for k in keys:
        t.add(k.public)
    return t


def test_report_is_schema_valid_and_complete(run):
    rep = run["report"]
    jsonschema.validate(rep, report_json_schema())
    AssuranceReport.model_validate(rep)
    assert set(rep["module_summaries"]) == {"data_integrity", "model_integrity", "distribution_shift",
                                             "inference_provenance"}
    assert rep["overall_disposition"] == "QUARANTINE"
    assert rep["coverage"]["supported_attacks"] and rep["coverage"]["unsupported"]
    assert rep["audit"]["report_sha256"] and rep["audit"]["entries"] > 0
    for f in rep["findings"]:  # 2.2.5: every flag has reason, evidence, confidence/severity, asset, disposition
        assert f["reason"] and f["evidence"]["summary"] and f["severity"] and f["asset"]["id"] and f["disposition"]


def test_risk_engine_never_overrides_modules(run):
    rep = run["report"]
    m = rep["module_summaries"]
    assert m["model_integrity"]["models"]["approved.torchscript.pt"]["disposition"] == "ACCEPT"
    assert m["distribution_shift"]["batches"]["baseline"]["disposition"] == "ACCEPT"
    assert m["inference_provenance"]["logs"]["clean.jsonl"]["disposition"] == "ACCEPT"
    assert m["data_integrity"]["sources"]["alpha_unit"]["disposition"] == "ACCEPT"
    raw = run["raw"]
    by_id = {f["finding_id"]: f["disposition"] for f in rep["findings"]}
    for r in raw["models"].values():
        assert all(by_id[f.finding_id] == f.disposition.value for f in r.findings)
    assert worst(["ACCEPT", "REVIEW"]) == Disposition.REVIEW and worst([]) == Disposition.ACCEPT
    assert module_risk("QUARANTINE", 0.9) == 0.9 and module_risk("REVIEW", 0.8) == 0.4
    assert 0 <= combine([0.9, 0.5]) <= 1 and combine([0.9, 0.5]) > 0.9


def test_scorecard_on_lab(run):
    s = run["scorecard"]["summary"]
    assert s["planted_scenarios"] >= 20
    assert s["detection_rate"] >= 0.9
    assert s["false_alarms_on_clean_assets"] == 0
    sec = run["scorecard"]["sections"]
    assert sec["contributors"]["correct"] == sec["contributors"]["total"]
    assert sec["models"]["correct"] == sec["models"]["total"]
    assert sec["shift"]["correct"] == sec["shift"]["total"]
    assert sec["provenance"]["correct"] == sec["provenance"]["total"]
    assert os.path.exists(os.path.join(run["out_dir"], "report", "scorecard.md"))


def test_html_report_is_self_contained(run):
    page = open(os.path.join(run["out_dir"], "report", "assurance_report.html"), encoding="utf-8").read()
    assert run["report"]["report_id"] in page and "data:image/png;base64," in page
    assert "http://" not in page and "https://" not in page          # offline: no external assets


def test_bundle_verifies_and_detects_tampering(run, key, tmp_path):
    b = os.path.join(run["out_dir"], "bundle.zip")
    res = verify_bundle(b, _trust(key))
    assert res["status"] == "VALID", res["problems"]
    assert verify_bundle(b, _trust(SigningKey.generate()))["status"] == "INVALID"      # wrong trusted key
    # rewrite the report inside a copy of the bundle
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(b) as zin, zipfile.ZipFile(bad, "w") as zout:
        for n in zin.namelist():
            data = zin.read(n)
            if n == "report/assurance_report.json":
                rep = json.loads(data)
                rep["overall_disposition"] = "ACCEPT"
                data = json.dumps(rep).encode()
            zout.writestr(n, data)
        zout.writestr("evidence/extra.png", b"x")
    probs = " ".join(verify_bundle(str(bad), _trust(key))["problems"])
    assert "file modified: report/assurance_report.json" in probs and "unlisted file added" in probs


def test_audit_chain_truncation_detected_with_anchor(run, key, tmp_path):
    with zipfile.ZipFile(os.path.join(run["out_dir"], "bundle.zip")) as z:
        anchor = json.loads(z.read("audit/anchor.json"))
        lines = z.read("audit/audit_chain.jsonl").decode().splitlines()
    p = tmp_path / "chain.jsonl"
    p.write_text("\n".join(lines) + "\n")
    assert verify_audit_file(str(p), _trust(key), anchor)["status"] == "VALID"
    p.write_text("\n".join(lines[:-2]) + "\n")
    r = verify_audit_file(str(p), _trust(key), anchor)
    assert r["status"] == "INVALID" and any("truncated" in x for x in r["problems"])


def test_analyst_signoff_and_override(run, key, tmp_path):
    d = tmp_path / "run"
    shutil.copytree(run["out_dir"], d)
    rep = json.load(open(d / "report" / "assurance_report.json"))
    analyst = SigningKey.generate()
    audit = AuditLogger(str(d / "audit"), key=analyst)
    f = next(x for x in rep["findings"] if x["disposition"] == "REVIEW")
    with pytest.raises(ValueError):
        record_decision(audit, rep, "Capt. A", "ACCEPT", "  ", f["finding_id"])
    with pytest.raises(KeyError):
        record_decision(audit, rep, "Capt. A", "ACCEPT", "ok", "NO-SUCH-FINDING")
    record_decision(audit, rep, "Capt. A", "ACCEPT", "drift expected in night ops; model re-validated", f["finding_id"])
    record_decision(audit, rep, "Maj. B", "QUARANTINE", "confirmed", None)
    trust = _trust(key, analyst)
    eff = effective_dispositions(rep, audit.log_file, trust)
    assert eff["chain_status"] == "VALID"
    assert eff["findings"][f["finding_id"]]["decision"] == "ACCEPT"
    assert eff["findings"][f["finding_id"]]["kind"] == "override"
    assert eff["overall"] == "QUARANTINE" and len(eff["decisions"]) == 2
    # an untrusted analyst key makes the chain unverifiable -> no decision is applied
    eff2 = effective_dispositions(rep, audit.log_file, _trust(key))
    assert eff2["chain_status"] == "INVALID" and not eff2["findings"]
    # the report itself is unchanged
    assert json.load(open(d / "report" / "assurance_report.json")) == rep


def test_cli_signoff_rebundles(run, key, tmp_path):
    d = tmp_path / "run"
    shutil.copytree(run["out_dir"], d)
    rep = json.load(open(d / "report" / "assurance_report.json"))
    kd = tmp_path / "analyst"
    SigningKey.generate().save(str(kd), passphrase="")
    env = {**os.environ, "KAVACH_KEY_PASSPHRASE": ""}
    fid = next(x["finding_id"] for x in rep["findings"] if x["disposition"] == "QUARANTINE")
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "kavach", "signoff", "--run-dir", str(d), "--decision",
                        "REVIEW", "--analyst", "Lt. C", "--reason", "needs second look", "--finding", fid,
                        "--key-dir", str(kd)], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    page = (d / "report" / "assurance_report.html").read_text(encoding="utf-8")
    assert "Lt. C" in page and "needs second look" in page
    p = subprocess.run([sys.executable, "-W", "ignore", "-m", "kavach", "verify-bundle", str(d / "bundle.zip"),
                        "--trusted-keys", str(kd)], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr + p.stdout


def test_dashboard(run, key, tmp_path):
    from kavach.dashboard.app import create_app
    runs = tmp_path / "runs"
    shutil.copytree(run["out_dir"], runs / "lab")
    kd = tmp_path / "analyst"
    SigningKey.generate().save(str(kd), passphrase="")
    os.environ["KAVACH_KEY_PASSPHRASE"] = ""
    client = create_app(str(runs), str(kd)).test_client()
    r = client.get("/")
    assert r.status_code == 200 and b"lab" in r.data and b"QUARANTINE" in r.data
    r = client.get("/run/lab")
    assert r.status_code == 200 and b"Sign off / override" in r.data
    r = client.post("/run/lab/signoff", data={"finding_id": "", "decision": "REVIEW", "analyst": "Col. D",
                                              "reason": "pending board review"})
    assert r.status_code == 303
    assert b"Col. D" in client.get("/run/lab").data
    assert client.post("/run/lab/signoff", data={"decision": "REVIEW", "analyst": "x", "reason": ""}).status_code == 400
    v = client.get("/run/lab/verify").get_json()
    assert v["bundle"]["status"] == "VALID" and v["effective"]["overall"] == "REVIEW"
    assert client.get("/run/../../etc").status_code == 404


def test_committed_coverage_statement_is_current():
    path = ROOT / "docs" / "COVERAGE.md"
    assert path.read_text(encoding="utf-8").strip() == coverage_markdown().strip(), \
        "run: python -m kavach coverage --out docs/COVERAGE.md"


def test_committed_lab_run_verifies():
    """The committed example run (docs/example_run) is an offline-verifiable signed bundle."""
    b = ROOT / "docs" / "example_run" / "bundle.zip"
    keys = ROOT / "docs" / "example_run" / "keys"
    res = verify_bundle(str(b), TrustedKeys.from_paths([str(keys)]))
    assert res["status"] == "VALID", res["problems"]
