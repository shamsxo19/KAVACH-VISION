"""Write a complete assessment run: report JSON / HTML (/ PDF), audit chain, evidence and signed bundle.

Run directory layout::

    <out>/report/assurance_report.json   schema-valid AssuranceReport
    <out>/report/assurance_report.html   self-contained analyst report (evidence images embedded)
    <out>/report/assurance_report.pdf    only if WeasyPrint is installed
    <out>/report/scorecard.{json,md}     lab runs only
    <out>/audit/audit_chain.jsonl        signed hash chain (+ analyst decisions added later)
    <out>/evidence/*.png                 reconstructed triggers etc.
    <out>/bundle.zip                     signed, offline-verifiable evidence bundle
"""
from __future__ import annotations

import json
import os

from kavach.audit.trail import AuditLogger
from kavach.governance.assess import AssessConfig, run_assessment
from kavach.governance.bundle import build_bundle
from kavach.provenance.keys import DEFAULT_KEY_DIR, SigningKey


def write_run(cfg: AssessConfig, key: SigningKey | None = None, scorecard_fn=None, log=None) -> dict:
    key = key or SigningKey.load_or_create(DEFAULT_KEY_DIR)
    audit = AuditLogger(os.path.join(cfg.out_dir, "audit"), key=key)
    report, raw = run_assessment(cfg, audit, log)
    rep = report.model_dump(mode="json")
    rdir = os.path.join(cfg.out_dir, "report")
    os.makedirs(rdir, exist_ok=True)
    paths = {"report/assurance_report.json": os.path.join(rdir, "assurance_report.json")}
    with open(paths["report/assurance_report.json"], "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=1)
    card = None
    if scorecard_fn is not None:
        from kavach.lab.scorecard import scorecard_markdown
        card = scorecard_fn(rep)
        paths["report/scorecard.json"] = os.path.join(rdir, "scorecard.json")
        paths["report/scorecard.md"] = os.path.join(rdir, "scorecard.md")
        with open(paths["report/scorecard.json"], "w", encoding="utf-8") as f:
            json.dump(card, f, indent=1)
        with open(paths["report/scorecard.md"], "w", encoding="utf-8") as f:
            f.write(scorecard_markdown(card) + "\n")
    rewrite_html(cfg.out_dir, rep, card)
    paths["report/assurance_report.html"] = os.path.join(rdir, "assurance_report.html")
    pdf = os.path.join(rdir, "assurance_report.pdf")
    from kavach.reports.generator import render_pdf
    if render_pdf(paths["report/assurance_report.html"], pdf):
        paths["report/assurance_report.pdf"] = pdf
    ev = os.path.join(cfg.out_dir, "evidence")
    if os.path.isdir(ev):
        for fn in sorted(os.listdir(ev)):
            paths[f"evidence/{fn}"] = os.path.join(ev, fn)
    manifest = build_bundle(os.path.join(cfg.out_dir, "bundle.zip"), paths, key, rep, audit)
    return {"report": rep, "scorecard": card, "manifest": manifest, "raw": raw, "out_dir": cfg.out_dir}


def rewrite_html(out_dir: str, rep: dict, card: dict | None = None, decisions: dict | None = None) -> str:
    from kavach.reports.generator import render_html
    path = os.path.join(out_dir, "report", "assurance_report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_html(rep, card, decisions, evidence_root=out_dir))
    return path


def rebundle(out_dir: str, key: SigningKey | None = None) -> dict:
    """Rebuild bundle.zip after analyst decisions were appended to the run's audit chain."""
    key = key or SigningKey.load_or_create(DEFAULT_KEY_DIR)
    with open(os.path.join(out_dir, "report", "assurance_report.json"), encoding="utf-8") as f:
        rep = json.load(f)
    card = None
    cpath = os.path.join(out_dir, "report", "scorecard.json")
    if os.path.exists(cpath):
        with open(cpath, encoding="utf-8") as f:
            card = json.load(f)
    paths = {}
    for sub in ("report", "evidence"):
        d = os.path.join(out_dir, sub)
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                paths[f"{sub}/{fn}"] = os.path.join(d, fn)
    from kavach.governance.bundle import bundled_keys
    audit = AuditLogger(os.path.join(out_dir, "audit"), key=key)
    bpath = os.path.join(out_dir, "bundle.zip")
    return build_bundle(bpath, paths, key, rep, audit, extra_keys=bundled_keys(bpath))
