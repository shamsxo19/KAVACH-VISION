"""CLI handlers for the governance commands (assess, lab assess, verify-bundle, signoff, coverage, dashboard)."""
from __future__ import annotations

import json
import os
import sys

from kavach.provenance.keys import DEFAULT_KEY_DIR, SigningKey, TrustedKeys


def _print_run(res: dict) -> None:
    rep = res["report"]
    print(f"  OVERALL: {rep['overall_disposition']} (risk {rep['overall_risk_score']:.2f}), "
          f"{len(rep['findings'])} findings", file=sys.stderr)
    for k, v in rep["module_summaries"].items():
        print(f"  {k:22s} {v['disposition']}", file=sys.stderr)
    if res.get("scorecard"):
        s = res["scorecard"]["summary"]
        print(f"  SCORECARD: {s['detected']}/{s['planted_scenarios']} planted scenarios detected, "
              f"{s['false_alarms_on_clean_assets']} false alarms", file=sys.stderr)
    print(f"  -> {res['out_dir']}/report/assurance_report.html, {res['out_dir']}/bundle.zip", file=sys.stderr)
    print(json.dumps({"report_id": rep["report_id"], "overall_disposition": rep["overall_disposition"],
                      "out_dir": res["out_dir"], "bundle_key_id": res["manifest"]["key_id"],
                      "scorecard": (res.get("scorecard") or {}).get("summary")}, indent=2))


def _run_trust(run_dir: str, extra: list[str]) -> TrustedKeys:
    """Keys the run itself declares (bundle) plus any supplied: used to *display* decisions, not to vouch."""
    t = TrustedKeys.from_paths(extra) if extra else TrustedKeys()
    b = os.path.join(run_dir, "bundle.zip")
    if os.path.exists(b):
        import zipfile
        from cryptography.hazmat.primitives import serialization
        with zipfile.ZipFile(b) as z:
            for n in z.namelist():
                if n.startswith("keys/"):
                    t.add(serialization.load_pem_public_key(z.read(n)))
    return t


def dispatch(args, parser) -> int:
    if args.command == "lab":
        from kavach.lab.run import lab_assess
        key = SigningKey.load_or_create(args.key_dir or DEFAULT_KEY_DIR)
        _print_run(lab_assess(args.lab, args.out_dir, args.black_box, key=key))
        return 0

    if args.command == "assess":
        from kavach.governance.assess import AssessConfig
        from kavach.governance.run import write_run
        logs = []
        for item in args.log:
            lg, _, inp = item.partition("=")
            logs.append((lg, inp or args.inputs))
        cfg = AssessConfig(out_dir=args.out_dir, dataset=args.dataset, reference=args.reference,
                           approved_model=args.approved_model, trusted_model=args.trusted_model, models=args.model,
                           black_box=args.black_box, field_batches=args.field, logs=logs,
                           trusted_keys=args.trusted_keys, reexecute=args.reexecute)
        if logs and not args.trusted_keys:
            parser.error("--trusted-keys is required to verify inference logs")
        key = SigningKey.load_or_create(args.key_dir or DEFAULT_KEY_DIR)
        _print_run(write_run(cfg, key=key))
        return 0

    if args.command == "verify-bundle":
        from kavach.governance.bundle import verify_bundle
        res = verify_bundle(args.bundle, TrustedKeys.from_paths(args.trusted_keys) if args.trusted_keys else None)
        for n in res["notes"]:
            print(f"  note: {n}", file=sys.stderr)
        for p in res["problems"]:
            print(f"  PROBLEM: {p}", file=sys.stderr)
        print(f"  BUNDLE: {res['status']}", file=sys.stderr)
        print(json.dumps(res, indent=2))
        return 0 if res["status"] == "VALID" else 2

    if args.command == "signoff":
        from kavach.audit.trail import AuditLogger
        from kavach.governance.run import rebundle, rewrite_html
        from kavach.governance.signoff import effective_dispositions, record_decision
        with open(os.path.join(args.run_dir, "report", "assurance_report.json"), encoding="utf-8") as f:
            rep = json.load(f)
        analyst_key = SigningKey.load_or_create(args.key_dir or DEFAULT_KEY_DIR)
        audit = AuditLogger(os.path.join(args.run_dir, "audit"), key=analyst_key)
        e = record_decision(audit, rep, args.analyst, args.decision, args.reason, args.finding)
        trust = _run_trust(args.run_dir, args.trusted_keys)
        trust.add(analyst_key.public)
        eff = effective_dispositions(rep, audit.log_file, trust)
        card = None
        cp = os.path.join(args.run_dir, "report", "scorecard.json")
        if os.path.exists(cp):
            with open(cp, encoding="utf-8") as f:
                card = json.load(f)
        rewrite_html(args.run_dir, rep, card, eff)
        rebundle(args.run_dir, analyst_key)
        print(f"  recorded {e['payload']['kind']} #{e['sequence']} by {args.analyst} (key {analyst_key.key_id}); "
              f"effective overall: {eff['overall']}", file=sys.stderr)
        print(json.dumps(e, indent=2))
        return 0

    if args.command == "coverage":
        from kavach.governance.coverage import coverage_markdown
        text = coverage_markdown()
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(text + "\n")
            print(f"  coverage statement -> {args.out}", file=sys.stderr)
        else:
            print(text)
        return 0

    if args.command == "dashboard":
        from kavach.dashboard.app import create_app
        app = create_app(args.runs_dir, args.key_dir)
        print(f"  dashboard on http://{args.host}:{args.port}/ (runs: {os.path.abspath(args.runs_dir)})", file=sys.stderr)
        app.run(host=args.host, port=args.port, debug=False)
        return 0
    return 1
