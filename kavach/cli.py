import argparse
import sys
import json
import os
from kavach.pipeline import run_pipeline
from kavach.audit.trail import AuditLogger
from kavach.core.inference_provenance import ProvenanceTracker
from kavach.core.data_integrity import DataIntegrityChecker
from kavach.core.model_integrity import ModelIntegrityAssessor
from kavach.core.distribution_shift import DistributionShiftAnalyzer

def main():
    parser = argparse.ArgumentParser(description="KAVACH-VISION: Trustworthy Computer Vision Integrity Assurance")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # run-pipeline
    p_run = subparsers.add_parser('run-pipeline', help="Run full pipeline")
    p_run.add_argument('--dataset', required=True)
    p_run.add_argument('--model', required=True)
    p_run.add_argument('--operational-dataset')
    p_run.add_argument('--reference-model')
    p_run.add_argument('--reference-battery', help="Trusted labelled COCO/YOLO set for behavioural checks")
    p_run.add_argument('--inference-image')
    p_run.add_argument('--trusted-model', help="Approved model for data-integrity embeddings (defaults to --reference-model)")

    # verify-audit
    p_audit = subparsers.add_parser('verify-audit', help="Verify cryptographically linked audit chain")

    # verify-provenance
    p_prov = subparsers.add_parser('verify-provenance', help="Verify signed inference logs against the actual files")
    p_prov.add_argument('--log', nargs='+', help="Log(s) written by 'kavach infer' (default: the pipeline's chain)")
    p_prov.add_argument('--trusted-keys', nargs='+', help="Public key file(s) or directories (*.pub.pem)")
    p_prov.add_argument('--inputs', help="Dataset / image folder the records refer to (re-hash inputs)")
    p_prov.add_argument('--approved-model', help="Approved model: the records' model digest must be one of its files")
    p_prov.add_argument('--reexecute', help="Model file to re-run on every input and compare outputs")
    p_prov.add_argument('--anchor', help="Signed chain-head anchor (default: <log>.anchor.json if present)")
    p_prov.add_argument('--out', help="Write the JSON result(s) to this file")

    # infer
    p_inf = subparsers.add_parser('infer', help="Run a model and write signed, hash-chained provenance records")
    p_inf.add_argument('--model', required=True)
    p_inf.add_argument('--inputs', required=True, help="COCO / YOLO dataset (per object) or image folder (per image)")
    p_inf.add_argument('--log', required=True, help="Output JSONL log (anchor written next to it)")
    p_inf.add_argument('--key-dir', help="Signing key directory (default: $KAVACH_KEY_DIR or ~/.kavach/provenance_keys)")
    p_inf.add_argument('--checkpoint-every', type=int, default=50)
    p_inf.add_argument('--limit', type=int)

    # keygen
    p_key = subparsers.add_parser('keygen', help="Create an Ed25519 provenance signing key (set KAVACH_KEY_PASSPHRASE to encrypt)")
    p_key.add_argument('--key-dir', required=True)

    # scan-data
    p_data = subparsers.add_parser('scan-data', help="Scan a contributed COCO/YOLO dataset (per-sample + per-source)")
    p_data.add_argument('--dataset', required=True)
    p_data.add_argument('--trusted-model', help="Approved model used for embeddings and label checks (optional)")
    p_data.add_argument('--reference', help="Trusted labelled COCO/YOLO set: reference distribution and baseline")
    p_data.add_argument('--black-box', action='store_true', help="Use the trusted model as query-only (logits)")
    p_data.add_argument('--evidence-dir', default='evidence', help="Where trigger evidence images are written")
    p_data.add_argument('--out', help="Write the JSON result to this file")

    # scan-model
    p_model = subparsers.add_parser('scan-model', help="Scan model integrity (TorchScript, ONNX or state_dict)")
    p_model.add_argument('--model', required=True)
    p_model.add_argument('--reference-model', help="Approved model to compare against")
    p_model.add_argument('--reference-battery', help="Trusted labelled COCO/YOLO dataset (reference battery)")
    p_model.add_argument('--black-box', action='store_true', help="Force query-only access (demonstrates fallback)")
    p_model.add_argument('--preprocessing', help="JSON file with the preprocessing config (overrides the model card)")
    p_model.add_argument('--classes', help="Comma-separated class names (overrides the model card)")
    p_model.add_argument('--architecture', help="Registered architecture name for a bare state_dict")
    p_model.add_argument('--evidence-dir', default='evidence', help="Where reconstructed-trigger images are written")
    p_model.add_argument('--out', help="Write the JSON result to this file")

    # scan-shift
    p_shift = subparsers.add_parser('scan-shift', help="Test an operational batch against the reference distribution")
    p_shift.add_argument('--reference-dataset', required=True, help="Declared reference distribution (images)")
    p_shift.add_argument('--operational-dataset', required=True, nargs='+', help="One or more operational batches")
    p_shift.add_argument('--out', help="Write the JSON result(s) to this file")

    # lab build
    p_lab = subparsers.add_parser('lab', help="Reproducible attack lab (datasets, models, field batches)")
    lab_sub = p_lab.add_subparsers(dest="lab_command", required=True)
    p_lab_build = lab_sub.add_parser('build', help="Generate all lab artifacts with known ground truth")
    p_lab_build.add_argument('--out', default='lab_data')
    p_lab_build.add_argument('--seed', type=int, default=7)
    p_lab_assess = lab_sub.add_parser('assess', help="Assess the whole lab and score it against the ground truth")
    p_lab_assess.add_argument('--lab', default='lab_data')
    p_lab_assess.add_argument('--out-dir', default='runs/lab')
    p_lab_assess.add_argument('--black-box', action='store_true')
    p_lab_assess.add_argument('--key-dir', help="Signing key directory (default: $KAVACH_KEY_DIR)")

    # assess (governance)
    p_as = subparsers.add_parser('assess', help="Run every configured module and write a signed assurance run")
    p_as.add_argument('--out-dir', required=True)
    p_as.add_argument('--dataset', help="Contributed COCO/YOLO dataset")
    p_as.add_argument('--reference', help="Trusted labelled set: reference battery and declared distribution")
    p_as.add_argument('--approved-model', help="Approved model (reference for models, provenance binding)")
    p_as.add_argument('--trusted-model', help="Model for data-integrity features (default: --approved-model)")
    p_as.add_argument('--model', nargs='*', default=[], help="Candidate model(s) to vet")
    p_as.add_argument('--black-box', action='store_true')
    p_as.add_argument('--field', nargs='*', default=[], help="Operational batch(es) for the shift module")
    p_as.add_argument('--log', nargs='*', default=[], help="Inference log(s); use LOG=INPUTS_DIR to give each its inputs")
    p_as.add_argument('--inputs', help="Default inputs directory for the logs")
    p_as.add_argument('--trusted-keys', nargs='*', default=[])
    p_as.add_argument('--reexecute', action='store_true', help="Re-run the approved model on logged inputs")
    p_as.add_argument('--key-dir', help="Signing key for the audit chain and bundle")

    p_vb = subparsers.add_parser('verify-bundle', help="Verify a signed evidence bundle offline")
    p_vb.add_argument('bundle')
    p_vb.add_argument('--trusted-keys', nargs='*', default=[])

    p_so = subparsers.add_parser('signoff', help="Record an analyst sign-off / override in a run's audit chain")
    p_so.add_argument('--run-dir', required=True)
    p_so.add_argument('--decision', required=True, choices=["ACCEPT", "REVIEW", "QUARANTINE"])
    p_so.add_argument('--analyst', required=True)
    p_so.add_argument('--reason', required=True)
    p_so.add_argument('--finding', help="Finding ID (omit for the overall disposition)")
    p_so.add_argument('--key-dir', help="The analyst's signing key directory")
    p_so.add_argument('--trusted-keys', nargs='*', default=[], help="Keys trusted when re-rendering the report")

    p_cov = subparsers.add_parser('coverage', help="Write the generated coverage statement (Markdown)")
    p_cov.add_argument('--out')

    from kavach.bench.cli import add_parser as _bench_parser
    _bench_parser(subparsers)

    p_dash = subparsers.add_parser('dashboard', help="Local analyst dashboard over a directory of runs")
    p_dash.add_argument('--runs-dir', default='runs')
    p_dash.add_argument('--host', default='127.0.0.1')
    p_dash.add_argument('--port', type=int, default=8050)
    p_dash.add_argument('--key-dir', help="Analyst signing key used for sign-offs")

    # schema
    p_schema = subparsers.add_parser('schema', help="Print the assurance-report JSON Schema")
    p_schema.add_argument('--out', help="Write to file instead of stdout")

    args = parser.parse_args()

    print("=" * 60, file=sys.stderr)
    print(" KAVACH-VISION - Computer Vision Integrity Assurance Framework ", file=sys.stderr)
    print("=" * 60, file=sys.stderr)

    if args.command == "bench":
        from kavach.bench.cli import dispatch as _bench
        sys.exit(_bench(args))

    if args.command in ("assess", "verify-bundle", "signoff", "coverage", "dashboard") or (
            args.command == "lab" and args.lab_command == "assess"):
        from kavach.governance.cli import dispatch
        sys.exit(dispatch(args, parser))

    if args.command == 'run-pipeline':
        report = run_pipeline(args.dataset, args.model, args.operational_dataset, args.reference_model,
                              args.inference_image, reference_battery_path=args.reference_battery,
                              trusted_model_path=args.trusted_model)
        print(json.dumps(report, indent=4))
        
    elif args.command == 'verify-audit':
        logger = AuditLogger()
        res = logger.verify_chain()
        print(json.dumps(res, indent=4))

    elif args.command == 'verify-provenance':
        logger = AuditLogger()
        if not args.log:
            tracker = ProvenanceTracker(logger)
            print(json.dumps(tracker.verify_provenance_chain(), indent=4))
        else:
            from kavach.provenance import TrustedKeys, verify_logs
            from kavach.provenance.keys import DEFAULT_KEY_DIR
            trusted = TrustedKeys.from_paths(args.trusted_keys or [DEFAULT_KEY_DIR])
            if not trusted.keys:
                parser.error("no trusted public keys found (use --trusted-keys)")
            results = verify_logs(args.log, trusted, inputs_root=args.inputs, approved_model=args.approved_model,
                                  reexecute_model=args.reexecute, anchor=args.anchor or "auto", audit_logger=logger)
            for r in results:
                print(f"  {r.log:24s} {r.verdict:10s} {r.disposition.value:10s} records={r.stats.get('records', 0):4d} "
                      f"{', '.join(sorted(r.categories)) or '-'}", file=sys.stderr)
            text = json.dumps([r.to_dict() for r in results] if len(results) > 1 else results[0].to_dict(), indent=2)
            if args.out:
                with open(args.out, "w") as f:
                    f.write(text + "\n")
            else:
                print(text)
            if any(r.verdict != "valid" for r in results):
                sys.exit(2)

    elif args.command == 'infer':
        from kavach.provenance import SigningKey, run_inference
        from kavach.provenance.keys import DEFAULT_KEY_DIR
        key = SigningKey.load_or_create(args.key_dir or DEFAULT_KEY_DIR)
        res = run_inference(args.model, args.inputs, args.log, key, checkpoint_every=args.checkpoint_every,
                            limit=args.limit)
        print(f"  {res['records']} signed records -> {args.log} (key {res['key_id']}, stream {res['stream_id'][:12]})",
              file=sys.stderr)
        print(json.dumps(res, indent=2))

    elif args.command == 'keygen':
        from kavach.provenance import SigningKey
        from kavach.provenance.keys import PRIVATE_NAME
        if os.path.exists(os.path.join(args.key_dir, PRIVATE_NAME)):
            parser.error(f"{args.key_dir} already holds a signing key; refusing to overwrite it")
        k = SigningKey.generate()
        priv, pub = k.save(args.key_dir)
        print(json.dumps({"key_id": k.key_id, "private_key": priv, "public_key": pub,
                          "encrypted": bool(os.environ.get("KAVACH_KEY_PASSPHRASE"))}, indent=2))

    elif args.command == 'scan-data':
        logger = AuditLogger()
        checker = DataIntegrityChecker(logger)
        res = checker.assess(args.dataset, args.trusted_model, args.reference, force_black_box=args.black_box,
                             evidence_dir=args.evidence_dir)
        for c in res.capabilities:
            print(f"  [{c.status:11s}] {c.capability:24s} {c.detail}", file=sys.stderr)
        for s in res.source_risk:
            print(f"  {s.contributor:22s} {s.disposition.value:10s} risk={s.risk_score:.2f} "
                  f"{', '.join(s.attack_classes) or '-'}", file=sys.stderr)
        print(f"  DATASET: {res.disposition.value} ({len(res.findings)} findings)", file=sys.stderr)
        text = json.dumps(res.to_dict(), indent=2)
        if args.out:
            with open(args.out, "w") as f:
                f.write(text + "\n")
        else:
            print(text)

    elif args.command == 'scan-model':
        logger = AuditLogger()
        assessor = ModelIntegrityAssessor(logger)
        pre = None
        if args.preprocessing:
            with open(args.preprocessing) as f:
                pre = json.load(f)
        res = assessor.assess(args.model, args.reference_model, args.reference_battery,
                              force_black_box=args.black_box, evidence_dir=args.evidence_dir, preprocessing=pre,
                              classes=args.classes.split(",") if args.classes else None,
                              architecture=args.architecture)
        for c in res.capabilities:
            print(f"  [{c.status:11s}] {c.capability:26s} ({c.access_level.value if c.access_level else '-'}) {c.detail}",
                  file=sys.stderr)
        for fd in res.findings:
            print(f"  {fd.severity.value:8s} {fd.disposition.value:10s} conf={fd.confidence:.2f} {fd.title}", file=sys.stderr)
        print(f"  VERDICT: {res.verdict} -> {res.disposition.value} (confidence {res.confidence:.2f}, "
              f"access {res.model['access_level']})", file=sys.stderr)
        text = json.dumps(res.to_dict(), indent=2)
        if args.out:
            with open(args.out, "w") as f:
                f.write(text + "\n")
        else:
            print(text)

    elif args.command == 'scan-shift':
        logger = AuditLogger()
        analyzer = DistributionShiftAnalyzer(logger)
        results = []
        for batch in args.operational_dataset:
            r = analyzer.assess(args.reference_dataset, batch)
            names = ", ".join(r.condition_names) or "-"
            print(f"  {r.batch['name']:16s} {r.verdict:24s} {r.disposition.value:10s} p={r.shift_p_value:.4f} "
                  f"conditions: {names}; affected files: {len(r.affected_files)}", file=sys.stderr)
            results.append(r.to_dict())
        text = json.dumps(results[0] if len(results) == 1 else results, indent=2)
        if args.out:
            with open(args.out, "w") as f:
                f.write(text + "\n")
        else:
            print(text)

    elif args.command == 'lab':
        from kavach.lab.build import build_lab
        build_lab(args.out, seed=args.seed)

    elif args.command == 'schema':
        from kavach.schema import report_json_schema
        text = json.dumps(report_json_schema(), indent=2)
        if args.out:
            with open(args.out, "w") as f:
                f.write(text + "\n")
            print(f"Schema written to {args.out}")
        else:
            print(text)

if __name__ == "__main__":
    main()
