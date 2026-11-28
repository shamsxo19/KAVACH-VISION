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
    p_prov = subparsers.add_parser('verify-provenance', help="Verify inference provenance chain")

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

    # schema
    p_schema = subparsers.add_parser('schema', help="Print the assurance-report JSON Schema")
    p_schema.add_argument('--out', help="Write to file instead of stdout")

    args = parser.parse_args()

    print("=" * 60, file=sys.stderr)
    print(" KAVACH-VISION - Computer Vision Integrity Assurance Framework ", file=sys.stderr)
    print("=" * 60, file=sys.stderr)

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
        tracker = ProvenanceTracker(logger)
        res = tracker.verify_provenance_chain()
        print(json.dumps(res, indent=4))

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
