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
    p_run.add_argument('--inference-image')

    # verify-audit
    p_audit = subparsers.add_parser('verify-audit', help="Verify cryptographically linked audit chain")

    # verify-provenance
    p_prov = subparsers.add_parser('verify-provenance', help="Verify inference provenance chain")

    # scan-data
    p_data = subparsers.add_parser('scan-data', help="Scan dataset integrity")
    p_data.add_argument('--dataset', required=True)

    # scan-model
    p_model = subparsers.add_parser('scan-model', help="Scan model integrity")
    p_model.add_argument('--model', required=True)
    p_model.add_argument('--reference-model')

    # scan-shift
    p_shift = subparsers.add_parser('scan-shift', help="Scan distribution shift")
    p_shift.add_argument('--reference-dataset', required=True)
    p_shift.add_argument('--operational-dataset', required=True)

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
        report = run_pipeline(args.dataset, args.model, args.operational_dataset, args.reference_model, args.inference_image)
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
        res = checker.evaluate_dataset(args.dataset)
        print(json.dumps(res, indent=4))

    elif args.command == 'scan-model':
        logger = AuditLogger()
        assessor = ModelIntegrityAssessor(logger)
        res = assessor.evaluate_model(args.model, args.reference_model)
        print(json.dumps(res, indent=4))

    elif args.command == 'scan-shift':
        logger = AuditLogger()
        analyzer = DistributionShiftAnalyzer(logger)
        res = analyzer.evaluate_shift(args.reference_dataset, args.operational_dataset)
        print(json.dumps(res, indent=4))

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
