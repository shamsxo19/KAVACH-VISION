import sys
import time
import os
from kavach.audit.trail import AuditLogger
from kavach.core.data_integrity import DataIntegrityChecker
from kavach.core.model_integrity import ModelIntegrityAssessor
from kavach.core.inference_provenance import ProvenanceTracker
from kavach.core.distribution_shift import DistributionShiftAnalyzer
from kavach.core.risk import RiskEngine

def run_pipeline(
    dataset_path, 
    model_path, 
    operational_dataset_path=None, 
    reference_model_path=None,
    inference_image_path=None,
    preproc_config=None,
    infer_config=None,
    reference_battery_path=None,
    force_black_box=False,
    trusted_model_path=None,
):
    logger = AuditLogger()
    print("[*] Initializing KAVACH-VISION Assurance Pipeline...", file=sys.stderr)
    
    # 1. Training-Data Integrity
    data_checker = DataIntegrityChecker(logger)
    data_report = data_checker.evaluate_dataset(dataset_path, trusted_model_path or reference_model_path,
                                                reference_battery_path, force_black_box=force_black_box)
    
    # 2. Model Integrity
    model_assessor = ModelIntegrityAssessor(logger)
    model_report = model_assessor.evaluate_model(model_path, reference_path=reference_model_path,
                                                 battery_dir=reference_battery_path, force_black_box=force_black_box)
    
    # 3. Distribution Shift
    shift_report = {"status": "NOT_ASSESSED", "findings": []}
    if operational_dataset_path and os.path.exists(operational_dataset_path):
        shift_detector = DistributionShiftAnalyzer(logger)
        # the declared reference distribution is the trusted reference battery when one is given
        shift_report = shift_detector.evaluate_shift(reference_battery_path or dataset_path, operational_dataset_path)
    
    # 4. Inference Provenance
    prov_record = None
    if inference_image_path and os.path.exists(inference_image_path):
        from PIL import Image
        from kavach.models.loader import load_model
        from kavach.provenance.infer import predict_one
        provenance_tracker = ProvenanceTracker(logger)
        h = load_model(model_path)
        with Image.open(inference_image_path) as im:
            output = predict_one(h, im.convert("RGB"), None)  # real model output on the whole image
        prov_record = provenance_tracker.create_provenance_record(
            image_path=inference_image_path,
            model_path=model_path,
            output_data=output,
            preproc_config=preproc_config or h.preprocessing,
            infer_config=infer_config or {"runtime": h.format, "batch_size": 1, "precision": "fp32"},
        )
    
    # 5. Risk Engine
    all_findings = []
    all_findings.extend(data_report.get("findings", []))
    all_findings.extend(model_report.get("findings", []))
    all_findings.extend(shift_report.get("findings", []))
    
    risk_engine = RiskEngine(logger)
    risk_report = risk_engine.evaluate(all_findings)
    
    # 6. Analyst-Facing Assurance
    final_report = {
        "dataset_integrity": data_report,
        "model_integrity": model_report,
        "distribution_shift": shift_report,
        "sample_provenance_record": prov_record,
        "risk_evaluation": risk_report
    }
    
    return final_report
