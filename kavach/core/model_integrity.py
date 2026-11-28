"""Model integrity entry point used by the pipeline and CLI.

The implementation lives in :mod:`kavach.model_integrity`. The v1 heuristic
"trigger sensitivity screening" (hard-coded outputs) has been removed: every
result now comes from actually loading and executing the model.
"""
from __future__ import annotations

from kavach.model_integrity import ModelAssessment, assess_model


class ModelIntegrityAssessor:
    def __init__(self, audit_logger=None):
        self.audit_logger = audit_logger

    def assess(self, model_path, reference_path=None, battery_dir=None, **kwargs) -> ModelAssessment:
        return assess_model(model_path, reference_path, battery_dir, audit_logger=self.audit_logger, **kwargs)

    def evaluate_model(self, model_path, reference_path=None, battery_dir=None, **kwargs) -> dict:
        """Dict form for the (pre-Phase-5) pipeline: findings are schema ``Finding`` dumps."""
        return self.assess(model_path, reference_path, battery_dir, **kwargs).to_dict()
