"""Data integrity entry point used by the pipeline and CLI.

The implementation lives in :mod:`kavach.data_integrity`. The v1 checker (dataset-level findings, a
label-flip rule that missed attacks and a crude contributor ratio) has been replaced by sample-level
detectors with Bayesian source-level aggregation.
"""
from __future__ import annotations

from kavach.data_integrity import DataAssessment, assess_dataset


class DataIntegrityChecker:
    def __init__(self, audit_logger=None):
        self.audit_logger = audit_logger

    def assess(self, dataset_path, trusted_model=None, reference_path=None, **kwargs) -> DataAssessment:
        return assess_dataset(dataset_path, trusted_model, reference_path, audit_logger=self.audit_logger, **kwargs)

    def evaluate_dataset(self, dataset_path, trusted_model=None, reference_path=None, **kwargs) -> dict:
        """Dict form for the (pre-Phase-5) pipeline: findings are schema ``Finding`` dumps."""
        return self.assess(dataset_path, trusted_model, reference_path, **kwargs).to_dict()
