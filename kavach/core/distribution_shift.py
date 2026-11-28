"""Distribution-shift entry point used by the pipeline and CLI.

The implementation lives in :mod:`kavach.distribution_shift`. The v1 analyser (6 colour moments,
Mahalanobis distance and an uncalibrated fixed-divisor score) has been replaced by a calibrated
permutation test, factor-level characterisation and a drift-vs-manipulation decision.
"""
from __future__ import annotations

from kavach.distribution_shift import ShiftAssessment, assess_shift


class DistributionShiftAnalyzer:
    def __init__(self, audit_logger=None):
        self.audit_logger = audit_logger

    def assess(self, reference_dataset_path, operational_dataset_path, **kwargs) -> ShiftAssessment:
        return assess_shift(reference_dataset_path, operational_dataset_path, audit_logger=self.audit_logger, **kwargs)

    def evaluate_shift(self, reference_dataset_path, operational_dataset_path, **kwargs) -> dict:
        """Dict form for the (pre-Phase-5) pipeline: findings are schema ``Finding`` dumps."""
        return self.assess(reference_dataset_path, operational_dataset_path, **kwargs).to_dict()
