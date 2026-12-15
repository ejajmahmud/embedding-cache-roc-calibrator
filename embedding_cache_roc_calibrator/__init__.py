"""Embedding Cache ROC Calibrator: ROC AUC, PR Pareto & cost-optimal semantic cache cutoff."""
from .core import (
    CalibrationReport,
    PairEmbeddingSample,
    RocCalibratorError,
    SimilaritySample,
    ThresholdMetrics,
    calibrate_from_embeddings,
    calibrate_semantic_cache,
    cosine_similarity,
)

__version__ = "0.1.0"
__all__ = [
    "CalibrationReport",
    "PairEmbeddingSample",
    "RocCalibratorError",
    "SimilaritySample",
    "ThresholdMetrics",
    "calibrate_from_embeddings",
    "calibrate_semantic_cache",
    "cosine_similarity",
]
