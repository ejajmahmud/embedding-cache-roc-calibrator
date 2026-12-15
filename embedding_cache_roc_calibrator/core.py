"""Core ROC/PR threshold sweep, AUC integration, Pareto frontier & cache cutoff optimizer."""
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


class RocCalibratorError(ValueError):
    """Raised on invalid embedding pairs, missing label classes, or invalid cost weights."""


@dataclass(frozen=True)
class SimilaritySample:
    """Labeled prompt pair with precomputed cosine similarity."""

    pair_id: str
    similarity: float
    is_paraphrase: bool


@dataclass(frozen=True)
class PairEmbeddingSample:
    """Labeled prompt pair represented by two embedding vectors."""

    pair_id: str
    vec_a: Tuple[float, ...]
    vec_b: Tuple[float, ...]
    is_paraphrase: bool


@dataclass(frozen=True)
class ThresholdMetrics:
    """Confusion matrix and operating point metrics at a single cosine threshold."""

    threshold: float
    tp: int
    fp: int
    fn: int
    tn: int
    tpr: float
    fpr: float
    precision: float
    recall: float
    f1: float
    youden_j: float
    weighted_cost: float

    def to_dict(self) -> Dict[str, object]:
        return {
            "threshold": round(self.threshold, 4),
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "tpr": round(self.tpr, 4),
            "fpr": round(self.fpr, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "youden_j": round(self.youden_j, 4),
            "weighted_cost": round(self.weighted_cost, 4),
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Complete ROC, PR, Pareto, and optimal threshold calibration summary."""

    sample_count: int
    positive_count: int
    negative_count: int
    roc_auc: float
    pr_auc: float
    optimal_by_f1: ThresholdMetrics
    optimal_by_youden: ThresholdMetrics
    optimal_by_cost: ThresholdMetrics
    pareto_frontier: Tuple[ThresholdMetrics, ...]
    sweep: Tuple[ThresholdMetrics, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "sample_count": self.sample_count,
            "positive_count": self.positive_count,
            "negative_count": self.negative_count,
            "roc_auc": round(self.roc_auc, 4),
            "pr_auc": round(self.pr_auc, 4),
            "optimal_by_f1": self.optimal_by_f1.to_dict(),
            "optimal_by_youden": self.optimal_by_youden.to_dict(),
            "optimal_by_cost": self.optimal_by_cost.to_dict(),
            "pareto_frontier": [p.to_dict() for p in self.pareto_frontier],
        }


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two embedding vectors."""
    if not a or len(a) != len(b):
        raise RocCalibratorError(f"Embedding dimension mismatch or empty vector: {len(a)} vs {len(b)}.")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def _trapezoid_auc(xs: Sequence[float], ys: Sequence[float]) -> float:
    pairs = sorted(zip(xs, ys), key=lambda p: (p[0], p[1]))
    area = 0.0
    for i in range(1, len(pairs)):
        dx = pairs[i][0] - pairs[i - 1][0]
        area += 0.5 * dx * (pairs[i][1] + pairs[i - 1][1])
    return max(0.0, min(1.0, area))


def _evaluate_threshold(
    samples: Sequence[SimilaritySample],
    threshold: float,
    fp_cost: float,
    fn_cost: float,
) -> ThresholdMetrics:
    tp = fp = fn = tn = 0
    for s in samples:
        pred = s.similarity >= threshold
        if pred and s.is_paraphrase:
            tp += 1
        elif pred and not s.is_paraphrase:
            fp += 1
        elif not pred and s.is_paraphrase:
            fn += 1
        else:
            tn += 1

    pos = tp + fn
    neg = fp + tn
    tpr = tp / pos if pos > 0 else 0.0
    fpr = fp / neg if neg > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tpr
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    youden = tpr - fpr
    cost = (fp_cost * fp + fn_cost * fn) / len(samples)
    return ThresholdMetrics(
        threshold=threshold,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        tpr=tpr,
        fpr=fpr,
        precision=precision,
        recall=recall,
        f1=f1,
        youden_j=youden,
        weighted_cost=cost,
    )


def _pareto_pr_frontier(points: Sequence[ThresholdMetrics]) -> Tuple[ThresholdMetrics, ...]:
    """Return non-dominated operating points on (precision, recall)."""
    frontier: List[ThresholdMetrics] = []
    for cand in points:
        dominated = any(
            (other.precision >= cand.precision and other.recall >= cand.recall)
            and (other.precision > cand.precision or other.recall > cand.recall)
            for other in points
        )
        if not dominated:
            # Deduplicate identical (precision, recall) points, keeping highest threshold
            if not any(
                abs(f.precision - cand.precision) < 1e-9 and abs(f.recall - cand.recall) < 1e-9
                for f in frontier
            ):
                frontier.append(cand)
    frontier.sort(key=lambda m: m.recall)
    return tuple(frontier)


def calibrate_semantic_cache(
    samples: Sequence[SimilaritySample],
    fp_cost: float = 3.0,
    fn_cost: float = 1.0,
    num_grid_steps: int = 41,
) -> CalibrationReport:
    """Sweep thresholds over labeled similarity pairs and compute ROC/PR & optimal cutoffs."""
    if not samples:
        raise RocCalibratorError("samples cannot be empty.")
    if fp_cost < 0.0 or fn_cost < 0.0 or (fp_cost == 0.0 and fn_cost == 0.0):
        raise RocCalibratorError("fp_cost and fn_cost must be non-negative and not both zero.")
    if num_grid_steps < 5:
        raise RocCalibratorError("num_grid_steps must be >= 5.")

    pos = sum(1 for s in samples if s.is_paraphrase)
    neg = len(samples) - pos
    if pos == 0 or neg == 0:
        raise RocCalibratorError("Calibration requires both paraphrase and non-paraphrase samples.")

    scores = sorted({round(s.similarity, 6) for s in samples})
    grid = [i / (num_grid_steps - 1) for i in range(num_grid_steps)]
    thresholds = sorted({0.0, 1.0001} | set(scores) | set(grid))

    sweep = tuple(_evaluate_threshold(samples, t, fp_cost, fn_cost) for t in thresholds)

    roc_auc = _trapezoid_auc([m.fpr for m in sweep], [m.tpr for m in sweep])
    pr_auc = _trapezoid_auc([m.recall for m in sweep], [m.precision for m in sweep])

    best_f1 = max(sweep, key=lambda m: (m.f1, -m.fp, m.threshold))
    best_youden = max(sweep, key=lambda m: (m.youden_j, m.f1, m.threshold))
    best_cost = min(sweep, key=lambda m: (m.weighted_cost, -m.f1, -m.threshold))
    pareto = _pareto_pr_frontier(sweep)

    return CalibrationReport(
        sample_count=len(samples),
        positive_count=pos,
        negative_count=neg,
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        optimal_by_f1=best_f1,
        optimal_by_youden=best_youden,
        optimal_by_cost=best_cost,
        pareto_frontier=pareto,
        sweep=sweep,
    )


def calibrate_from_embeddings(
    pairs: Sequence[PairEmbeddingSample],
    fp_cost: float = 3.0,
    fn_cost: float = 1.0,
) -> CalibrationReport:
    """Compute cosine similarities for raw embedding pairs and run ROC calibration."""
    if not pairs:
        raise RocCalibratorError("pairs cannot be empty.")
    sim_samples = [
        SimilaritySample(
            pair_id=p.pair_id,
            similarity=cosine_similarity(p.vec_a, p.vec_b),
            is_paraphrase=p.is_paraphrase,
        )
        for p in pairs
    ]
    return calibrate_semantic_cache(sim_samples, fp_cost=fp_cost, fn_cost=fn_cost)
