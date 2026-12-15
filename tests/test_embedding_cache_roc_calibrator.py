"""Unit tests for embedding_cache_roc_calibrator."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from embedding_cache_roc_calibrator import (
    PairEmbeddingSample,
    RocCalibratorError,
    SimilaritySample,
    calibrate_from_embeddings,
    calibrate_semantic_cache,
)
from embedding_cache_roc_calibrator.cli import main


class TestEmbeddingCacheRocCalibrator(unittest.TestCase):
    def test_perfect_separation_roc_auc_and_cost_cutoff(self) -> None:
        samples = [
            SimilaritySample("p1", 0.96, True),
            SimilaritySample("p2", 0.91, True),
            SimilaritySample("p3", 0.88, True),
            SimilaritySample("n1", 0.72, False),
            SimilaritySample("n2", 0.60, False),
            SimilaritySample("n3", 0.45, False),
        ]
        rep = calibrate_semantic_cache(samples, fp_cost=5.0, fn_cost=1.0)
        self.assertAlmostEqual(rep.roc_auc, 1.0)
        self.assertAlmostEqual(rep.optimal_by_f1.f1, 1.0)
        self.assertGreater(rep.optimal_by_cost.threshold, 0.72)
        self.assertLessEqual(rep.optimal_by_cost.threshold, 0.88)
        self.assertGreaterEqual(len(rep.pareto_frontier), 1)

    def test_from_embeddings_and_errors(self) -> None:
        pairs = [
            PairEmbeddingSample("p1", (1.0, 0.1), (0.99, 0.12), True),
            PairEmbeddingSample("p2", (0.8, 0.6), (0.81, 0.59), True),
            PairEmbeddingSample("n1", (1.0, 0.0), (0.0, 1.0), False),
            PairEmbeddingSample("n2", (1.0, 0.0), (-1.0, 0.0), False),
        ]
        rep = calibrate_from_embeddings(pairs)
        self.assertAlmostEqual(rep.roc_auc, 1.0)

        with self.assertRaises(RocCalibratorError):
            calibrate_semantic_cache([])
        with self.assertRaises(RocCalibratorError):
            calibrate_semantic_cache([SimilaritySample("only_pos", 0.9, True)])
        with self.assertRaises(RocCalibratorError):
            calibrate_from_embeddings([PairEmbeddingSample("bad", (1.0,), (1.0, 2.0), True)])

    def test_cli_demo_and_error(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertEqual(out["status"], "ok")
        self.assertGreater(out["report"]["roc_auc"], 0.9)

        err = io.StringIO()
        with redirect_stderr(err):
            bad_rc = main(["--demo", "--fp-cost", "-1"])
        self.assertEqual(bad_rc, 1)


if __name__ == "__main__":
    unittest.main()
