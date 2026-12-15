"""CLI entrypoint for embedding-cache-roc-calibrator."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import RocCalibratorError, SimilaritySample, calibrate_semantic_cache


def _demo_samples() -> List[SimilaritySample]:
    positives = [0.97, 0.94, 0.92, 0.91, 0.89, 0.87, 0.85, 0.81]
    negatives = [0.83, 0.78, 0.74, 0.69, 0.64, 0.58, 0.51, 0.42]
    out: List[SimilaritySample] = []
    for i, s in enumerate(positives):
        out.append(SimilaritySample(f"pos_{i}", s, True))
    for i, s in enumerate(negatives):
        out.append(SimilaritySample(f"neg_{i}", s, False))
    return out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="embedding-cache-roc-calibrator",
        description="Calibrate semantic prompt cache cosine thresholds via ROC/PR Pareto sweeps.",
    )
    parser.add_argument("--samples-file", default=None, help="JSON file of {pair_id, similarity, is_paraphrase}")
    parser.add_argument("--fp-cost", type=float, default=3.0, help="Cost weight for false-positive cache hits")
    parser.add_argument("--fn-cost", type=float, default=1.0, help="Cost weight for false-negative cache misses")
    parser.add_argument("--demo", action="store_true", help="Run built-in semantic cache ROC calibration demo")
    args = parser.parse_args(argv)

    try:
        if args.samples_file:
            raw = json.loads(Path(args.samples_file).read_text(encoding="utf-8"))
            samples = [
                SimilaritySample(
                    pair_id=str(item["pair_id"]),
                    similarity=float(item["similarity"]),
                    is_paraphrase=bool(item["is_paraphrase"]),
                )
                for item in raw
            ]
        else:
            samples = _demo_samples()

        report = calibrate_semantic_cache(samples, fp_cost=args.fp_cost, fn_cost=args.fn_cost)
        print(json.dumps({"status": "ok", "report": report.to_dict()}, indent=2))
        return 0
    except (RocCalibratorError, OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "error", "message": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
