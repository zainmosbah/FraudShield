# -*- coding: utf-8 -*-
"""Command-line entry point for the complete fraud-detection pipeline.

Usage
-----
    python run_pipeline.py
    python run_pipeline.py --quick          # smaller search for a fast smoke run
    python run_pipeline.py --no-time-experiment --no-explainability
    python run_pipeline.py --candidates lr_baseline,xgb_class_weight
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

# Allow running as a plain script from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import DEFAULT_CONFIG
from src.train import run_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true",
                        help="Reduce CV folds and search iterations for a fast run.")
    parser.add_argument("--candidates", type=str, default=None,
                        help="Comma-separated candidate keys (default: all available).")
    parser.add_argument("--cv-folds", type=int, default=None)
    parser.add_argument("--search-folds", type=int, default=None)
    parser.add_argument("--search-iter", type=int, default=None)
    parser.add_argument("--no-time-experiment", action="store_true")
    parser.add_argument("--no-explainability", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = DEFAULT_CONFIG
    overrides = {}
    if args.quick:
        overrides.update(cv_folds=3, search_folds=2, search_iter=2)
    if args.cv_folds:
        overrides["cv_folds"] = args.cv_folds
    if args.search_folds:
        overrides["search_folds"] = args.search_folds
    if args.search_iter:
        overrides["search_iter"] = args.search_iter
    if overrides:
        config = dataclasses.replace(config, **overrides)

    candidate_keys = None
    if args.candidates:
        candidate_keys = [c.strip() for c in args.candidates.split(",") if c.strip()]

    run_pipeline(
        config=config,
        candidate_keys=candidate_keys,
        run_time_experiment=not args.no_time_experiment,
        run_explainability=not args.no_explainability,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
