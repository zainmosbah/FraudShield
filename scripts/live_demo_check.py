# -*- coding: utf-8 -*-
"""Live-deployment consistency check.

Scores a random sample of held-out transactions through the exact inference
path used by the Streamlit app and compares the result with the offline
predictions saved by the training pipeline.

Usage::

    python scripts/live_demo_check.py --n 200
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import FEATURES, TARGET, DEFAULT_CONFIG  # noqa: E402
from src.evaluation import classification_metrics  # noqa: E402
from src.predict import FraudPredictor  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=200, help="Number of test rows to score")
    parser.add_argument("--seed", type=int, default=123, help="Sampling seed")
    args = parser.parse_args()

    offline_path = DEFAULT_CONFIG.reports_dir / "final_test_predictions.csv"
    if not offline_path.exists():
        print("Offline predictions not found. Run `python run_pipeline.py` first.")
        return 1

    predictor = FraudPredictor.from_file(DEFAULT_CONFIG.model_path)
    offline_full = pd.read_csv(offline_path)
    # Stratified sample so the live check includes fraud cases, not only legit rows.
    n_fraud = min(args.n // 2, int((offline_full[TARGET] == 1).sum()))
    n_legit = min(args.n - n_fraud, int((offline_full[TARGET] == 0).sum()))
    fraud_rows = offline_full[offline_full[TARGET] == 1].sample(n_fraud, random_state=args.seed)
    legit_rows = offline_full[offline_full[TARGET] == 0].sample(n_legit, random_state=args.seed)
    offline = pd.concat([fraud_rows, legit_rows]).sample(
        frac=1.0, random_state=args.seed
    ).reset_index(drop=True)
    live = predictor.predict(offline[FEATURES])

    diff = np.abs(
        live["fraud_probability"].to_numpy() - offline["fraud_probability"].to_numpy()
    )
    decisions_match = bool(
        (live["decision"].to_numpy() == offline["decision"].to_numpy()).all()
    )
    metrics = classification_metrics(
        offline[TARGET].astype(int),
        live["fraud_probability"].to_numpy(),
        threshold=predictor.threshold,
        cost_fn=predictor.metadata.get("cost_fn", 10),
        cost_fp=predictor.metadata.get("cost_fp", 1),
    )
    payload = {
        "rows_scored": int(len(live)),
        "max_probability_difference": float(diff.max()),
        "mean_probability_difference": float(diff.mean()),
        "all_decisions_match_offline": decisions_match,
        "live_metrics_on_sample": metrics,
        "threshold": predictor.threshold,
        "model": predictor.metadata.get("model_label"),
    }
    print(json.dumps(payload, indent=2))

    preview = live[[*FEATURES[:3], "Amount", "fraud_probability", "decision",
                    "risk_level"]].head(10)
    print("\nSample of live predictions:")
    print(preview.to_string(index=False))

    if diff.max() > 2e-6 or not decisions_match:
        print("\nFAILED: live predictions differ from offline predictions.")
        return 1
    print("\nPASSED: live app inference matches the offline test pipeline "
          "(differences are only 6-decimal storage rounding).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
