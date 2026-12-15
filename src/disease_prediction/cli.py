"""Command-line interface for training, evaluating, and predicting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from disease_prediction.config import DISEASE_CONFIGS, REPORTS_DIR
from disease_prediction.inference.predictor import DiseasePredictor
from disease_prediction.logging_utils import configure_logging
from disease_prediction.training.trainer import train_all_models, train_disease_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="disease-ml",
        description="Production Multi-Disease ML Pipeline CLI",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")

    subparsers = parser.add_subparsers(dest="command", required=True)

    # train
    train_p = subparsers.add_parser("train", help="Train and register disease models")
    train_p.add_argument(
        "--disease",
        choices=sorted(DISEASE_CONFIGS.keys()),
        help="Train a specific disease model (default: train all)",
    )
    train_p.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow experiment tracking for this training run",
    )
    train_p.add_argument(
        "--mlflow-uri",
        default=None,
        help="Optional MLflow tracking URI (defaults to MLFLOW_TRACKING_URI or artifacts/mlruns)",
    )

    # evaluate
    subparsers.add_parser("evaluate", help="Display latest benchmark summary")

    # predict
    pred_p = subparsers.add_parser("predict", help="Run inference for a single JSON record")
    pred_p.add_argument(
        "--disease",
        required=True,
        choices=sorted(DISEASE_CONFIGS.keys()),
        help="Target disease key",
    )
    pred_p.add_argument(
        "--input",
        required=True,
        help="JSON string or path to a JSON file containing feature values",
    )

    args = parser.parse_args(argv)
    configure_logging(args.verbose)

    if args.command == "train":
        enable_mlflow = not args.no_mlflow
        if args.disease:
            res = train_disease_model(
                args.disease,
                enable_mlflow=enable_mlflow,
                mlflow_tracking_uri=args.mlflow_uri,
            )
            print(
                f"Trained {res.disease_key}: best={res.best_model_name}, "
                f"ROC-AUC={res.test_metrics['roc_auc']}, F1={res.test_metrics['f1']}"
            )
        else:
            results = train_all_models(
                enable_mlflow=enable_mlflow,
                mlflow_tracking_uri=args.mlflow_uri,
            )
            for key, res in results.items():
                print(
                    f"Trained {key:14s}: best={res.best_model_name:23s} "
                    f"ROC-AUC={res.test_metrics['roc_auc']:.4f} "
                    f"F1={res.test_metrics['f1']:.4f} "
                    f"Brier={res.test_metrics['brier_score']:.4f}"
                )
        return 0

    if args.command == "evaluate":
        summary_path = REPORTS_DIR / "benchmark_summary.json"
        if not summary_path.exists():
            print("No benchmark_summary.json found. Run `disease-ml train` first.", file=sys.stderr)
            return 1
        print(summary_path.read_text(encoding="utf-8"))
        return 0

    if args.command == "predict":
        input_path = Path(args.input)
        raw = input_path.read_text(encoding="utf-8") if input_path.exists() else args.input
        record = json.loads(raw)
        predictor = DiseasePredictor(args.disease)
        out = predictor.predict_one(record)
        print(json.dumps(out.to_dict(), indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
