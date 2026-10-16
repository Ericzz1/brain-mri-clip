"""Aggregate exactly five held-out folds from one experiment."""

import argparse
import json
from pathlib import Path

import numpy as np

from downstream.utils import validate_classifier_strategy
from utils.run_artifacts import mapping_id


def summarize(input_dir, dataset="", strategy=""):
    if strategy:
        strategy = validate_classifier_strategy(strategy)
    rows = []
    for path in sorted(Path(input_dir).rglob("metrics.json")):
        with open(path, encoding="utf-8") as f:
            row = json.load(f)
        if dataset and row.get("dataset") != dataset:
            continue
        if strategy and validate_classifier_strategy(row.get("strategy")) != strategy:
            continue
        if "test_metrics" not in row or not row.get("experiment_id"):
            raise ValueError(f"Not a held-out test result: {path}")
        protocol = row.get("protocol")
        required = ("architecture", "dataset", "strategy", "seed", "settings", "data_settings",
                    "checkpoint_id", "source_ids", "cohort_id", "validation_source", "validation_fraction")
        if not isinstance(protocol, dict) or protocol.get("schema_version") != 1 or any(key not in protocol for key in required):
            raise ValueError(f"Missing or outdated experiment metadata: {path}")
        data_settings = protocol["data_settings"]
        if not isinstance(data_settings, dict) or any(key not in data_settings for key in ("available_modalities", "modality_map")):
            raise ValueError(f"Missing modality metadata: {path}")
        if row["experiment_id"] != mapping_id(protocol):
            raise ValueError(f"Missing or inconsistent experiment metadata: {path}")
        if row.get("dataset") != protocol.get("dataset") or row.get("strategy") != protocol.get("strategy"):
            raise ValueError(f"Dataset/strategy does not match the experiment protocol: {path}")
        rows.append(row)
    if len(rows) != 5 or sorted(row["fold"] for row in rows) != list(range(5)):
        raise ValueError("Require exactly one result for each fold 0..4; partial or duplicate folds are not averaged.")
    if len({row["experiment_id"] for row in rows}) != 1:
        raise ValueError("Cannot mix checkpoints, architectures, seeds or training settings.")
    test_ids = [c for row in rows for c in row["test_case_ids"]]
    if len(test_ids) != len(set(test_ids)):
        raise ValueError("Held-out folds contain repeated test case IDs.")
    test_paths = [p for row in rows for p in row.get("test_image_paths", [])]
    if len(test_paths) != len(set(test_paths)):
        raise ValueError("Held-out folds contain repeated test image paths.")
    summary = {}
    for key in ("balanced_acc", "auc", "f1", "accuracy", "macro_f1"):
        values = np.array([row["test_metrics"][key] for row in rows])
        if not np.isfinite(values).all():
            raise ValueError(f"Undefined test metric: {key}")
        summary[key] = {"mean": float(values.mean()), "std": float(values.std(ddof=1))}
    return {"dataset": rows[0]["dataset"], "strategy": validate_classifier_strategy(rows[0]["strategy"]),
            "experiment_id": rows[0]["experiment_id"],
            "n_folds": 5, "std_definition": "sample standard deviation across folds (ddof=1)",
            "metrics": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--dataset", choices=("adni", "brats"), default="")
    parser.add_argument(
        "--strategy", type=validate_classifier_strategy,
        choices=("downstream_classifier", "linear_probe"), default="",
    )
    args = parser.parse_args()
    print(json.dumps(summarize(args.input_dir, args.dataset, args.strategy), indent=2))


if __name__ == "__main__":
    main()
