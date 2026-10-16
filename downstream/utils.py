import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from utils.run_artifacts import mapping_id


def validate_classifier_strategy(strategy):
    if strategy not in ("downstream_classifier", "linear_probe"):
        raise ValueError("Classifier strategy must be downstream_classifier or linear_probe.")
    return strategy


def build_experiment_protocol(cfg, dataset, strategy, seed, checkpoint_id, source_ids,
                              validation_source, cohort):
    data = cfg["data"]
    identities = sorted(
        ({"case_id": str(row["case_id"]), "image_path": str(Path(row["image_path"]).expanduser().resolve()),
          "label": int(row["label"])} for row in cohort), key=lambda row: row["case_id"],
    )
    return {
        "schema_version": 1,
        "architecture": cfg["image"]["model"], "dataset": dataset,
        "strategy": strategy, "seed": seed,
        "settings": {key: cfg.get(key) for key in ("image", "head", "trainer", "dataset_info")},
        "data_settings": {
            "available_modalities": data.get("available_modalities") or [],
            "modality_map": data.get("modality_map") or {},
        },
        "checkpoint_id": checkpoint_id,
        "source_ids": source_ids,
        "cohort_id": mapping_id(identities),
        "validation_fraction": data.get("validation_fraction", 0.2) if validation_source == "inner_stratified" else None,
        "validation_source": validation_source,
    }


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)


def validate_split_records(records, name):
    if not isinstance(records, list) or not records:
        raise ValueError(f"{name} must contain a non-empty list of records.")
    ids, paths = [], []
    for row in records:
        if not all(key in row for key in ("case_id", "image_path", "label")):
            raise ValueError(f"{name} records require case_id, image_path and label.")
        if row["label"] not in (0, 1):
            raise ValueError("Downstream labels must be 0 or 1.")
        ids.append(str(row["case_id"]))
        paths.append(str(Path(row["image_path"]).expanduser().resolve()))
    if len(set(ids)) != len(ids) or len(set(paths)) != len(paths):
        raise ValueError(f"{name} contains duplicate case IDs or image paths.")
    if set(row["label"] for row in records) != {0, 1}:
        raise ValueError(f"{name} requires both classes to support binary AUC.")
    return set(ids), set(paths)


def assert_disjoint_splits(splits):
    keys = {name: validate_split_records(rows, name) for name, rows in splits.items()}
    names = list(keys)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            if any(a & b for a, b in zip(keys[first], keys[second])):
                raise ValueError(f"Case/image overlap between {first} and {second}.")


def split_inner_validation(records, fraction=0.2, seed=42):
    validate_split_records(records, "outer training")
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must be between zero and one.")
    idx = np.arange(len(records))
    train, val = train_test_split(idx, test_size=fraction, random_state=seed,
                                 stratify=[row["label"] for row in records])
    training, validation = [records[i] for i in train], [records[i] for i in val]
    assert_disjoint_splits({"train": training, "validation": validation})
    return training, validation


def compute_metrics(probabilities, targets, threshold=0.5):
    p, y = np.asarray(probabilities, dtype=float), np.asarray(targets)
    if p.ndim == 2 and p.shape[1] == 2:
        p = p[:, 1]
    if p.shape != y.shape or p.ndim != 1 or not len(y):
        raise ValueError("Binary scores and targets must be aligned non-empty vectors.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any() or set(y.tolist()) != {0, 1}:
        raise ValueError("Finite probabilities and both binary classes are required.")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0,1].")
    predictions = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "balanced_acc": float(balanced_accuracy_score(y, predictions)),
        "auc": float(roc_auc_score(y, p)),
        "f1": float(f1_score(y, predictions, pos_label=1, zero_division=0)),
        "macro_f1": float(f1_score(y, predictions, average="macro", zero_division=0)),
        "per_class_recall": [float(tn / (tn + fp)), float(tp / (tp + fn))],
        "class_counts": [int(tn + fp), int(tp + fn)],
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "threshold": float(threshold),
    }


def select_threshold(probabilities, targets, metric="balanced_acc"):
    """Validation-only search on the fixed 0.05..0.95 grid; prefer 0.5 on ties."""
    if metric not in ("balanced_acc", "f1"):
        raise ValueError("threshold_metric must be balanced_acc or f1.")
    grid = np.linspace(0.05, 0.95, 91)
    scores = np.array([compute_metrics(probabilities, targets, t)[metric] for t in grid])
    best = np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-12))
    return float(grid[best[np.argmin(np.abs(grid[best] - 0.5))]])
