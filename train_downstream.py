"""Train a downstream classifier on pretrained visual representations."""

import argparse
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
import yaml

from downstream.dataset import DownstreamDataset
from downstream.features import extract_features
from downstream.modeling import build_backbone, build_classification_head, load_pretrained_weights
from downstream.trainer import predict, train_head
from downstream.utils import (assert_disjoint_splits, build_experiment_protocol, compute_metrics,
                              validate_classifier_strategy, save_json, split_inner_validation)
from utils.run_artifacts import content_id, mapping_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", choices=("adni", "brats"), required=True)
    parser.add_argument("--fold", type=int, required=True, choices=range(5))
    parser.add_argument(
        "--strategy", type=validate_classifier_strategy,
        choices=("downstream_classifier", "linear_probe"), default="downstream_classifier",
    )
    parser.add_argument("--pretrained_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="CPU smoke tests or small custom models")
    args = parser.parse_args()
    cuda = torch.cuda.is_available() and not args.cpu
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if cuda:
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if cuda else "cpu")
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    rank = dist.get_rank() if dist.is_initialized() else 0
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if cuda:
            torch.cuda.manual_seed_all(args.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        with open(args.config, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        cfg["seed"] = args.seed
        cfg["data"]["dataset"], cfg["data"]["fold"] = args.dataset, args.fold
        output = Path(args.output_dir).expanduser().resolve()
        if rank == 0:
            allowed_existing = {".run_claim", "config.runtime.yaml"}
            output.mkdir(parents=True, exist_ok=True)
            existing = {entry.name for entry in output.iterdir()}
            unexpected = existing - allowed_existing
            if unexpected:
                raise FileExistsError(
                    "Output directory already contains run artifacts; choose another output_dir. "
                    f"Found: {sorted(unexpected)[:5]}"
                )
        if dist.is_initialized():
            dist.barrier()

        data = cfg["data"]
        split_dir = Path(data.get("json_dir", "data/downstream_splits"))
        train_path = Path(data.get("train_json", split_dir / f"{args.dataset}_fold{args.fold}_train.json"))
        test_path = Path(data.get("test_json", split_dir / f"{args.dataset}_fold{args.fold}_val.json"))
        training_source = DownstreamDataset(train_path, cfg)
        test_source = DownstreamDataset(test_path, cfg)
        explicit_val = data.get("validation_json")
        if explicit_val:
            if not data.get("test_json"):
                raise ValueError("Explicit validation_json also requires an explicit test_json.")
            validation_source = DownstreamDataset(explicit_val, cfg)
            training, validation = training_source.data, validation_source.data
        else:
            training, validation = split_inner_validation(
                training_source.data, float(data.get("validation_fraction", 0.2)), args.seed,
            )
        testing = test_source.data
        assert_disjoint_splits({"train": training, "validation": validation, "test": testing})
        all_rows = sorted(training + validation + testing, key=lambda r: str(r["case_id"]))
        training_source.data = all_rows
        backbone, feature_dim = build_backbone(cfg)
        checkpoint = load_pretrained_weights(backbone, args.pretrained_path)
        cfg["pretrained_path"] = str(checkpoint)
        cache_dir = data.get("feature_cache_dir", "cache/downstream_features")
        x, cache_id = extract_features(backbone, training_source, cfg, device, checkpoint, cache_dir)
        del backbone
        if cuda:
            torch.cuda.empty_cache()
        if rank != 0:
            # Peers finish their extraction work; rank zero fits the inexpensive head.
            return
        lookup = {str(row["case_id"]): i for i, row in enumerate(all_rows)}
        def subset(rows):
            indices = [lookup[str(row["case_id"])] for row in rows]
            return x[indices], torch.tensor([row["label"] for row in rows], dtype=torch.long)
        train_x, train_y = subset(training)
        val_x, val_y = subset(validation)
        test_x, test_y = subset(testing)
        # Cache hits must not change head initialization or training RNG state.
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if cuda:
            torch.cuda.manual_seed_all(args.seed)
        def log(message):
            print(message, flush=True)
            with open(output / "train.log", "a", encoding="utf-8") as f:
                f.write(message + "\n")
        head_cfg = cfg.get("head", {})
        head = build_classification_head(
            feature_dim, 2, strategy=args.strategy, hidden_dims=head_cfg.get("hidden_dims", [1024, 512]),
            dropout=float(head_cfg.get("dropout", 0.2)), use_layernorm=bool(head_cfg.get("layernorm", True)),
        )
        log(f"dataset={args.dataset} fold={args.fold} train={len(training)} validation={len(validation)} "
            f"test={len(testing)} feature_cache={cache_id}")
        best = train_head(head, train_x, train_y, val_x, val_y, cfg, device, log)
        test_scores = predict(head, test_x, device)
        test_metrics = compute_metrics(test_scores, test_y.numpy(), best["threshold"])
        save_json(output / "config.json", cfg)
        save_json(output / "split_manifest.json", {"train": [r["case_id"] for r in training],
                  "validation": [r["case_id"] for r in validation], "test": [r["case_id"] for r in testing]})
        split_ids = {"train": content_id(train_path), "test": content_id(test_path)}
        if explicit_val:
            split_ids["validation"] = content_id(explicit_val)
        code_files = ["train_downstream.py", "downstream/modeling.py", "downstream/features.py",
                      "downstream/trainer.py", "downstream/utils.py", "downstream/dataset.py",
                      "downstream/transforms.py", "network/image_encoder.py", "network/vit3d.py", "network/mednext.py"]
        code_root = Path(__file__).resolve().parent
        source_ids = {name: content_id(code_root / name) for name in code_files}
        protocol = build_experiment_protocol(
            cfg, args.dataset, args.strategy, args.seed, content_id(checkpoint), source_ids,
            "explicit" if explicit_val else "inner_stratified", all_rows,
        )
        experiment_id = mapping_id(protocol)
        payload = {
            "dataset": args.dataset, "fold": args.fold, "strategy": args.strategy,
            "experiment_id": experiment_id, "protocol": protocol,
            "selected_epoch": best["epoch"], "validation_metrics": best["validation_metrics"],
            "test_metrics": test_metrics, "feature_cache_id": cache_id, "input_split_ids": split_ids,
            "split_sizes": {"train": len(training), "validation": len(validation), "test": len(testing)},
            "test_case_ids": [str(r["case_id"]) for r in testing],
            "test_image_paths": [str(Path(r["image_path"]).resolve()) for r in testing],
        }
        torch.save({"head_state_dict": best["head_state_dict"], "threshold": best["threshold"],
                    "feature_cache_id": cache_id, "protocol": protocol}, output / "head_best.pt")
        save_json(output / "test_predictions.json", [{"case_id": str(row["case_id"]), "label": int(label),
                  "probability": float(score), "prediction": int(score >= best["threshold"])}
                  for row, label, score in zip(testing, test_y, test_scores)])
        save_json(output / "metrics.json", payload)
        log(f"Final test (validation-selected head/threshold): {test_metrics}")
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
