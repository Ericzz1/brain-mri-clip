"""Build runtime YAML files for the public shell launchers."""

import argparse
import copy
import os
from pathlib import Path

import yaml


TASKS = ("pretrain", "probe", "inference", "calibrate", "downstream")
PRETRAINING_PATHS = (
    ("TEXT_MODEL_PATH", "text", "model_path", str),
    ("IMAGE_FOLDER", "dataset", "image_folder", str),
    ("TRAIN_FILE", "dataset", "train_file", str),
    ("VAL_FILE", "dataset", "val_file", str),
    ("TEST_FILE", "dataset", "test_file", str),
    ("CLASS_LIST_FILE", "dataset", "class_list_file", str),
    ("CAPTION_FILE", "query", "caption_file", str),
)


def build_runtime_config(
    config, task, output_dir, seed=None, checkpoint=None, environ=None
):
    if task not in TASKS:
        raise ValueError(f"Unknown launcher task: {task}")
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    cfg = copy.deepcopy(config)
    env = os.environ if environ is None else environ
    if task == "downstream":
        overrides = (
            ("JSON_DIR", "data", "json_dir", str),
            ("FEATURE_CACHE_DIR", "data", "feature_cache_dir", str),
            ("NUM_WORKERS", "data", "num_workers", int),
        )
    else:
        overrides = PRETRAINING_PATHS + (("NUM_WORKERS", "trainer", "num_workers", int),)
    overrides += (("BATCH_SIZE", "trainer", "batch_size", int),)
    if task in ("pretrain", "probe"):
        overrides += (
            ("EPOCHS", "trainer", "epochs", int),
            ("LR", "trainer", "lr", float),
        )
    if task == "pretrain":
        overrides += (
            ("CLASSIFICATION_WEIGHT", "loss", "classification_weight", float),
        )
    for variable, section, key, convert in overrides:
        if env.get(variable):
            cfg.setdefault(section, {})[key] = convert(env[variable])
    if task == "downstream":
        return cfg

    if checkpoint is not None:
        cfg["pretrained_path"] = str(checkpoint)
    if seed is not None:
        cfg.setdefault("trainer", {})["seed"] = int(seed)
    if task in ("inference", "calibrate"):
        # The explicit launcher argument controls threshold reuse, including fixed 0.5.
        cfg.setdefault("metrics", {}).pop("thresholds_file", None)
        cfg.setdefault("save", {})["log_dir"] = str(output_dir)
    else:
        cfg.setdefault("save", {}).update(
            checkpoint_dir=str(Path(output_dir) / "checkpoints"),
            log_dir=str(Path(output_dir) / "logs"),
        )
    return cfg


def deepspeed_config(config, task, root, environ=None):
    env = os.environ if environ is None else environ
    model = config.get("image", {}).get("model")
    encoders = {"MedNeXt": "mednext", "MRViT": "vit"}
    if model not in encoders:
        raise ValueError(f"Unsupported image.model: {model}; use MedNeXt or MRViT.")
    phase = "eval" if task in ("inference", "calibrate") else "train"
    path = Path(
        env.get("DS_CONFIG_OVERRIDE")
        or Path(root) / "deepspeed" / f"ds_{phase}_{encoders[model]}_bf16.json"
    )
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"DeepSpeed configuration not found: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        cfg = build_runtime_config(
            yaml.safe_load(handle),
            args.task,
            args.output_dir,
            args.seed,
            args.checkpoint,
        )
    ds_path = (
        None
        if args.task == "downstream"
        else deepspeed_config(cfg, args.task, args.root)
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg, handle, allow_unicode=True, sort_keys=False)
    if ds_path is not None:
        print(ds_path)


if __name__ == "__main__":
    main()
