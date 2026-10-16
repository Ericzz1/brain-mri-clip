import os
import json
import math
import argparse
import shutil
import yaml
import torch
import deepspeed
import random
import numpy as np
from easydict import EasyDict

# Avoid tokenizers fork warnings / deadlock risk in multi-worker dataloaders.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from dataset.mr_brain_dataset import MultiMR_ReportDataset
from dataset.collation import collate_fn
from trainer.auto_trainer import create_trainer
from utils.distributed_utils import DistributedEvalSampler
from utils.splits import check_pretraining_splits
from utils.tools import NumpyEncoder, get_score_source, needs_similarity_metrics

def _ensure_file(path, desc):
    if not path or not os.path.exists(path):
        raise FileNotFoundError(f"{desc} not found: {path}")


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _make_worker_init_fn(base_seed: int):
    def _worker_init_fn(worker_id):
        seed = base_seed + worker_id
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    return _worker_init_fn


def _build_class_metric_maps(metrics, classes):
    if not classes:
        return {}
    class_metric_keys = [
        "class_auc",
        "class_thresholds",
        "class_f1",
        "class_precision",
        "class_recall",
        "class_sensitivity",
        "class_specificity",
        "class_accuracy",
    ]
    n_classes = len(classes)
    result = {}
    for prefix in ("", "zeroshot_"):
        for metric_name in class_metric_keys:
            key = f"{prefix}{metric_name}"
            values = metrics.get(key, None)
            if isinstance(values, torch.Tensor):
                values = values.detach().cpu().tolist()
            elif isinstance(values, np.ndarray):
                values = values.tolist()
            if not isinstance(values, list) or len(values) != n_classes:
                continue
            result[key] = {str(classes[i]): values[i] for i in range(n_classes)}
    return result


def _get(cfg, key, default=None):
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _to_plain_dict(obj):
    if isinstance(obj, EasyDict):
        obj = dict(obj)
    if isinstance(obj, dict):
        return {k: _to_plain_dict(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_dict(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            pass
    return str(obj)


def _dump_effective_config(config, args, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    payload = _to_plain_dict(config)
    payload["_runtime"] = {
        "mode": getattr(args, "mode", None),
        "resume": getattr(args, "resume", False),
        "weights_only": getattr(args, "weights_only", False),
        "checkpoint": getattr(args, "checkpoint", None),
        "eval_limit_batches": getattr(args, "eval_limit_batches", None),
        "deepspeed_config": getattr(args, "deepspeed_config", None),
    }
    yaml_path = os.path.join(output_dir, "config_effective.yaml")
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, allow_unicode=True, sort_keys=False)
    return yaml_path


def _print_task_summary(config, args, mode, world_size, seed):
    if world_size is None:
        world_size = 1
    # task inference
    trainer_cfg = _get(config, "trainer", {})
    metrics_cfg = _get(config, "metrics", {})
    loss_cfg = _get(config, "loss", {})
    dataset_cfg = _get(config, "dataset", {})
    image_cfg = _get(config, "image", {})
    text_cfg = _get(config, "text", {})
    query_cfg = _get(config, "query", {})

    score_source = get_score_source(metrics_cfg)
    cw = float(_get(loss_cfg, "classification_weight", 0.0) or 0.0)
    clw = float(_get(loss_cfg, "contrastive_weight", 0.0) or 0.0)
    linear_probe = bool(_get(trainer_cfg, "linear_probe", False))
    use_text = bool(_get(config, "use_text", True))

    if mode == "calibrate":
        task = "Calibrate: validation thresholds"
    elif mode == "inference":
        if score_source == "similarity":
            task = "Eval: zero-shot (similarity)"
        else:
            task = "Eval: classification (probability)"
    else:
        if linear_probe:
            task = "Train: linear_probe"
        elif clw > 0 and cw == 0:
            task = "Train: contrastive"
        elif cw > 0 and clw == 0:
            task = "Train: classification"
        else:
            task = "Train: multi-task"

    # dataset file in use
    target_file = None
    if mode == "inference":
        target_file = _get(dataset_cfg, "test_file", None)
    elif mode == "calibrate":
        target_file = _get(dataset_cfg, "val_file", None)

    batch_size = int(_get(trainer_cfg, "batch_size", 1) or 1)
    acc_steps = int(_get(trainer_cfg, "accumulation_steps", 1) or 1)
    eff_bs = batch_size * acc_steps * int(world_size)

    print("=" * 60)
    print(f"[Task] {task}")
    print(f"[Mode] {mode} | WorldSize={world_size} | Seed={seed}")
    print(
        f"[Model] image.model={_get(image_cfg, 'model', None)} | img_dim={_get(image_cfg, 'img_dim', None)} | proj_dim={_get(_get(config, 'contrastive', {}), 'proj_dim', None)}"
    )
    print(
        f"[Text] use_text={use_text} | text.model_path={_get(text_cfg, 'model_path', None)} | text_dim={_get(text_cfg, 'hidden_dim', None)}"
    )
    print(
        f"[Classes] num_classes={_get(config, 'num_classes', None)} | multilabel={_get(dataset_cfg, 'multilabel', None)}"
    )
    print(f"[Loss] cls_w={cw} | cl_w={clw}")
    print(
        f"[Metrics] score_source={score_source} | best={_get(metrics_cfg, 'best', None)} | retrieval={_get(metrics_cfg, 'retrieval', False)}"
    )
    print(f"[Data] image_folder={_get(dataset_cfg, 'image_folder', None)}")
    if mode in ("inference", "calibrate"):
        print(f"[Data] eval_file={target_file}")
    else:
        print(
            f"[Data] train_file={_get(dataset_cfg, 'train_file', None)} | val_file={_get(dataset_cfg, 'val_file', None)}"
        )
        print(f"[Data] drop_modals={_get(image_cfg, 'drop_modals', [])} (train only)")
    print(
        f"[Batch] batch_size={batch_size} | accumulation_steps={acc_steps} | effective_batch={eff_bs}"
    )
    print(f"[AMP] use_amp={_get(trainer_cfg, 'use_amp', True)}")
    eval_limit = _get(trainer_cfg, "eval_limit_batches", None)
    if eval_limit is not None:
        print(f"[Eval] eval_limit_batches={eval_limit}")
    print(
        f"[Load] pretrained_path={_get(config, 'pretrained_path', None)} | resume={_get(config, 'resume', False)} | args.resume={getattr(args, 'resume', False)} | args.weights_only={getattr(args, 'weights_only', False)}"
    )
    print(f"[Load] strict_load={_get(trainer_cfg, 'strict_load', False)}")
    print(f"[DeepSpeed] config={getattr(args, 'deepspeed_config', None)}")
    print("=" * 60)

    # warnings
    if score_source == "similarity" and not use_text:
        print(
            "Warning: metrics.score_source=similarity requires use_text=true (zero-shot needs text)."
        )
    if score_source == "probability" and cw <= 0:
        print(
            "Warning: metrics.score_source=probability but classification_weight<=0 (classifier head disabled)."
        )
    if score_source == "similarity" and cw > 0:
        print(
            "Warning: metrics.score_source=similarity with classification_weight>0. This is unusual for zero-shot."
        )
    if linear_probe and cw <= 0:
        print("Warning: linear_probe=true but classification_weight<=0.")
    if needs_similarity_metrics(metrics_cfg):
        cap = _get(query_cfg, "caption_file", None)
        print(f"[ZeroShot] caption_file={cap}")


def train():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", type=str, default="train", choices=["train", "inference", "calibrate"]
    )
    parser.add_argument("--config", type=str, default="config/cfg.yaml")
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to checkpoint for inference"
    )
    parser.add_argument(
        "--thresholds_file",
        type=str,
        default=None,
        help="Validation-fitted threshold JSON; never fitted on test data",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training (load optimizer/scheduler)",
    )
    parser.add_argument(
        "--weights_only",
        action="store_true",
        help="Load weights only (no optimizer/scheduler)",
    )
    parser.add_argument(
        "--eval_limit_batches",
        type=int,
        default=None,
        help="Limit validation/inference batches for quick check",
    )

    parser.add_argument("--local_rank", type=int, default=-1)

    parser = deepspeed.add_config_arguments(parser)

    args = parser.parse_args()

    _ensure_file(args.config, "Config file")

    if hasattr(args, "deepspeed_config") and args.deepspeed_config:
        args.deepspeed_config = os.path.abspath(args.deepspeed_config)

    with open(args.config, encoding="utf-8") as f:
        config = EasyDict(yaml.safe_load(f))

    metrics_cfg = getattr(config, "metrics", {})
    needs_zero_shot_caption = needs_similarity_metrics(metrics_cfg)
    if needs_zero_shot_caption:
        caption_file = getattr(getattr(config, "query", {}), "caption_file", None)
        if not caption_file or not os.path.exists(caption_file):
            raise FileNotFoundError(
                "zero-shot evaluation requires query.caption_file, but it was not found. "
                f"caption_file={caption_file}"
            )

    seed = getattr(getattr(config, "trainer", {}), "seed", None)
    seed = seed if seed is not None else getattr(config, "seed", None)
    if args.mode in ("inference", "calibrate"):
        seed = 42 if seed is None else int(seed)
        _set_seed(seed)
    elif seed is not None:
        seed = int(seed)
        _set_seed(seed)

    worker_init_fn = _make_worker_init_fn(seed) if seed is not None else None

    if args.resume and args.weights_only:
        raise ValueError("Cannot set both --resume and --weights_only.")

    if args.checkpoint:
        config.pretrained_path = args.checkpoint

        if args.mode == "train":
            if args.weights_only:
                config.resume = False
            elif args.resume:
                config.resume = True
        else:
            config.resume = False

    if args.mode == "train":
        if args.weights_only:
            config.resume = False
        elif args.resume:
            config.resume = True
    else:
        config.resume = False

    if hasattr(config, "deepspeed_config") and not getattr(
        args, "deepspeed_config", None
    ):
        args.deepspeed_config = os.path.abspath(config.deepspeed_config)

    if not getattr(args, "deepspeed_config", None):
        raise ValueError(
            "DeepSpeed config is required. Provide --deepspeed_config or set deepspeed_config in YAML."
        )

    # Optional quick-eval limit
    if args.eval_limit_batches is not None:
        config.setdefault("trainer", EasyDict())
        config.trainer.eval_limit_batches = int(args.eval_limit_batches)

    if args.local_rank != -1:
        local_rank = args.local_rank
    else:
        local_rank = int(os.environ.get("LOCAL_RANK", -1))

    if local_rank != -1:
        torch.cuda.set_device(local_rank)
        deepspeed.init_distributed()

    if torch.distributed.is_initialized():
        global_rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
    else:
        global_rank = 0
        world_size = 1
        print("Warning: Running in non-distributed mode (Single GPU)")

    if global_rank == 0:
        _print_task_summary(config, args, args.mode, world_size, seed)

        if hasattr(config, "save") and getattr(config.save, "log_dir", None):
            eff_yaml = _dump_effective_config(config, args, config.save.log_dir)
            print(f"[Config] Effective config saved: {eff_yaml}")

    if args.mode == "train":
        if global_rank == 0:
            print("=" * 60)
            print(
                f"Mode: train | metrics.score_source: {get_score_source(config.metrics)} | best: {getattr(config.metrics, 'best', None)}"
            )
            print(
                f"Linear probe: {getattr(getattr(config, 'trainer', {}), 'linear_probe', False)}"
            )
            print(
                f"Pretrained path: {getattr(config, 'pretrained_path', None)} | resume: {getattr(config, 'resume', False)}"
            )
            print(f"Dataset train: {config.dataset.train_file}")
            print(f"Dataset val:   {config.dataset.val_file}")
            print(f"Image folder:  {config.dataset.image_folder}")
            print("=" * 60)

        if global_rank == 0:
            os.makedirs(config.save.log_dir, exist_ok=True)
            if os.path.exists(args.config):
                src_cfg = os.path.abspath(args.config)
                log_dir_abs = os.path.abspath(config.save.log_dir)
                tmp_dir_abs = os.path.join(log_dir_abs, "tmp")
                # Keep one snapshot when the launcher already generated a runtime config.
                if src_cfg.startswith(tmp_dir_abs + os.sep):
                    print(
                        f"[Config] Input config already in tmp, skip raw copy: {src_cfg}"
                    )
                else:
                    config_save_path = os.path.join(
                        config.save.log_dir, "config_input.yaml"
                    )
                    shutil.copy(src_cfg, config_save_path)
                    print(f"[Config] Input config snapshot saved: {config_save_path}")

        split_sizes = check_pretraining_splits(
            {
                "train": config.dataset.train_file,
                "validation": config.dataset.val_file,
                "test": config.dataset.get("test_file"),
            }
        )
        if global_rank == 0:
            print(f"Pretraining split counts (disjoint case IDs): {split_sizes}")

        train_dataset = MultiMR_ReportDataset(
            config=config,
            dataset_file=config.dataset.train_file,
            is_train=True,
            rank=global_rank,
        )

        val_dataset = MultiMR_ReportDataset(
            config=config,
            dataset_file=config.dataset.val_file,
            is_train=False,
            rank=global_rank,
        )

        val_classes = val_dataset.classes if hasattr(val_dataset, "classes") else None

        # DataLoader
        num_workers = int(getattr(config.trainer, "num_workers", 4))
        if torch.distributed.is_initialized():
            train_sampler = torch.utils.data.distributed.DistributedSampler(
                train_dataset, shuffle=True, drop_last=True
            )
            val_sampler = DistributedEvalSampler(val_dataset)

            train_loader = torch.utils.data.DataLoader(
                train_dataset,
                batch_size=config.trainer.batch_size,
                sampler=train_sampler,
                collate_fn=collate_fn,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=True,
                worker_init_fn=worker_init_fn,
            )
            val_loader = torch.utils.data.DataLoader(
                val_dataset,
                batch_size=config.trainer.batch_size,
                sampler=val_sampler,
                collate_fn=collate_fn,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=False,
                worker_init_fn=worker_init_fn,
            )
        else:
            train_loader = torch.utils.data.DataLoader(
                train_dataset,
                batch_size=config.trainer.batch_size,
                shuffle=True,
                collate_fn=collate_fn,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=True,
                worker_init_fn=worker_init_fn,
            )
            val_loader = torch.utils.data.DataLoader(
                val_dataset,
                batch_size=config.trainer.batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=num_workers,
                pin_memory=True,
                worker_init_fn=worker_init_fn,
            )

        if global_rank == 0:
            per_rank_bs = int(config.trainer.batch_size)
            if torch.distributed.is_initialized():
                global_bs = per_rank_bs * int(world_size)
                dropped_tail = len(train_dataset) % global_bs
                print(
                    f"[DataLoader] train drop_last=True | global_batch_size={global_bs} | "
                    f"tail_dropped_per_epoch={dropped_tail}"
                )
            else:
                dropped_tail = len(train_dataset) % per_rank_bs
                print(
                    f"[DataLoader] train drop_last=True | batch_size={per_rank_bs} | "
                    f"tail_dropped_per_epoch={dropped_tail}"
                )

        trainer = create_trainer(config=config, rank=global_rank, world_size=world_size)
        trainer.args = args

        accum_steps = getattr(config.trainer, "accumulation_steps", 1)
        num_update_steps_per_epoch = math.ceil(len(train_loader) / accum_steps)
        if len(train_loader) == 0:
            raise ValueError(
                "No complete training batch; reduce batch size or provide more training cases."
            )
        total_steps = num_update_steps_per_epoch * config.trainer.epochs
        total_steps = max(total_steps, 1)

        if global_rank == 0:
            print(f"Training Steps: {total_steps} (Epochs: {config.trainer.epochs})")

        trainer.initialize_deepspeed(total_steps=total_steps)

        trainer.train(train_loader, val_loader, classes=val_classes)

    elif args.mode in ("inference", "calibrate"):
        calibrating = args.mode == "calibrate"
        if global_rank == 0:
            print(
                f"Starting {'Validation Calibration' if calibrating else 'Inference'} Mode..."
            )
            print(f"Config: {args.config}")
            print(f"Checkpoint: {config.pretrained_path}")
            print(
                f"metrics.score_source: {get_score_source(config.metrics)} | best: {getattr(config.metrics, 'best', None)}"
            )
            print(
                f"Linear probe: {getattr(getattr(config, 'trainer', {}), 'linear_probe', False)}"
            )

        target_file = config.dataset.get("val_file" if calibrating else "test_file")
        if not target_file:
            raise ValueError(
                f"{args.mode} requires dataset.{'val_file' if calibrating else 'test_file'}."
            )
        if not config.pretrained_path:
            raise ValueError("Evaluation requires a checkpoint.")
        if calibrating:
            if args.thresholds_file:
                raise ValueError(
                    "Calibration fits new validation thresholds; do not pass --thresholds_file."
                )
            if getattr(config.trainer, "eval_limit_batches", None) is not None:
                raise ValueError(
                    "Calibration must use the complete validation set; remove eval_limit_batches."
                )
            check_pretraining_splits(
                {"validation": target_file, "test": config.dataset.get("test_file")}
            )
            if "thresholds_file" in config.metrics:
                config.metrics.pop("thresholds_file")
        elif args.thresholds_file:
            config.metrics.thresholds_file = args.thresholds_file
        config.trainer.strict_load = True
        config.setdefault("pretrained", EasyDict())
        config.pretrained.exclude_prefixes = []
        val_dataset = MultiMR_ReportDataset(
            config=config,
            dataset_file=target_file,
            is_train=False,
            rank=global_rank,
        )

        if torch.distributed.is_initialized():
            val_sampler = DistributedEvalSampler(val_dataset)
            val_loader = torch.utils.data.DataLoader(
                val_dataset,
                batch_size=config.trainer.batch_size,
                sampler=val_sampler,
                collate_fn=collate_fn,
                num_workers=int(getattr(config.trainer, "num_workers", 4)),
                pin_memory=True,
                worker_init_fn=worker_init_fn,
            )
        else:
            val_loader = torch.utils.data.DataLoader(
                val_dataset,
                batch_size=config.trainer.batch_size,
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=int(getattr(config.trainer, "num_workers", 4)),
                pin_memory=True,
                worker_init_fn=worker_init_fn,
            )

        trainer = create_trainer(config=config, rank=global_rank, world_size=world_size)
        trainer.args = args

        trainer.initialize_deepspeed(total_steps=1)

        eval_limit = getattr(getattr(config, "trainer", {}), "eval_limit_batches", None)
        metrics, df = trainer.validate(
            val_loader, limit_batches=eval_limit, calibrate=calibrating
        )

        if global_rank == 0:
            print("\n" + "=" * 50)
            print(
                "Validation Calibration Results:"
                if calibrating
                else "Inference Results:"
            )
            for k, v in metrics.items():
                val = f"{v:.4f}" if isinstance(v, float) else v
                print(f"  {k}: {val}")
            print("=" * 50 + "\n")

            result_dir = os.path.join(
                config.save.log_dir,
                "calibration_results" if calibrating else "inference_results",
            )
            os.makedirs(result_dir, exist_ok=True)
            metrics_path = os.path.join(result_dir, "metrics.json")
            full_metrics = getattr(trainer, "_last_full_validation_metrics", metrics)
            metrics_payload = {"metrics": metrics, "full_metrics": full_metrics}
            if hasattr(val_dataset, "classes"):
                metrics_payload["classes"] = list(val_dataset.classes)
                metrics_payload["class_metrics_by_name"] = _build_class_metric_maps(
                    full_metrics, val_dataset.classes
                )
            with open(metrics_path, "w", encoding="utf-8") as f:
                json.dump(
                    metrics_payload, f, indent=2, cls=NumpyEncoder, ensure_ascii=False
                )
            print(f"Metrics saved: {metrics_path}")
            if df is not None:
                save_path = os.path.join(result_dir, "predictions.csv")
                df.to_csv(save_path, index=False)
                print(f"Predictions saved: {save_path}")
            if calibrating:
                thresholds_path = os.path.join(result_dir, "thresholds.json")
                trainer.save_validation_thresholds(
                    thresholds_path,
                    val_dataset.classes,
                    trainer._loaded_checkpoint_epoch,
                )
                print(
                    f"Validation thresholds saved: {thresholds_path}"
                )


if __name__ == "__main__":
    train()
