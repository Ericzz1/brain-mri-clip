import os
import json
import copy
import torch
import torch.distributed as dist
import deepspeed
import numpy as np
from abc import ABC, abstractmethod
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from utils.loss import MultiTaskLoss
from utils.tools import NumpyEncoder, get_score_source


def trust_all_deepspeed_classes():
    if not hasattr(torch.serialization, "add_safe_globals"):
        return
    from easydict import EasyDict
    import argparse
    import numpy as np
    from deepspeed.runtime.fp16.loss_scaler import LossScaler, DynamicLossScaler
    from deepspeed.runtime.zero.config import ZeroStageEnum
    from deepspeed.utils.tensor_fragment import fragment_address

    try:
        from deepspeed.runtime.zero.offload_config import (
            DeepSpeedZeroOffloadParamConfig,
            DeepSpeedZeroOffloadOptimizerConfig,
        )

        offload_classes = [
            DeepSpeedZeroOffloadParamConfig,
            DeepSpeedZeroOffloadOptimizerConfig,
        ]
    except ImportError:
        offload_classes = []

    # Numpy globals required by PyTorch 2.6 weights-only loader
    numpy_safe = [np.core.multiarray._reconstruct, np.ndarray, np.dtype]
    try:
        numpy_safe.append(np.core.multiarray.scalar)
    except Exception:
        pass

    # Allow common numpy dtype classes (e.g., numpy.dtypes.Float64DType)
    try:
        for _dt in (
            np.float64,
            np.float32,
            np.float16,
            np.int64,
            np.int32,
            np.uint8,
            np.bool_,
        ):
            numpy_safe.append(type(np.dtype(_dt)))
    except Exception:
        pass

    trusted = [
        EasyDict,
        argparse.Namespace,
        LossScaler,
        DynamicLossScaler,
        ZeroStageEnum,
        fragment_address,
        *offload_classes,
        *numpy_safe,
    ]
    torch.serialization.add_safe_globals(trusted)


trust_all_deepspeed_classes()


class BaseTrainer(ABC):
    def __init__(self, config, rank=0, world_size=1):
        self.config = config
        self.rank = rank
        self.world_size = world_size
        self.args = None

        self.device = torch.device(
            f"cuda:{torch.cuda.current_device()}"
            if torch.cuda.is_available()
            else "cpu"
        )
        self.logger = self._setup_logging()

        self.writer = None
        if self.rank == 0:
            log_dir = getattr(self.config.save, "log_dir", "./logs")
            tb_dir = os.path.join(log_dir, "tensorboard")
            os.makedirs(tb_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=tb_dir)

        self.model = self._init_model()
        self.model_engine = None
        self.optimizer = None
        self.lr_scheduler = None

        self.start_epoch = 0
        self.best_metrics = {
            "macro_auc": -1.0,
            "best_loss": float("inf"),
            "mean_r@1": -1.0,
        }

        self.loss_wrapper = MultiTaskLoss(config)

        # Early Stopping
        self.es_patience = getattr(self.config.trainer, "early_stopping_patience", 0)
        self.es_metric = getattr(
            self.config.trainer, "early_stopping_metric", "total_loss"
        )
        self.es_mode = getattr(self.config.trainer, "early_stopping_mode", "min")
        self.es_min_delta = getattr(
            self.config.trainer, "early_stopping_min_delta", 0.0
        )
        self.es_counter = 0
        self.es_best_score = None
        self._last_loss_weights = None
        self.current_epoch = 0
        self.current_step_in_epoch = 0
        self.current_epoch_total_steps = 0
        self._model_version = 0
        self._last_validation_model_version = None
        self._loaded_checkpoint_epoch = None

        if (
            isinstance(self.es_metric, str)
            and "loss" in self.es_metric.lower()
            and self.es_mode != "min"
        ):
            if self.rank == 0:
                self.logger.warning(
                    f"EarlyStop metric='{self.es_metric}' should use mode='min'. "
                    f"Auto-correcting from mode='{self.es_mode}' to 'min'."
                )
            self.es_mode = "min"

    @property
    def unwrapped_model(self):
        if hasattr(self, "model_engine") and self.model_engine is not None:
            return self.model_engine.module
        return self.model

    @abstractmethod
    def _init_model(self):
        pass

    @abstractmethod
    def compute_loss(self, outputs, batch):
        pass

    @abstractmethod
    def validate(self, dataloader, limit_batches=None):
        pass

    def on_before_training_start(self, train_dataloader):
        return

    def on_after_optimizer_step(self):
        self._model_version = getattr(self, "_model_version", 0) + 1
        self._loaded_checkpoint_epoch = None

    def _barrier(self):
        if (
            self.world_size <= 1
            or (not dist.is_available())
            or (not dist.is_initialized())
        ):
            return
        if torch.cuda.is_available():
            try:
                dist.barrier(device_ids=[torch.cuda.current_device()])
                return
            except TypeError:
                pass
            except Exception:
                pass
        dist.barrier()

    def _resolve_deepspeed_checkpoint_path(self, path):
        if not path or not os.path.isdir(path):
            return path, None

        latest_file = os.path.join(path, "latest")
        if os.path.isfile(latest_file):
            return path, None

        try:
            entries = os.listdir(path)
        except OSError:
            return path, None

        # Accept a tag directory directly, for example checkpoints/latest_model.
        tag_markers = (
            "mp_rank_",
            "zero_pp_rank_",
            "bf16_zero_pp_rank_",
            "global_step",
        )
        if any(
            name.startswith(tag_markers) or name.endswith("_model_states.pt")
            for name in entries
        ):
            return os.path.dirname(path), os.path.basename(path)

        # Accept a checkpoint root without a DeepSpeed latest file.
        for preferred_tag in ("latest_model",):
            tag_path = os.path.join(path, preferred_tag)
            if os.path.isdir(tag_path):
                return path, preferred_tag

        return path, None

    def initialize_deepspeed(self, total_steps=None):
        """Configure trainable parameters, initialize DeepSpeed, and load weights."""
        if self.args is None:
            raise ValueError("DeepSpeed args not set!")
        if not getattr(self.args, "deepspeed_config", None):
            raise ValueError(
                "DeepSpeed config is missing. Please pass --deepspeed_config or set it in YAML."
            )

        linear_probe = bool(
            getattr(getattr(self.config, "trainer", {}), "linear_probe", False)
        )
        if linear_probe:
            if self.rank == 0:
                self.logger.info(
                    "Linear probing enabled: freezing backbone/projections/logit_scale."
                )
            self._apply_linear_probe_freeze()
            if self.rank == 0:
                cw = float(
                    getattr(getattr(self.config, "loss", {}), "contrastive_weight", 0.0)
                )
                if cw > 0:
                    self.logger.warning(
                        "Linear probing with contrastive loss enabled. "
                        "Backbone is frozen, contrastive loss will not update backbone."
                    )
        params = self.get_optimizer_params()
        ds_config = self._prepare_ds_config(total_steps)
        if int(ds_config.get("zero_optimization", {}).get("stage", 0)) == 3:
            raise ValueError(
                "Uneven-rank evaluation requires replicated parameters (ZeRO stages 0, 1 or 2)."
            )
        self.args.deepspeed_config = None

        self.model_engine, self.optimizer, _, self.lr_scheduler = deepspeed.initialize(
            args=self.args, model=self.model, model_parameters=params, config=ds_config
        )
        self.model = self.model_engine
        if self.rank == 0:
            self._log_trainable_parameters()

        path = getattr(self.config, "pretrained_path", None)
        is_resume = getattr(self.config, "resume", False)

        if path:
            if is_resume and os.path.isfile(path):
                if self.rank == 0:
                    self.logger.warning(
                        f"Resume requested with a single checkpoint file: {path}. "
                        "Falling back to weights-only load because optimizer/scheduler state requires a DeepSpeed checkpoint directory."
                    )
                is_resume = False
            if is_resume:
                if self.rank == 0:
                    self.logger.info("Load mode: resume (optimizer/scheduler)")
                load_dir, load_tag = self._resolve_deepspeed_checkpoint_path(path)
                if self.rank == 0:
                    self.logger.info(
                        f"Resolved DeepSpeed checkpoint: load_dir={load_dir} | tag={load_tag}"
                    )
                _, client_sd = self.model_engine.load_checkpoint(load_dir, tag=load_tag)
                if client_sd:
                    self.start_epoch = client_sd.get("epoch", 0)
                    self.best_metrics = client_sd.get("best_metrics", self.best_metrics)
                if self.rank == 0:
                    self.logger.info(f"Resumed Checkpoint: Epoch {self.start_epoch}")
            else:
                if self.rank == 0:
                    self.logger.info("Load mode: weights_only")
                self.load_model_weights_only(path)

    def _prepare_ds_config(self, total_steps=None):
        if not os.path.exists(self.args.deepspeed_config):
            raise FileNotFoundError(
                f"DeepSpeed config not found: {self.args.deepspeed_config}"
            )
        with open(self.args.deepspeed_config, "r") as f:
            ds_config = json.load(f)

        mb = int(getattr(self.config.trainer, "batch_size", 1))
        acc = int(getattr(self.config.trainer, "accumulation_steps", 1))
        ds_config["train_micro_batch_size_per_gpu"] = mb
        ds_config["gradient_accumulation_steps"] = acc
        ds_config["train_batch_size"] = int(mb * acc * self.world_size)

        lr = float(getattr(self.config.trainer, "lr", 1e-4))
        if "optimizer" in ds_config and "params" in ds_config["optimizer"]:
            ds_config["optimizer"]["params"]["lr"] = lr

        grad_clip = getattr(self.config.trainer, "grad_clip_norm", None)
        if grad_clip is not None:
            try:
                grad_clip = float(grad_clip)
                if grad_clip > 0:
                    ds_config["gradient_clipping"] = grad_clip
            except Exception:
                if self.rank == 0:
                    self.logger.warning(
                        f"Invalid trainer.grad_clip_norm={grad_clip}, ignore gradient clipping override."
                    )

        if "scheduler" in ds_config:
            sp = ds_config["scheduler"].get("params", {})
            if sp.get("warmup_max_lr") == "auto":
                sp["warmup_max_lr"] = lr
            if total_steps is not None:
                if sp.get("total_num_steps") == "auto":
                    sp["total_num_steps"] = total_steps
                if sp.get("warmup_num_steps") == "auto":
                    warm_ep = int(getattr(self.config.trainer, "warmup_epochs", 0))
                    total_ep = getattr(self.config.trainer, "epochs", 100)
                    sp["warmup_num_steps"] = (
                        int(total_steps * (warm_ep / total_ep)) if total_ep > 0 else 0
                    )
            else:
                if sp.get("total_num_steps") == "auto":
                    sp["total_num_steps"] = 500000
                if sp.get("warmup_num_steps") == "auto":
                    sp["warmup_num_steps"] = 0
        return ds_config

    def load_model_weights_only(self, path):
        """Load a checkpoint and audit encoder coverage, shapes, and missing keys."""
        self._loaded_checkpoint_epoch = None
        self._last_validation_model_version = None
        if not os.path.exists(path):
            raise FileNotFoundError(f"Pretrained checkpoint not found: {path}")

        if self.rank == 0:
            self.logger.info(f"[Smart Load] Loading from: {path}")

        target_file = path
        if os.path.isdir(path):
            potential = os.path.join(path, "mp_rank_00_model_states.pt")
            if os.path.exists(potential):
                target_file = potential
            else:
                files = [f for f in os.listdir(path) if f.endswith("model_states.pt")]
                if files:
                    target_file = os.path.join(path, files[0])

        trainer_cfg = getattr(self.config, "trainer", {})
        strict_load = bool(getattr(trainer_cfg, "strict_load", False))
        pretrained_cfg = getattr(self.config, "pretrained", {})
        exclude_prefixes = getattr(pretrained_cfg, "exclude_prefixes", [])
        if isinstance(exclude_prefixes, str):
            exclude_prefixes = [exclude_prefixes]
        exclude_prefixes = tuple(
            str(x).strip() for x in (exclude_prefixes or []) if str(x).strip()
        )

        try:
            try:
                ckpt = torch.load(target_file, map_location="cpu", weights_only=False)
            except TypeError:
                ckpt = torch.load(target_file, map_location="cpu")
            load_info = {"epoch": None}
            if isinstance(ckpt, dict):
                client_state = ckpt.get("client_state", None)
                epoch = None
                if isinstance(client_state, dict):
                    epoch = client_state.get("epoch", None)
                if epoch is None:
                    epoch = ckpt.get("epoch", None)
                if epoch is not None:
                    try:
                        load_info["epoch"] = int(epoch)
                    except Exception:
                        load_info["epoch"] = None
            source_sd = ckpt.get(
                "module", ckpt.get("state_dict", ckpt.get("model_state_dict", ckpt))
            )

            target_model = self.unwrapped_model
            target_sd = target_model.state_dict()
            new_sd = {}
            shape_mismatched_keys = []
            skipped_by_exclude = []

            def clean_key(k):
                return k.replace("module.", "").replace("_orig_mod.", "")

            for src_k, src_v in source_sd.items():
                k_clean = clean_key(src_k)
                tgt_k = None

                if k_clean in target_sd:
                    tgt_k = k_clean
                elif f"image_encoder.{k_clean}" in target_sd:
                    tgt_k = f"image_encoder.{k_clean}"
                elif (
                    k_clean.startswith("image_encoder.")
                    and k_clean.replace("image_encoder.", "") in target_sd
                ):
                    tgt_k = k_clean.replace("image_encoder.", "")

                if tgt_k:
                    if exclude_prefixes and any(
                        tgt_k == prefix
                        or tgt_k.startswith(prefix)
                        or k_clean == prefix
                        or k_clean.startswith(prefix)
                        for prefix in exclude_prefixes
                    ):
                        skipped_by_exclude.append(tgt_k)
                        continue
                    if target_sd[tgt_k].shape == src_v.shape:
                        new_sd[tgt_k] = src_v
                    else:
                        shape_mismatched_keys.append(tgt_k)

            msg = target_model.load_state_dict(new_sd, strict=False)

            total = len(target_sd)
            loaded = len(new_sd)
            required_keys = {
                key
                for key in target_sd
                if not any(key == prefix or key.startswith(prefix) for prefix in exclude_prefixes)
            }
            loaded_required = required_keys.intersection(new_sd)
            missing_required = sorted(required_keys - loaded_required)
            shape_mismatched_required = sorted(
                set(shape_mismatched_keys).intersection(required_keys)
            )
            load_ok = bool(required_keys) and not missing_required and not shape_mismatched_required
            load_report = {
                "status": "ok" if load_ok else "incomplete",
                "checkpoint": target_file,
                "exclude_prefixes": list(exclude_prefixes),
                "target_total_keys": total,
                "loaded_total_keys": loaded,
                "required_total_keys": len(required_keys),
                "required_loaded_keys": len(loaded_required),
                "missing_required_count": len(missing_required),
                "shape_mismatched_required_count": len(shape_mismatched_required),
                "skipped_by_exclude_count": len(skipped_by_exclude),
            }

            if self.rank == 0:
                self.logger.info(
                    f"Pretrained load: matched={loaded}/{total}, "
                    f"required={len(loaded_required)}/{len(required_keys)}"
                )
                if not load_ok:
                    self.logger.warning(
                        "Pretrained weights are incomplete: "
                        f"missing={len(missing_required)}, "
                        f"shape_mismatch={len(shape_mismatched_required)}."
                    )

                try:
                    save_cfg = getattr(self.config, "save", {})
                    log_dir = (
                        save_cfg.get("log_dir", "./logs")
                        if isinstance(save_cfg, dict)
                        else getattr(save_cfg, "log_dir", "./logs")
                    )
                    os.makedirs(log_dir, exist_ok=True)
                    report_path = os.path.join(log_dir, "pretrained_load_report.json")
                    with open(report_path, "w", encoding="utf-8") as f:
                        json.dump(load_report, f, indent=2, ensure_ascii=False)
                    self.logger.info(f"Pretrained load report saved: {report_path}")
                except Exception as report_exc:
                    self.logger.warning(
                        f"Could not write pretrained load report: {report_exc}"
                    )

                if strict_load:
                    if (
                        len(shape_mismatched_required) > 0
                        or len(missing_required) > 0
                        or len(msg.unexpected_keys) > 0
                    ):
                        raise RuntimeError(
                            "Strict load requires all non-excluded target weights to match."
                        )
                    self.logger.info("Strict pretrained load passed.")

            fail_on_bad = bool(
                getattr(trainer_cfg, "fail_on_bad_pretrained_load", False)
            )
            if fail_on_bad and not load_ok:
                raise RuntimeError(
                    "Pretrained load is incomplete. "
                    f"required={len(loaded_required)}/{len(required_keys)}, "
                    f"shape_mismatch={len(shape_mismatched_required)}. "
                    "See pretrained_load_report.json for details."
                )

            self._model_version = getattr(self, "_model_version", 0) + 1
            self._loaded_checkpoint_epoch = load_info["epoch"]
            return load_info

        except Exception as e:
            if self.rank == 0:
                self.logger.error(f"Smart Load Failed: {e}")
            fail_on_bad = bool(
                getattr(trainer_cfg, "fail_on_bad_pretrained_load", False)
            )
            if strict_load or fail_on_bad:
                raise
            return {"epoch": None}

    def _apply_linear_probe_freeze(self):
        model = self.unwrapped_model

        def freeze_module(m, name):
            if m is None:
                if self.rank == 0:
                    self.logger.info(f"Linear probe skip {name}: module is None")
                return
            for p in m.parameters():
                p.requires_grad = False

        # Freeze backbone and projection layers
        if hasattr(model, "image_encoder"):
            freeze_module(model.image_encoder, "image_encoder")
        if getattr(model, "text_encoder", None) is not None:
            freeze_module(model.text_encoder, "text_encoder")
        if hasattr(model, "image_proj"):
            freeze_module(model.image_proj, "image_proj")
        if getattr(model, "text_proj", None) is not None:
            freeze_module(model.text_proj, "text_proj")
        if hasattr(model, "logit_scale"):
            model.logit_scale.requires_grad = False

        # Unfreeze classifier heads
        if (
            hasattr(model, "abnormality_classifier")
            and model.abnormality_classifier is not None
        ):
            for p in model.abnormality_classifier.parameters():
                p.requires_grad = True
        if hasattr(model, "classifier") and model.classifier is not None:
            for p in model.classifier.parameters():
                p.requires_grad = True

        if self.rank == 0:
            self.logger.info("Linear probe: frozen encoders and a strict linear head.")

    def save_checkpoint(self, epoch, metrics, classes=None):
        checkpoint_dir = getattr(self.config.save, "checkpoint_dir", "./checkpoints")
        if self.rank == 0:
            os.makedirs(checkpoint_dir, exist_ok=True)
        self._barrier()

        should_export_best = torch.zeros(1, dtype=torch.long, device=self.device)

        if self.rank == 0:
            metrics_changed = False
            tgt = getattr(self.config.metrics, "best", "macro_auc")
            if tgt not in metrics:
                raise KeyError(f"Selection metric {tgt!r} is not available.")
            curr_best_metric = metrics[tgt]
            if curr_best_metric > self.best_metrics.get(tgt, -1.0):
                self.best_metrics[tgt] = curr_best_metric
                self.best_metrics["best_metric_name"] = tgt
                self.best_metrics["best_metric_epoch"] = epoch + 1
                self.best_metrics["best_metric_metrics"] = self._snapshot_metrics(
                    metrics, classes
                )
                should_export_best[0] = 1
                metrics_changed = True
                self.logger.info(f"Best {tgt}: {curr_best_metric:.4f}")

            curr_loss = metrics.get("total_loss", float("inf"))
            if curr_loss < self.best_metrics.get("best_loss", float("inf")):
                self.best_metrics["best_loss"] = curr_loss
                self.best_metrics["best_loss_epoch"] = epoch + 1
                self.best_metrics["best_loss_metrics"] = self._snapshot_metrics(
                    metrics, classes
                )
                metrics_changed = True
                self.logger.info(f"Best Loss: {curr_loss:.4f}")

            if metrics_changed:
                self.save_best_metrics(self.best_metrics, checkpoint_dir, classes)

        if self.world_size > 1:
            dist.broadcast(should_export_best, src=0)

        client_state = {
            "epoch": epoch + 1,
            "metrics": metrics,
            "best_metrics": self.best_metrics,
        }

        self.model_engine.save_checkpoint(
            checkpoint_dir,
            tag="latest_model",
            client_state=client_state,
            save_latest=False,
        )

        if should_export_best[0] == 1 and self.rank == 0:
            self._export_clean_state_dict(
                checkpoint_dir, "model_best_metric.pt", epoch, metrics, classes
            )

    def _export_clean_state_dict(
        self, checkpoint_dir, filename, epoch, metrics, classes
    ):
        if self.rank != 0:
            return
        output_path = os.path.join(checkpoint_dir, filename)
        try:
            state_dict = self.unwrapped_model.state_dict()
            torch.save(
                {
                    "state_dict": state_dict,
                    "metrics": metrics,
                    "classes": classes,
                    "epoch": epoch + 1,
                },
                output_path,
            )
            self.logger.info(f"[Clean Export] Saved to {output_path}")
            full_metrics = getattr(self, "_last_full_validation_metrics", {})
            if "class_thresholds" in full_metrics:
                thresholds_path = os.path.join(checkpoint_dir, "thresholds.json")
                self.save_validation_thresholds(
                    thresholds_path, classes, epoch + 1
                )
        except Exception as e:
            self.logger.error(f"Export failed: {e}")
            raise

    def save_validation_thresholds(self, path, classes, epoch=None):
        full = getattr(self, "_last_full_validation_metrics", {})
        if (
            full.get("threshold_policy") != "validation_fitted"
            or "class_thresholds" not in full
            or getattr(self, "_last_validation_model_version", None)
            != getattr(self, "_model_version", 0)
        ):
            raise ValueError(
                "Threshold export requires validation calibration of the current model weights."
            )
        payload = {
            "classes": list(classes),
            "score_source": get_score_source(self.config.metrics),
            "thresholds": np.asarray(full["class_thresholds"]).tolist(),
            "epoch": epoch,
        }
        if "zeroshot_class_thresholds" in full:
            payload["zeroshot_thresholds"] = np.asarray(
                full["zeroshot_class_thresholds"]
            ).tolist()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        temporary = f"{path}.{os.getpid()}.tmp"
        with open(temporary, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, allow_nan=False)
        os.replace(temporary, path)

    def train(self, train_dataloader, val_dataloader=None, classes=None):
        if val_dataloader:
            if self.rank == 0:
                self.logger.info("Running Sanity Check...")
            try:
                limit = getattr(
                    getattr(self.config, "trainer", {}), "eval_limit_batches", None
                )
                s_metrics, _ = self.validate(
                    val_dataloader, limit_batches=2 if limit is None else limit
                )
                if self.rank == 0:
                    s_str = self._format_metrics(s_metrics)
                    self.logger.info(f"Sanity Check Passed! {s_str}")
            except Exception as e:
                if self.rank == 0:
                    self.logger.error(f"Sanity Check Failed: {e}")
                raise

        self._barrier()
        self.on_before_training_start(train_dataloader)
        self._barrier()

        total_epochs = getattr(self.config.trainer, "epochs", 100)
        eval_iter = getattr(self.config.trainer, "eval_iteration", 0)

        for epoch in range(self.start_epoch, total_epochs):
            # Apply optional loss schedule (contrastive/classification weights)
            self._apply_loss_schedule(epoch)

            if hasattr(train_dataloader.sampler, "set_epoch"):
                train_dataloader.sampler.set_epoch(epoch)

            train_metrics = self.train_epoch(
                train_dataloader,
                val_dataloader,
                epoch,
                classes,
                {"active": eval_iter > 0, "interval": eval_iter},
            )

            self._barrier()

            val_metrics = None
            if val_dataloader and self._should_run_eval(epoch):
                limit = getattr(
                    getattr(self.config, "trainer", {}), "eval_limit_batches", None
                )
                val_metrics, val_df = self.validate(val_dataloader, limit_batches=limit)
                if self.rank == 0:
                    self._log_metrics(epoch + 1, train_metrics, val_metrics)
                    self.save_validation_report(epoch, val_metrics, val_df, classes)
                    self._tb_add_metrics("Val", val_metrics, epoch + 1)

            save_metrics = val_metrics if val_metrics else train_metrics
            self.save_checkpoint(epoch, save_metrics, classes)

            if self.es_patience > 0 and val_metrics:
                if self._check_early_stopping(val_metrics):
                    break

            if self.rank == 0:
                self._tb_add_metrics("TrainEpoch", train_metrics, epoch + 1)

    def train_epoch(self, dataloader, val_dataloader, epoch, classes, iter_eval_config):
        self.current_epoch = epoch
        self.current_step_in_epoch = 0
        self.current_epoch_total_steps = len(dataloader)
        self.model_engine.train()
        epoch_metrics = {}
        pbar = (
            tqdm(dataloader, desc=f"Epoch {epoch+1}") if self.rank == 0 else dataloader
        )
        seen_samples = 0

        for step, batch in enumerate(pbar):
            self.current_step_in_epoch = step
            batch = self._prepare_batch(batch)

            # count samples for logging (per-rank)
            bs = self._get_batch_size(batch)
            if bs > 0:
                seen_samples += bs

            outputs = self.model(batch)
            loss_dict = self.compute_loss(outputs, batch)

            is_update_step = True
            if hasattr(self.model_engine, "is_gradient_accumulation_boundary"):
                try:
                    is_update_step = bool(
                        self.model_engine.is_gradient_accumulation_boundary()
                    )
                except Exception:
                    is_update_step = True

            self.model_engine.backward(loss_dict["total_loss"])
            self.model_engine.step()
            if is_update_step:
                self.on_after_optimizer_step()

            loss_dict["total_loss"] = loss_dict["total_loss"].item()
            self._update_metrics(epoch_metrics, loss_dict)

            if self.rank == 0:
                pbar.set_postfix(self._format_metrics(loss_dict))
                if (
                    self.writer
                    and step % getattr(self.config.trainer, "log_steps", 100) == 0
                ):
                    gs = epoch * len(dataloader) + step
                    for k, v in loss_dict.items():
                        v = self._scalar_metric_value(v)
                        if isinstance(v, (int, float, np.number)):
                            self.writer.add_scalar(f"Train/{k}", float(v), gs)

            if (
                iter_eval_config["active"]
                and (step + 1) % iter_eval_config["interval"] == 0
            ):
                limit = getattr(
                    getattr(self.config, "trainer", {}), "eval_limit_batches", None
                )
                v_metrics, v_df = self.validate(val_dataloader, limit_batches=limit)
                self.save_checkpoint(epoch, v_metrics, classes)
                gs = epoch * len(dataloader) + step
                self._tb_add_metrics("ValIter", v_metrics, gs)
                self.model_engine.train()

        # log global samples processed for the epoch
        if self.world_size > 1:
            s = torch.tensor(seen_samples, device=self.device, dtype=torch.long)
            dist.all_reduce(s, op=dist.ReduceOp.SUM)
            seen_samples = int(s.item())

        if self.rank == 0:
            self.logger.info(f"Epoch {epoch+1} processed samples: {seen_samples}")

        return self._sync_metrics(
            self._compute_average_metrics(epoch_metrics, len(dataloader))
        )

    def _should_run_eval(self, epoch):
        """
        Flexible eval schedule:
        - default: every eval_epochs
        - optional schedule:
            eval_start_epoch: int (1-based)
            eval_interval_early: int
            eval_transition_epoch: int (1-based)
            eval_interval_late: int
        """
        cfg = getattr(self.config, "trainer", {})
        epoch_num = epoch + 1

        use_sched = any(
            hasattr(cfg, k)
            for k in (
                "eval_start_epoch",
                "eval_interval_early",
                "eval_interval_late",
                "eval_transition_epoch",
            )
        )
        if not use_sched:
            return (epoch_num % int(getattr(cfg, "eval_epochs", 1) or 1)) == 0

        start = int(getattr(cfg, "eval_start_epoch", 1) or 1)
        if epoch_num < start:
            return False

        transition = getattr(cfg, "eval_transition_epoch", None)
        early = getattr(cfg, "eval_interval_early", None)
        late = getattr(cfg, "eval_interval_late", None)

        if transition is not None:
            transition = int(transition)
            if epoch_num < transition:
                interval = int(early or getattr(cfg, "eval_epochs", 1) or 1)
            else:
                interval = int(late or 1)
        else:
            interval = int(early or late or getattr(cfg, "eval_epochs", 1) or 1)

        return (epoch_num % interval) == 0

    def _set_loss_weights(self, cw=None, cls_w=None):
        if cw is not None:
            cw = float(cw)
            self.loss_wrapper.contrastive_weight = cw
            setattr(self.config.loss, "contrastive_weight", cw)
        if cls_w is not None:
            cls_w = float(cls_w)
            self.loss_wrapper.classification_weight = cls_w
            setattr(self.config.loss, "classification_weight", cls_w)

    def _apply_loss_schedule(self, epoch):
        cfg = getattr(self.config, "loss", {})
        epoch_num = epoch + 1

        schedule = getattr(cfg, "schedule", None)
        ramp = getattr(cfg, "ramp", None)
        if not schedule and not ramp:
            return

        cw = cls_w = None
        if schedule:
            selected = None
            for item in schedule:
                until = item.get("until_epoch", -1)
                if until is None:
                    continue
                if int(until) <= 0 or epoch_num <= int(until):
                    selected = item
                    break
            if selected is None:
                selected = schedule[-1]

            cw = selected.get("contrastive_weight", None)
            cls_w = selected.get("classification_weight", None)
        elif ramp:
            start = int(ramp.get("start_epoch", 1))
            end = int(ramp.get("end_epoch", start))
            if end <= start:
                t = 1.0
            elif epoch_num <= start:
                t = 0.0
            elif epoch_num >= end:
                t = 1.0
            else:
                t = (epoch_num - start) / float(end - start)

            def lerp(a, b, tval):
                return a + (b - a) * tval

            cws = float(
                ramp.get("contrastive_start", getattr(cfg, "contrastive_weight", 0.0))
            )
            cwe = float(ramp.get("contrastive_end", cws))
            cls_s = float(
                ramp.get(
                    "classification_start", getattr(cfg, "classification_weight", 0.0)
                )
            )
            cls_e = float(ramp.get("classification_end", cls_s))

            cw = lerp(cws, cwe, t)
            cls_w = lerp(cls_s, cls_e, t)

        self._set_loss_weights(cw=cw, cls_w=cls_w)

        # Log only when values change
        current = (
            self.loss_wrapper.contrastive_weight,
            self.loss_wrapper.classification_weight,
        )
        if self._last_loss_weights != current and self.rank == 0:
            self.logger.info(
                f"Loss weights @epoch {epoch_num}: "
                f"contrastive={current[0]:.4f}, classification={current[1]:.4f}"
            )
        self._last_loss_weights = current

    def _check_early_stopping(self, metrics):
        """Select the stop decision on rank zero and synchronize every worker."""

        stop_signal = torch.tensor([0], dtype=torch.long, device=self.device)

        if self.rank == 0:
            current = metrics.get(self.es_metric, metrics.get("total_loss"))
            if current is None:
                self.logger.warning(
                    f"[EarlyStop] Metric '{self.es_metric}' not found in metrics. "
                    "Skipping early stopping for this epoch."
                )
                stop_signal[0] = 0
                if self.world_size > 1:
                    dist.broadcast(stop_signal, src=0)
                return False

            if self.es_best_score is None:
                self.es_best_score = current
                is_improved = True
                self.logger.info(
                    f"[EarlyStop] Initial best score ({self.es_metric}): {current:.4f}"
                )
            else:
                if self.es_mode == "min":
                    is_improved = current < (self.es_best_score - self.es_min_delta)
                else:
                    is_improved = current > (self.es_best_score + self.es_min_delta)

            if is_improved:
                self.es_best_score = current
                self.es_counter = 0
                self.logger.info(
                    f"[EarlyStop] Metric improved ({self.es_metric})! "
                    f"New Best: {current:.4f} (Counter reset to 0)"
                )
            else:
                self.es_counter += 1
                self.logger.info(
                    f"[EarlyStop] No improvement ({self.es_metric}). "
                    f"Counter: {self.es_counter}/{self.es_patience} (Best: {self.es_best_score:.4f})"
                )

            if self.es_counter >= self.es_patience:
                self.logger.info(
                    f"[EarlyStop] Patience exhausted ({self.es_patience} epochs). Stopping training!"
                )
                stop_signal[0] = 1

        if self.world_size > 1:
            dist.broadcast(stop_signal, src=0)

        return stop_signal.item() == 1

    def _log_trainable_parameters(self):
        model = self.unwrapped_model
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        ratio = (trainable / total * 100) if total > 0 else 0.0
        self.logger.info(
            f"Trainable params: {trainable/1e6:.2f}M / {total/1e6:.2f}M ({ratio:.1f}% active)"
        )

    def get_optimizer_params(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def _prepare_batch(self, batch):
        target_dtype = torch.bfloat16
        try:
            target_dtype = next(self.model.parameters()).dtype
        except StopIteration:
            pass
        return self._move_recursive(batch, target_dtype)

    def _move_recursive(self, batch, dtype):
        if isinstance(batch, torch.Tensor):
            t = batch.to(self.device)
            return t.to(dtype=dtype) if torch.is_floating_point(t) else t
        if isinstance(batch, dict):
            return {k: self._move_recursive(v, dtype) for k, v in batch.items()}
        if isinstance(batch, list):
            return [self._move_recursive(v, dtype) for v in batch]
        return batch

    def _sync_metrics(self, d):
        if self.world_size <= 1:
            return d
        synced = {}
        for k, v in d.items():
            if isinstance(v, (int, float, np.number)):
                t = torch.tensor(float(v), device=self.device)
                dist.all_reduce(t, op=dist.ReduceOp.SUM)
                synced[k] = (t / self.world_size).item()
            else:
                synced[k] = v
        return synced

    def _tb_add_metrics(self, prefix, metrics, step):
        if self.rank != 0 or self.writer is None or not isinstance(metrics, dict):
            return
        for k, v in metrics.items():
            # skip non-scalar or empty
            if isinstance(v, (list, tuple, dict)):
                continue
            if isinstance(v, np.ndarray) and v.size != 1:
                continue
            if torch.is_tensor(v):
                if v.numel() != 1:
                    continue
                v = v.item()
            if isinstance(v, (np.generic, float, int)):
                try:
                    self.writer.add_scalar(f"{prefix}/{k}", float(v), step)
                except Exception:
                    continue

    def _setup_logging(self):
        import logging

        log_dir = getattr(self.config.save, "log_dir", "./logs")
        os.makedirs(log_dir, exist_ok=True)
        logger = logging.getLogger(__name__)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            fmt = logging.Formatter(
                f"%(asctime)s - [rank {self.rank}] - %(levelname)s - %(message)s"
            )
            if self.rank == 0:
                fh = logging.FileHandler(os.path.join(log_dir, "train_rank_0.log"))
                fh.setFormatter(fmt)
                logger.addHandler(fh)
                sh = logging.StreamHandler()
                sh.setFormatter(fmt)
                logger.addHandler(sh)
            else:
                logger.addHandler(logging.NullHandler())
        return logger

    def _scalar_metric_value(self, v):
        if torch.is_tensor(v):
            if v.numel() != 1:
                return None
            return v.detach().item()
        if isinstance(v, np.ndarray):
            if v.size != 1:
                return None
            return v.item()
        if isinstance(v, (list, tuple)):
            if len(v) != 1:
                return None
            return self._scalar_metric_value(v[0])
        if isinstance(v, np.generic):
            return self._scalar_metric_value(v.item())
        return v if isinstance(v, (int, float, bool)) else None

    def _update_metrics(self, d, loss):
        for k, v in loss.items():
            v = self._scalar_metric_value(v)
            if not isinstance(v, (int, float, np.number)):
                continue
            if k not in d:
                d[k] = []
            d[k].append(float(v))

    def _compute_average_metrics(self, d, n):
        return {k: sum(v) / len(v) for k, v in d.items() if v}

    def _get_batch_size(self, batch):
        if batch is None:
            return 0
        try:
            if isinstance(batch, dict):
                if "targets" in batch and isinstance(batch["targets"], dict):
                    if "classification_labels" in batch["targets"]:
                        return int(batch["targets"]["classification_labels"].shape[0])
                if "text_global" in batch:
                    return int(len(batch["text_global"]))
                if "images" in batch and len(batch["images"]) > 0:
                    first_key = next(iter(batch["images"].keys()))
                    return int(batch["images"][first_key].shape[0])
        except Exception:
            return 0
        return 0

    def _format_metrics(self, d):
        formatted = {}
        for k, v in d.items():
            v = self._scalar_metric_value(v)
            if v is None:
                continue

            if isinstance(v, (float, np.float32, np.float64)):
                formatted[k] = f"{v:.4f}"
            else:
                formatted[k] = str(v)
        return formatted

    def _snapshot_metrics(self, metrics, classes=None):
        snapshot = {}
        for key, value in metrics.items():
            if torch.is_tensor(value):
                if value.numel() == 1:
                    snapshot[key] = value.item()
                else:
                    snapshot[key] = value.detach().cpu().tolist()
            elif isinstance(value, np.ndarray):
                snapshot[key] = value.tolist()
            elif isinstance(value, np.generic):
                snapshot[key] = value.item()
            else:
                snapshot[key] = copy.deepcopy(value)

        if classes is not None:
            snapshot["_class_names"] = list(classes)
            class_maps = self._build_class_metric_maps(snapshot, classes)
            if class_maps:
                snapshot["class_metrics_by_name"] = class_maps
        return snapshot

    def _build_class_metric_maps(self, snapshot, classes):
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
                values = snapshot.get(key, None)
                if not isinstance(values, list) or len(values) != n_classes:
                    continue
                result[key] = {str(classes[i]): values[i] for i in range(n_classes)}
        return result

    def _log_metrics(self, ep, tr, val):
        self.logger.info(
            f"Epoch {ep}:\n  Train: {self._format_metrics(tr)}\n  Val: {self._format_metrics(val)}"
        )

    def save_best_metrics(self, metrics, checkpoint_dir, classes):
        with open(os.path.join(checkpoint_dir, "best_metrics.json"), "w") as f:
            json.dump(metrics, f, indent=4, cls=NumpyEncoder)

    def save_validation_report(self, epoch, metrics, predictions_df, classes):
        if self.rank != 0:
            return
        report_dir = os.path.join(
            getattr(self.config.save, "log_dir", "./logs"), "reports"
        )
        os.makedirs(report_dir, exist_ok=True)
        metrics_for_file = getattr(self, "_last_full_validation_metrics", metrics)
        metrics_payload = self._snapshot_metrics(metrics_for_file, classes)
        with open(os.path.join(report_dir, f"metrics_epoch_{epoch+1}.json"), "w") as f:
            json.dump(metrics_payload, f, indent=4, cls=NumpyEncoder)
        if predictions_df is not None:
            predictions_df.to_csv(
                os.path.join(report_dir, f"predictions_epoch_{epoch+1}.csv"),
                index=False,
            )
