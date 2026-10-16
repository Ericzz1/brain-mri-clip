from contextlib import nullcontext
import json

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
from tqdm import tqdm

from network.bert import _tokenize_text
from trainer.base_trainer import BaseTrainer
from utils.distributed_utils import all_gather_tensor, all_gather_with_grad
from utils.metrics import compute_metrics, compute_retrieval_metrics, fit_classification_thresholds
from utils.tools import get_score_source, needs_similarity_metrics


class CLIPTrainer(BaseTrainer):
    def __init__(self, config, rank=0, world_size=1):
        super().__init__(config, rank, world_size)
        self.main_name = config.image.model

    def _init_model(self):
        from network.clip import DynamicPairCLIP
        return DynamicPairCLIP(config=self.config).to(self.device)

    def get_optimizer_params(self):
        model = self.unwrapped_model
        lr = float(self.config.trainer.lr)
        wd = float(getattr(self.config.trainer, "weight_decay", 1e-6))
        text_multiplier = float(getattr(self.config.trainer, "text_lr_mult", 0.1))
        groups = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            param_lr = lr * text_multiplier if name.startswith("text_encoder.") else lr
            decay = 0.0 if param.ndim <= 1 or name.endswith(".bias") else wd
            groups.setdefault((param_lr, decay), []).append(param)
        return [{"params": params, "lr": rate, "weight_decay": decay}
                for (rate, decay), params in groups.items()]

    def _prepare_batch(self, batch):
        if bool(getattr(self.config, "use_text", True)):
            batch["input_ids"], batch["attention_mask"] = _tokenize_text(
                batch["text_global"], self.unwrapped_model.tokenizer,
                int(getattr(self.config.text, "max_length", 512)),
            )
        return super()._prepare_batch(batch)

    def _encode_query_prompts(self, query_text, num_classes, max_length):
        if not query_text:
            raise ValueError("Similarity evaluation requires a class prompt file.")
        if isinstance(query_text, str):
            query_text = [query_text]
        if len(query_text) % num_classes:
            raise ValueError("Each class must have the same number of text prompts.")
        key = tuple(query_text)
        cache = self._zero_shot_query_feature_cache
        if key not in cache:
            ids, mask = _tokenize_text(query_text, self.unwrapped_model.tokenizer, max_length)
            features = self.unwrapped_model.encode_text(ids.to(self.device), mask.to(self.device))
            features = features.view(num_classes, -1, features.shape[-1]).mean(1)
            cache[key] = torch.nn.functional.normalize(features.float(), dim=-1).detach()
        return cache[key]

    def _compute_zero_shot_probs(self, outputs, batch):
        classes = batch["targets"]["classification_labels"].shape[1]
        query = self._encode_query_prompts(
            batch["targets"].get("query_text"), classes,
            int(getattr(self.config.text, "max_length", 512)),
        )
        features = torch.nn.functional.normalize(outputs["features"].float(), dim=-1)
        return torch.sigmoid((features @ query.T) * outputs["logit_scale"].float())

    def compute_loss(self, outputs, batch):
        loss_outputs = dict(outputs)
        if self.loss_wrapper.contrastive_weight:
            images, texts = outputs["features"], outputs["text_features"]
            if self.world_size > 1 and self.model.training:
                images, texts = all_gather_with_grad(images), all_gather_with_grad(texts)
            loss_outputs["inter_sim"] = (images @ texts.T) * outputs["logit_scale"]
            loss_outputs["distributed_training"] = self.world_size > 1 and self.model.training
        return self.loss_wrapper.compute_total_loss(loss_outputs, batch)

    def _classification_metrics(self, p, y, classes, calibrate, prefix=""):
        if calibrate:
            ts = fit_classification_thresholds(
                p, y, strategy=getattr(self.config.metrics, "threshold_strategy", "max_f1"),
            )
        else:
            ts = 0.5
            path = getattr(self.config.metrics, "thresholds_file", None)
            if path:
                with open(path, encoding="utf-8") as f:
                    saved = json.load(f)
                if saved.get("classes") != list(classes):
                    raise ValueError("Threshold class order does not match the evaluation labels.")
                if saved.get("score_source") != get_score_source(self.config.metrics):
                    raise ValueError("Thresholds must match the evaluated score source.")
                checkpoint_epoch = getattr(self, "_loaded_checkpoint_epoch", None)
                if checkpoint_epoch is not None and saved.get("epoch") != checkpoint_epoch:
                    raise ValueError("Thresholds were selected for a different checkpoint epoch.")
                threshold_key = "zeroshot_thresholds" if prefix else "thresholds"
                if threshold_key not in saved:
                    raise ValueError(f"Threshold file is missing {threshold_key}.")
                ts = saved[threshold_key]
        metrics = compute_metrics(p, y, thresholds=ts)
        if prefix:
            return {f"{prefix}_{k}": v for k, v in metrics.items()}
        return metrics

    @torch.no_grad()
    def validate(self, dataloader, limit_batches=None, calibrate=True):
        self.model.eval()
        model = self.unwrapped_model
        dataset = dataloader.dataset
        classes = dataset.classes
        k, d = len(classes), int(self.config.contrastive.proj_dim)
        source = get_score_source(self.config.metrics)
        extra = needs_similarity_metrics(self.config.metrics) and source != "similarity"
        retrieval = bool(getattr(self.config.metrics, "retrieval", False))
        local = {name: [] for name in ("p", "y", "sim", "image", "text")}
        case_ids, loss_sums, count = [], {}, 0
        self._zero_shot_query_feature_cache = {}
        amp = self.device.type == "cuda" and bool(getattr(self.config.trainer, "use_amp", True))
        iterator = tqdm(dataloader, desc="Validation" if calibrate else "Test") if self.rank == 0 else dataloader
        for step, batch in enumerate(iterator):
            if limit_batches is not None and step >= int(limit_batches):
                break
            if batch is None:
                raise RuntimeError("Evaluation cannot silently discard unreadable samples.")
            case_ids.extend(batch["metadata"]["case_id"])
            batch = self._prepare_batch(batch)
            ctx = torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp) if amp else nullcontext()
            with ctx:
                outputs = model(batch)
                losses = self.compute_loss(outputs, batch)
            y = batch["targets"]["classification_labels"].detach().float()
            n = len(y)
            count += n
            for name, value in losses.items():
                loss_sums[name] = loss_sums.get(name, 0.0) + float(value) * n
            local["y"].append(y)
            if source == "similarity" or extra:
                sim = self._compute_zero_shot_probs(outputs, batch)
            local["p"].append(sim if source == "similarity" else outputs["probs"].detach().float())
            if extra:
                local["sim"].append(sim)
            if retrieval:
                local["image"].append(outputs["features"].detach().float())
                local["text"].append(outputs["text_features"].detach().float())

        gathered = {}
        for name in ("p", "y") + (("sim",) if extra else ()) + (("image", "text") if retrieval else ()):
            width = d if name in ("image", "text") else k
            tensor = torch.cat(local[name]) if local[name] else torch.empty((0, width), device=self.device)
            gathered[name] = all_gather_tensor(tensor).cpu()
        if self.world_size > 1:
            objects = [None] * self.world_size
            dist.all_gather_object(objects, (case_ids, loss_sums, count))
        else:
            objects = [(case_ids, loss_sums, count)]
        global_ids = [c for ids, _, _ in objects for c in ids]
        if len(global_ids) != len(set(global_ids)) or len(global_ids) != len(gathered["y"]):
            raise RuntimeError("Evaluation contains duplicate case IDs or misaligned feature rows.")
        if limit_batches is None and len(global_ids) != len(dataset):
            raise RuntimeError("Evaluation did not cover the complete requested dataset.")

        full, frame = {}, None
        if self.rank == 0:
            p, y = (gathered[name].numpy() for name in ("p", "y"))
            full.update(self._classification_metrics(p, y, classes, calibrate))
            full["threshold_policy"] = "validation_fitted" if calibrate else (
                "validation_file" if getattr(self.config.metrics, "thresholds_file", None) else "fixed_0.5"
            )
            total = sum(n for _, _, n in objects)
            for name in set().union(*(losses.keys() for _, losses, _ in objects)):
                full[name] = sum(losses.get(name, 0) for _, losses, _ in objects) / total
            full["evaluation_case_count"] = total
            if extra:
                full.update(self._classification_metrics(gathered["sim"].numpy(), y, classes, calibrate, "zeroshot"))
            if retrieval:
                full.update(compute_retrieval_metrics(
                    gathered["image"], gathered["text"], gathered["y"],
                    device=self.device,
                ))
            pred = full["predicted_labels"]
            frame = pd.DataFrame({
                "CaseID": global_ids,
                "GT": [";".join(classes[j] for j in np.flatnonzero(row)) for row in y.astype(bool)],
                "Prediction": [";".join(classes[j] for j in np.flatnonzero(row)) for row in pred],
                "MaxProb": p.max(1),
            })
        if self.world_size > 1:
            obj = [full]
            dist.broadcast_object_list(obj, src=0)
            full = obj[0]
        self._last_full_validation_metrics = full
        self._last_validation_model_version = getattr(self, "_model_version", 0) if calibrate else None
        self._zero_shot_query_feature_cache = None
        scalars = {name: value for name, raw in full.items()
                   if (value := self._scalar_metric_value(raw)) is not None}
        return scalars, frame


def create_trainer(config, rank=0, world_size=1):
    if not config.use_image:
        raise ValueError("CLIPTrainer requires use_image=true.")
    needs_text = float(config.loss.contrastive_weight) > 0 or (
        needs_similarity_metrics(config.metrics)
    )
    if needs_text and not config.use_text:
        raise ValueError("The selected loss or metrics require use_text=true.")
    return CLIPTrainer(config, rank, world_size)
