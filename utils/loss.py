"""Symmetric paired InfoNCE and multi-label BCE."""

import torch
import torch.distributed as dist
import torch.nn.functional as F


def clip_contrastive_loss(logits):
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1] or not len(logits):
        raise ValueError("Paired InfoNCE requires a non-empty square similarity matrix.")
    labels = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


class MultiTaskLoss:
    def __init__(self, config):
        self.contrastive_weight = float(config.loss.contrastive_weight)
        self.classification_weight = float(config.loss.classification_weight)
        if min(self.contrastive_weight, self.classification_weight) < 0:
            raise ValueError("Loss weights must be non-negative.")
        if self.contrastive_weight == 0 and self.classification_weight == 0:
            raise ValueError("At least one loss weight must be positive.")
    def compute_classification_loss(self, logits, targets, distributed_training=False):
        targets = targets.to(logits.dtype)
        if logits.shape != targets.shape:
            raise ValueError("BCE logits and targets must share [N,K] shape.")
        if not torch.all((targets == 0) | (targets == 1)):
            raise ValueError("BCE targets must be binary.")
        loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").float()
        denominator = torch.tensor(loss.numel(), device=loss.device, dtype=loss.dtype)
        scale = 1
        if distributed_training and dist.is_initialized():
            # DDP averages gradients; recover the global mean across labels.
            dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
            scale = dist.get_world_size()
        return loss.sum() * scale / denominator.clamp_min(1)

    def compute_total_loss(self, outputs, batch):
        total = outputs["features"].new_zeros(())
        result = {}
        if self.contrastive_weight:
            result["contrastive_loss"] = clip_contrastive_loss(outputs["inter_sim"])
            total = total + self.contrastive_weight * result["contrastive_loss"]
        if self.classification_weight:
            if "logits" not in outputs:
                raise ValueError("Diagnostic BCE requires classifier logits.")
            targets = batch["targets"]
            result["classification_loss"] = self.compute_classification_loss(
                outputs["logits"], targets["classification_labels"],
                outputs.get("distributed_training", False),
            )
            total = total + self.classification_weight * result["classification_loss"]
        result["total_loss"] = total
        return result
