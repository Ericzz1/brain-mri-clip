import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from network.image_encoder import create_image_encoder
from utils.tools import get_score_source


def l2norm(tensor):
    return F.normalize(tensor, dim=-1)


def _load_text_backbone(model_path):
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            use_fast=True,
            trust_remote_code=False,
            local_files_only=True,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load a tokenizer from text.model_path: {model_path}"
        ) from e

    try:
        text_encoder = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=False,
            local_files_only=True,
            attn_implementation="eager",
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load a text encoder from text.model_path: {model_path}"
        ) from e
    return tokenizer, text_encoder


class DynamicPairCLIP(nn.Module):
    """Joint vision-language-diagnosis model.

    The abnormality classifier operates on the projected image embedding, so
    diagnostic supervision directly shapes the shared embedding space.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.modalities = config.image.modalities
        self.num_classes = int(config.num_classes)

        img_dim = int(config.image.img_dim)
        proj_dim = int(config.contrastive.proj_dim)
        self.use_text = bool(getattr(config, "use_text", True))

        self.image_encoder = create_image_encoder(config)

        self.image_proj = nn.Linear(img_dim, proj_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.tokenizer = None
        self.text_encoder = None
        self.text_proj = None
        if self.use_text:
            model_path = str(getattr(config.text, "model_path", "") or "").strip()
            if not model_path:
                raise ValueError("text.model_path is empty. Please set a local model directory path.")
            model_path = os.path.expanduser(model_path)
            if not os.path.exists(model_path):
                raise FileNotFoundError(
                    "text.model_path must be a local existing path. "
                    f"Got: {model_path}"
                )
            self.tokenizer, self.text_encoder = _load_text_backbone(model_path)
            text_dim = int(
                getattr(getattr(self.text_encoder, "config", None), "hidden_size", 0)
                or getattr(config.text, "hidden_dim", 0)
                or 0
            )
            if text_dim <= 0:
                raise ValueError("Cannot resolve text hidden dim from model config or text.hidden_dim.")
            if int(getattr(config.text, "hidden_dim", text_dim) or text_dim) != text_dim:
                print(f"[TextEncoder] hidden_dim set to backbone dim={text_dim}.")
                config.text.hidden_dim = text_dim
            self.text_proj = nn.Linear(text_dim, proj_dim)

        self.text_pooling = "cls"
        if self.use_text:
            self.text_pooling = str(getattr(config.text, "pooling", "cls") or "cls").lower()
            if self.text_pooling not in ("cls", "mean", "last_token", "last"):
                raise ValueError("text.pooling must be one of ['cls', 'mean', 'last_token', 'last'].")

        self.use_abnormality_head = (
            float(getattr(config.loss, "classification_weight", 0.0) or 0.0) > 0
            or get_score_source(config.metrics) == "probability"
        )
        if self.use_abnormality_head:
            self.abnormality_classifier = nn.Linear(proj_dim, self.num_classes)
        else:
            self.abnormality_classifier = None

    def train(self, mode=True):
        super().train(mode)
        if bool(getattr(self.config.trainer, "linear_probe", False)):
            self.image_encoder.eval()
            if self.text_encoder is not None:
                self.text_encoder.eval()
            self.image_proj.eval()
            if self.text_proj is not None:
                self.text_proj.eval()
        return self

    def _pool_text_tokens(self, last_hidden_state, attention_mask):
        if self.text_pooling == "cls":
            return last_hidden_state[:, 0]
        if attention_mask is None:
            return last_hidden_state[:, -1] if self.text_pooling in ("last", "last_token") else last_hidden_state.mean(dim=1)

        mask = attention_mask.to(dtype=last_hidden_state.dtype)
        if self.text_pooling == "mean":
            mask_exp = mask.unsqueeze(-1)
            return (last_hidden_state * mask_exp).sum(dim=1) / mask_exp.sum(dim=1).clamp(min=1e-6)

        lengths = attention_mask.long().sum(dim=1).clamp(min=1) - 1
        batch_idx = torch.arange(last_hidden_state.size(0), device=last_hidden_state.device)
        return last_hidden_state[batch_idx, lengths]

    def encode_image(self, images, available_modalities):
        fused_features, _, modality_mask = self.image_encoder(images, available_modalities)
        if fused_features is None:
            return None, None, None
        img_feat = l2norm(self.image_proj(fused_features))
        return fused_features, img_feat, modality_mask

    def encode_text(self, input_ids, attention_mask):
        if self.text_encoder is None or self.text_proj is None:
            raise RuntimeError("Text encoding is unavailable when use_text=false.")
        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = self._pool_text_tokens(outputs.last_hidden_state, attention_mask)
        return l2norm(self.text_proj(pooled))

    def forward(self, batch):
        fused_features, img_feat, modality_mask = self.encode_image(
            batch["images"], batch["metadata"]["available_modalities"]
        )
        if fused_features is None:
            device = next(self.parameters()).device
            return {
                "features": torch.empty(0, self.config.contrastive.proj_dim, device=device),
                "text_features": torch.empty(0, self.config.contrastive.proj_dim, device=device),
                "inter_sim": torch.empty(0, 0, device=device),
            }

        logit_scale = self.logit_scale.exp().clamp(max=100.0)

        outputs = {
            "features": img_feat,
            "raw_image_features": fused_features,
            "logit_scale": logit_scale,
            "modality_mask": modality_mask,
        }

        if self.use_text:
            text_feat = self.encode_text(batch["input_ids"], batch["attention_mask"])
            outputs["text_features"] = text_feat
            outputs["inter_sim"] = torch.matmul(img_feat, text_feat.t()) * logit_scale

        if self.abnormality_classifier is not None:
            abnormality_logits = self.abnormality_classifier(img_feat)
            outputs["logits"] = abnormality_logits
            outputs["probs"] = torch.sigmoid(abnormality_logits)

        return outputs
