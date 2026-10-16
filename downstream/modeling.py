"""Pretrained visual encoder and task-specific classification head."""

from pathlib import Path

import torch
from torch import nn
from easydict import EasyDict

from network.image_encoder import create_image_encoder
from downstream.utils import validate_classifier_strategy


def build_backbone(cfg):
    image = dict(cfg["image"])
    image["model_size"] = image.get("model_size", image.get("model_id", "L"))
    config = EasyDict(image=image, checkpoint_grad=False)
    return create_image_encoder(config), int(image["img_dim"])


def build_classification_head(feat_dim, num_classes, strategy="downstream_classifier", hidden_dims=(1024, 512),
                              dropout=0.2, use_layernorm=True):
    strategy = validate_classifier_strategy(strategy)
    if strategy == "linear_probe":
        return nn.Linear(feat_dim, num_classes)
    layers, width = [], feat_dim
    if use_layernorm:
        layers.append(nn.LayerNorm(width))
    for hidden in hidden_dims:
        layers.append(nn.Linear(width, int(hidden)))
        width = int(hidden)
        if use_layernorm:
            layers.append(nn.LayerNorm(width))
        layers.extend([nn.GELU(), nn.Dropout(dropout)])
    layers.append(nn.Linear(width, num_classes))
    return nn.Sequential(*layers)


def load_pretrained_weights(model, path):
    """Load a trusted exported checkpoint, requiring complete matching backbone weights."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError("Provide an exported pretrained .pt file, not a checkpoint directory.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint
    for key in ("state_dict", "module", "model_state_dict", "model"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    if not isinstance(state, dict):
        raise ValueError("Checkpoint must contain a tensor state dictionary.")
    target, selected = model.state_dict(), {}
    for name, tensor in state.items():
        if not torch.is_tensor(tensor):
            continue
        name = name.removeprefix("module.").removeprefix("_orig_mod.")
        for prefix in ("image_encoder.", "backbone."):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        if name in target:
            if tensor.shape != target[name].shape:
                raise ValueError(f"Backbone shape mismatch for {name}; match the pretrained architecture.")
            if name in selected:
                raise ValueError(f"Ambiguous duplicated backbone key: {name}")
            selected[name] = tensor
    missing = sorted(set(target) - set(selected))
    if missing:
        raise ValueError(f"Pretrained backbone incomplete: {len(missing)} missing keys; first: {missing[:3]}")
    model.load_state_dict(selected, strict=True)
    model.requires_grad_(False)
    model.eval()
    return path
