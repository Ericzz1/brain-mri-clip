import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset

from .dataset import collate_fn
from utils.distributed_utils import DistributedEvalSampler, all_gather_tensor
from utils.run_artifacts import content_id, mapping_id


class IndexedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return index, self.dataset[index]


def collate_indexed(batch):
    indices, samples = zip(*batch)
    return torch.tensor(indices, dtype=torch.long), collate_fn(samples)


def feature_manifest(dataset, cfg, checkpoint, *, device, backbone):
    device = torch.device(device)
    amp = device.type == "cuda" and bool(cfg["trainer"].get("use_bf16", True))
    precision = {
        "device_type": device.type,
        "autocast_enabled": amp,
        "autocast_dtype": str(torch.bfloat16) if amp else None,
        "parameter_dtypes": sorted({str(p.dtype) for p in backbone.parameters() if p.is_floating_point()}),
        "buffer_dtypes": sorted({str(b.dtype) for b in backbone.buffers() if b.is_floating_point()}),
        "feature_storage_dtype": str(torch.float32),
    }
    inputs = []
    for item in dataset.data:
        mapping = dataset._mapping_for_item(item)
        paths = dataset._resolve_modalities(item, mapping)
        resolved = {}
        for modality, path in sorted(paths.items()):
            path = Path(path).resolve()
            stat = path.stat()
            resolved[modality] = {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        inputs.append({"case_id": str(item["case_id"]), "label": item["label"], "images": resolved})
    root = Path(__file__).resolve().parent.parent
    sources = ("downstream/features.py", "downstream/modeling.py", "downstream/dataset.py", "downstream/transforms.py",
               "network/image_encoder.py", "network/vit3d.py", "network/mednext.py")
    return {"checkpoint_id": content_id(checkpoint), "image_config": cfg["image"],
            "data_config": {k: cfg["data"].get(k) for k in ("available_modalities", "modality_map")},
            "extraction_precision": precision,
            "source_ids": {name: content_id(root / name) for name in sources}, "inputs": inputs}


@torch.no_grad()
def extract_features(backbone, dataset, cfg, device, checkpoint, cache_dir):
    rank = dist.get_rank() if dist.is_initialized() else 0
    device = torch.device(device)
    manifest = feature_manifest(dataset, cfg, checkpoint, device=device, backbone=backbone)
    amp = manifest["extraction_precision"]["autocast_enabled"]
    cache_id = mapping_id(manifest)
    path = Path(cache_dir) / f"{cache_id}.pt"
    if path.exists():
        cached = torch.load(path, map_location="cpu", weights_only=True)
        x = cached["features"]
        if cached.get("manifest") != manifest or x.shape != (len(dataset), int(cfg["image"]["img_dim"])):
            raise ValueError("Feature cache metadata or shape mismatch.")
        if not torch.isfinite(x).all():
            raise ValueError("Non-finite cached features.")
        return x, cache_id
    indexed = IndexedDataset(dataset)
    workers = int(cfg["data"].get("num_workers", 4))
    loader = DataLoader(indexed, batch_size=int(cfg["trainer"]["batch_size"]),
                        sampler=DistributedEvalSampler(indexed) if dist.is_initialized() else None,
                        shuffle=False, num_workers=workers, collate_fn=collate_indexed)
    backbone.to(device).eval()
    local_indices, local_features = [], []
    error = None
    try:
        for indices, (images, modalities, _) in loader:
            images = {name: value.to(device) for name, value in images.items()}
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                features, _, _ = backbone(images, modalities)
            if features is None or len(features) != len(indices) or not torch.isfinite(features).all():
                raise RuntimeError("Backbone returned invalid features.")
            local_indices.append(indices.to(device))
            local_features.append(features.float())
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    if dist.is_initialized():
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
    else:
        errors = [error]
    if any(errors):
        raise RuntimeError(f"Feature extraction failed: {errors}")
    indices = torch.cat(local_indices) if local_indices else torch.empty(0, dtype=torch.long, device=device)
    features = torch.cat(local_features) if local_features else torch.empty((0, int(cfg["image"]["img_dim"])), device=device)
    indices, features = all_gather_tensor(indices), all_gather_tensor(features)
    if sorted(indices.cpu().tolist()) != list(range(len(dataset))):
        raise RuntimeError("Feature extraction must cover every sample exactly once.")
    features = features[indices.argsort()].cpu()
    if rank == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save({"features": features, "manifest": manifest}, temporary)
        temporary.replace(path)
    if dist.is_initialized():
        dist.barrier()
    return features, cache_id
