import os
import json
import torch
from torch.utils.data import Dataset

from .transforms import load_nifti, DownstreamPreprocessor


class DownstreamDataset(Dataset):
    def __init__(self, json_path, cfg):
        self.json_path = json_path

        with open(json_path, 'r') as f:
            self.data = json.load(f)
        if not isinstance(self.data, list) or not self.data:
            raise ValueError("Downstream input must be a non-empty record list.")
        if any(not isinstance(row, dict) or not all(k in row for k in ('case_id', 'image_path', 'label', 'dataset'))
               for row in self.data):
            raise ValueError("Every downstream record requires case_id, image_path, label and dataset.")

        self.dataset_info = cfg['dataset_info']
        self.image_cfg = cfg['image']
        self.requested_dataset = str(cfg['data'].get('dataset', '')).lower()
        self.available_modalities = (
            cfg['data'].get('available_modalities', []) or self.image_cfg.get('modalities', [])
        )
        self.modality_map = cfg['data'].get('modality_map', {}) or {}
        self._validate_records_and_mappings()
        self._apply_label_policy()

        self.proc = DownstreamPreprocessor({
            'target_spacing': self.image_cfg['target_spacing'],
            'resize_shape': self.image_cfg.get('resize_shape', None),
            'target_shape': self.image_cfg.get('target_shape', None),
            'crop_shape': self.image_cfg.get('crop_shape', self.image_cfg.get('target_shape', None)),
            'normalize': self.image_cfg.get('normalize', {'p_low': 1, 'p_high': 99, 'out_range': [-1.0, 1.0]}),
        })

    def _validate_records_and_mappings(self):
        if self.requested_dataset not in self.dataset_info:
            raise ValueError(
                f"data.dataset={self.requested_dataset!r} has no dataset_info entry."
            )

        record_datasets = {str(item['dataset']).lower() for item in self.data}
        if record_datasets != {self.requested_dataset}:
            raise ValueError(
                "Split records must contain exactly the configured dataset. "
                f"Expected {self.requested_dataset!r}, found {sorted(record_datasets)}."
            )

        supported = set(self.image_cfg.get('modalities', []))
        for dataset_name in record_datasets:
            mapping = self.dataset_info.get(dataset_name)
            if not isinstance(mapping, dict):
                raise ValueError(f"dataset_info.{dataset_name} must be a mapping.")
            suffixes, keys = mapping.get('suffixes'), mapping.get('keys')
            if (
                not isinstance(suffixes, list)
                or not isinstance(keys, list)
                or not suffixes
                or len(suffixes) != len(keys)
                or any(not isinstance(value, str) or not value for value in suffixes + keys)
            ):
                raise ValueError(
                    f"dataset_info.{dataset_name}.suffixes and keys must be non-empty "
                    "same-length string lists."
                )
            if (
                (mapping.get('include_class_names') or mapping.get('class_name_label_map'))
                and any(not str(item.get('class_name', '')).strip() for item in self.data)
            ):
                raise ValueError(
                    f"dataset_info.{dataset_name} requires a non-empty class_name in every split record."
                )
            mapped_keys = {self.modality_map.get(key, key) for key in keys}
            unsupported = sorted(mapped_keys - supported)
            if unsupported:
                raise ValueError(
                    f"dataset_info.{dataset_name} maps to unsupported modalities: {unsupported}."
                )

    def _mapping_for_item(self, item):
        dataset_name = str(item['dataset']).lower()
        mapping = self.dataset_info.get(dataset_name)
        if not isinstance(mapping, dict):
            raise ValueError(f"No modality mapping configured for dataset {dataset_name!r}.")
        return mapping

    def _apply_label_policy(self):
        ds_name = self.requested_dataset
        info = self.dataset_info.get(ds_name, {})
        include_class_names = info.get('include_class_names', None)
        include_labels = info.get('include_labels', None)
        label_map = info.get('label_map', None)
        class_name_map = info.get('class_name_label_map', None)

        if not include_class_names and include_labels is None and not label_map and not class_name_map:
            return

        include_class_names = set(include_class_names or [])
        include_labels = set(int(x) for x in include_labels) if include_labels is not None else None
        label_map = {int(k): int(v) for k, v in (label_map or {}).items()}
        class_name_map = {str(k): int(v) for k, v in (class_name_map or {}).items()}

        filtered = []
        for item in self.data:
            raw_label = item['label']
            if not isinstance(raw_label, (int, float)) or int(raw_label) != raw_label:
                raise ValueError("Downstream labels must be integer-valued.")
            old_label = int(raw_label)
            class_name = str(item.get('class_name', ''))

            if include_class_names and class_name not in include_class_names:
                continue
            if include_labels is not None and old_label not in include_labels:
                continue

            if class_name in class_name_map:
                new_label = class_name_map[class_name]
            elif old_label in label_map:
                new_label = label_map[old_label]
            else:
                new_label = old_label

            new_item = dict(item)
            new_item['original_label'] = old_label
            new_item['label'] = int(new_label)
            filtered.append(new_item)

        self.data = filtered
        if len(self.data) == 0:
            raise ValueError(f"Dataset is empty after label policy: {self.json_path}")

    def __len__(self):
        return len(self.data)

    def _resolve_modalities(self, item, mapping):
        base_path = item['image_path']
        suffixes = mapping['suffixes']
        keys = mapping['keys']

        paths = {}
        if len(suffixes) == 1:
            canon_key = self.modality_map.get(keys[0], keys[0])
            paths[canon_key] = base_path
            return paths

        prefix = None
        for s in sorted(suffixes, key=len, reverse=True):
            if base_path.endswith(s):
                prefix = base_path[: -len(s)]
                break
        if prefix is None:
            raise ValueError(
                "For multimodal data, image_path must end with one of the configured suffixes: "
                f"{base_path}"
            )

        for s, k in zip(suffixes, keys):
            canon_key = self.modality_map.get(k, k)
            candidate = f"{prefix}{s}"
            if os.path.exists(candidate):
                paths[canon_key] = candidate
        return paths

    def __getitem__(self, idx):
        item = self.data[idx]
        mapping = self._mapping_for_item(item)
        paths = self._resolve_modalities(item, mapping)

        videos_dict = {}
        available = []
        for k, p in paths.items():
            if k not in self.available_modalities:
                continue
            if p is None or (not os.path.exists(p)):
                continue
            try:
                img, spacing = load_nifti(p)
                img = self.proc(img, spacing)
                videos_dict[k] = torch.from_numpy(img).unsqueeze(0)
                available.append(k)
            except Exception as exc:
                raise RuntimeError(f"Failed to load sample {idx}, modality {k}: {p}") from exc

        if len(videos_dict) == 0:
            raise RuntimeError(f"Sample {idx} has no readable available MRI modality.")

        label = int(item['label'])
        return videos_dict, available, label


def collate_fn(batch):
    videos_list, modals_list, labels = [], [], []
    for item in batch:
        videos_list.append(item[0])
        modals_list.append(item[1])
        labels.append(item[2])

    all_keys = set().union(*[d.keys() for d in videos_list])
    sample_shape = None
    for d in videos_list:
        if d:
            sample_shape = list(next(iter(d.values())).shape)
            break
    if sample_shape is None:
        raise RuntimeError("Downstream batch has no MRI volumes.")
    default_bg = torch.full(sample_shape, -1.0, dtype=torch.float32)

    collated = {}
    for k in sorted(all_keys):
        tensors = []
        for d in videos_list:
            tensors.append(d.get(k, default_bg))
        collated[k] = torch.stack(tensors)

    labels = torch.tensor(labels, dtype=torch.long)
    return collated, modals_list, labels
