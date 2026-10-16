import os
import re
import json
import torch
import numpy as np
import SimpleITK as sitk
import torch.nn.functional as F
from torch.utils.data import Dataset
import random

from utils.tools import needs_similarity_metrics

# Fixed Chinese prompt templates for zero-shot class embeddings.
RESERVED_TARGET_KEYS = {"__clean_report__"}

PROMPT_TEMPLATES = [
    lambda info, name: f"{name}。",
    lambda info, name: f"一张显示{name}的脑部MRI图像。",
    lambda info, name: _definition_prompt(info, name),
    lambda info,
    name: f"{name}的影像学表现为{'，'.join(info.get('imaging_findings', []))}。",
    lambda info, name: f"{info.get('description', '')}",
    lambda info, name: _location_definition_prompt(info, name),
    lambda info, name: _synonym_prompt(info, name),
]

def _caption_text(value):
    return str(value or "").strip()


def _strip_label_prefix(text, name):
    text = _caption_text(text)
    clean_name = _caption_text(name)
    for sep in ("：", ":"):
        prefix = f"{clean_name}{sep}"
        if text.startswith(prefix):
            return text[len(prefix) :].strip()
    return text


def _definition_prompt(info, name):
    definition = _strip_label_prefix(info.get("definition", ""), name)
    if not definition:
        return f"{name}。"
    return f"{name}：{definition}"


def _location_definition_prompt(info, name):
    locations = [
        str(x).strip() for x in info.get("anatomical_locations", []) if str(x).strip()
    ]
    definition = _strip_label_prefix(info.get("definition", ""), name)
    location_text = "、".join(locations)
    if location_text and definition:
        return f"{name}通常位于{location_text}，主要指{definition}"
    if location_text:
        return f"{name}通常位于{location_text}。"
    return _definition_prompt(info, name)


def _caption_synonyms(info):
    values = info.get("synonyms", []) if isinstance(info, dict) else []
    if values is None:
        return []
    if not isinstance(values, (list, tuple)):
        values = [values]
    return [str(value).strip() for value in values if str(value).strip()]


def validate_caption_synonyms(cls_name, info, name):
    bad_values = []
    seen = set()
    for synonym in _caption_synonyms(info):
        if (
            synonym == str(name).strip()
            or synonym in seen
        ):
            bad_values.append(synonym)
        seen.add(synonym)
    if bad_values:
        raise ValueError(
            f"caption entry {cls_name} has invalid synonyms {bad_values}."
        )


def _synonym_prompt(info, name):
    synonyms = _caption_synonyms(info)
    if not synonyms:
        return f"{name}。"
    return f"{name}也被称为{'、'.join(synonyms)}。"


def get_display_name(cls_name, info):
    """Return the display name supplied by the caption file."""
    if not isinstance(info, dict):
        raise ValueError(f"caption entry for {cls_name} must be a dict.")
    display_name = str(info.get("name") or info.get("display_name") or "").strip()
    if not display_name:
        raise ValueError(f"caption entry for {cls_name} is missing `name`.")
    return display_name


def read_json(json_file):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r} in {json_file}.")
            result[key] = value
        return result

    with open(json_file, "r", encoding="utf-8") as jf:
        data_list = json.load(jf, object_pairs_hook=unique_object)
    return data_list


def load_class_list(class_list_file):
    """
    Load a deterministic class list to keep label index order consistent.
    Supports:
      - .json list: ["A", "B", ...]
      - .json dict: {"A": {...}, "B": {...}} (uses key order)
      - .txt: one class name per line
    """
    if not class_list_file or (not os.path.exists(class_list_file)):
        raise FileNotFoundError(f"class_list_file not found: {class_list_file}")
    if class_list_file.endswith(".json"):
        data = read_json(class_list_file)
        if isinstance(data, list):
            classes = [str(x).strip() for x in data]
        if isinstance(data, dict):
            classes = [str(k).strip() for k in data.keys()]
        if not isinstance(data, (list, dict)):
            raise ValueError(
                f"class_list_file json must be list or dict: {class_list_file}"
            )
    else:
        classes = []
        with open(class_list_file, "r", encoding="utf-8") as f:
            for line in f:
                name = line.strip()
                if name:
                    classes.append(name)
    if not classes or any(not name for name in classes) or len(set(classes)) != len(classes):
        raise ValueError("class_list_file must contain unique, non-empty class keys.")
    return classes


def load_disease_prompts(caption_file, classes, rank=0):
    """
    Build a fixed prompt ensemble for each class from caption metadata.
    """
    raw_data = read_json(caption_file)
    missing_classes = [cls_name for cls_name in classes if cls_name not in raw_data]
    if missing_classes:
        raise ValueError(
            f"caption_file is missing {len(missing_classes)} classes required by class_list. "
            f"Examples: {missing_classes[:10]}"
        )

    all_prompts = []
    num_prompts_per_class = len(PROMPT_TEMPLATES)

    if rank == 0:
        print(
            f"Building prompt ensembles with {num_prompts_per_class} templates per class"
        )

    for cls_name in classes:
        info = raw_data.get(cls_name, {})
        display_name = get_display_name(cls_name, info)
        for field in ("imaging_findings", "anatomical_locations", "synonyms"):
            values = info.get(field, [])
            if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
                raise ValueError(f"caption entry {cls_name}: {field} must be a list of strings.")
        validate_caption_synonyms(cls_name, info, display_name)

        class_prompts = [template(info, display_name).strip() for template in PROMPT_TEMPLATES]

        all_prompts.extend(class_prompts)

        if rank == 0 and cls_name == classes[0]:
            print(f"\nPrompt ensemble for '{cls_name}' ({display_name}):")
            for i, p in enumerate(class_prompts):
                print(f"  {i+1}. {p}")
            print("-" * 50)

    return all_prompts, num_prompts_per_class


def positive_label_keys(info):
    keys = []
    for key, value in info.items():
        if key in RESERVED_TARGET_KEYS or str(key).startswith("__"):
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value not in (0, 1):
            raise ValueError("Diagnosis targets must be numeric 0 or 1.")
        if value == 1:
            keys.append(key)
    return keys


def validate_case_targets(case_list, classes, require_report=False):
    """Reject malformed supervision before loading or optionally skipping images."""
    if not isinstance(case_list, dict) or not case_list:
        raise ValueError("Dataset must be a non-empty case dictionary.")
    class_keys = set(classes)
    for case, info in case_list.items():
        if not isinstance(case, str) or not case.strip() or not isinstance(info, dict):
            raise ValueError("Each case requires a non-empty string ID and a target dictionary.")
        unknown = set(info) - class_keys - RESERVED_TARGET_KEYS
        if unknown:
            raise ValueError(f"Case {case} contains unrecognized target keys: {sorted(unknown)}")
        positive_label_keys(info)
        if "__clean_report__" in info and not isinstance(info["__clean_report__"], str):
            raise ValueError(f"Case {case}: __clean_report__ must be a string.")
        if require_report:
            clean_report = info.get("__clean_report__", "").strip()
            if not clean_report:
                raise ValueError(f"Case {case} requires a non-empty report when use_text=true.")


def resample_tensor(tensor, current_spacing, target_spacing):
    original_shape = tensor.shape[2:]
    if tensor.ndim != 5 or len(current_spacing) != 3 or len(target_spacing) != 3:
        raise ValueError("Resampling requires a [N,C,D,H,W] tensor and three spacings.")
    if (
        not np.isfinite([*current_spacing, *target_spacing]).all()
        or min(*current_spacing, *target_spacing) <= 0
    ):
        raise ValueError("Voxel spacings must be finite and positive.")
    scaling_factors = [
        current_spacing[i] / target_spacing[i] for i in range(len(original_shape))
    ]
    new_shape = [
        max(1, int(original_shape[i] * scaling_factors[i]))
        for i in range(len(original_shape))
    ]
    resized_tensor = F.interpolate(
        tensor, size=new_shape, mode="trilinear", align_corners=False
    )
    return resized_tensor


class MultiMR_ReportDataset(Dataset):
    def __init__(self, config, dataset_file, is_train=True, rank=0):
        super().__init__()
        self.config = config
        self.data_folder = config.dataset.image_folder
        self.is_train = is_train
        self.rank = rank

        if not os.path.exists(dataset_file):
            raise FileNotFoundError(f"Dataset file not found: {dataset_file}")
        if not os.path.exists(self.data_folder):
            raise FileNotFoundError(f"Image folder not found: {self.data_folder}")

        self.case_list = read_json(dataset_file)
        if not isinstance(self.case_list, dict) or not self.case_list:
            raise ValueError("Dataset must be a non-empty case dictionary.")
        self.cases = list(self.case_list.keys())
        class_list_file = getattr(config.dataset, "class_list_file", None)
        if not class_list_file:
            raise ValueError("dataset.class_list_file is required.")
        self.classes = load_class_list(class_list_file)
        validate_case_targets(
            self.case_list, self.classes, require_report=bool(config.use_text)
        )
        if self.rank == 0:
            print(f"Using class_list_file: {class_list_file} (classes={len(self.classes)})")
        if len(self.classes) != config.num_classes or len(set(self.classes)) != len(
            self.classes
        ):
            raise ValueError(
                "A unique, fixed class list matching num_classes is required for all splits."
            )
        self.modalities = config.image.modalities
        self.find_imp_pattern = re.compile(r"影像所见：(.*?)\n诊断结论：(.*?)\n")
        self.dropout_prob = getattr(config.image, "dropout_prob", [])
        self.drop_modals = getattr(config.image, "drop_modals", [])
        if self.drop_modals and self.dropout_prob:
            if len(self.drop_modals) != len(self.dropout_prob):
                raise ValueError(
                    f"drop_modals length ({len(self.drop_modals)}) "
                    f"!= dropout_prob length ({len(self.dropout_prob)})."
                )

        self.query_prompts = []
        self.num_prompts = 1

        needs_query_prompts = needs_similarity_metrics(config.metrics)
        if needs_query_prompts:
            if not os.path.exists(config.query.caption_file):
                raise FileNotFoundError(
                    f"Caption file not found for zero-shot evaluation: {config.query.caption_file}"
                )
            self.query_prompts, self.num_prompts = load_disease_prompts(
                config.query.caption_file, self.classes, rank=self.rank
            )

        if self.rank == 0:
            print(
                f"Loaded {len(self.cases)} samples and {len(self.modalities)} supported modalities"
            )

    def __len__(self):
        return len(self.cases)

    def _read_and_preprocess_from_source(self, img_path):
        img = sitk.ReadImage(img_path)
        img_data = sitk.GetArrayFromImage(img)
        if img_data.ndim != 3 or not np.isfinite(img_data).all():
            raise ValueError("MRI inputs must be finite 3D volumes.")
        min_value, max_value = np.quantile(img_data, [0.001, 0.999])
        img_data = np.clip(img_data, min_value, max_value)
        img_data = (img_data - min_value) / (max_value - min_value + 1e-9) * 2 - 1
        tensor = torch.FloatTensor(img_data).unsqueeze(0).unsqueeze(0)
        old_spacing = img.GetSpacing()[::-1]
        tensor = resample_tensor(tensor, old_spacing, self.config.image.target_spacing)[
            0, 0
        ]
        depth, height, width = tensor.shape
        target_depth, target_height, target_width = self.config.image.target_shape
        depth_start = max((depth - target_depth) // 2, 0)
        depth_end = min(depth_start + target_depth, depth)
        height_start = max((height - target_height) // 2, 0)
        height_end = min(height_start + target_height, height)
        width_start = max((width - target_width) // 2, 0)
        width_end = min(width_start + target_width, width)
        tensor = tensor[depth_start:depth_end, height_start:height_end, width_start:width_end]
        pad_depth = target_depth - tensor.size(0)
        pad_height = target_height - tensor.size(1)
        pad_width = target_width - tensor.size(2)
        tensor = F.pad(
            tensor,
            (
                pad_width // 2,
                pad_width - pad_width // 2,
                pad_height // 2,
                pad_height - pad_height // 2,
                pad_depth // 2,
                pad_depth - pad_depth // 2,
            ),
            value=-1,
        )
        return tensor

    def read_and_preprocess(self, img_path):
        return self._read_and_preprocess_from_source(img_path)

    def __getitem__(self, index):
        case = None
        try:
            case = self.cases[index]
            keys = positive_label_keys(self.case_list[case])
            if self.is_train and keys:
                cc = random.choice(keys)
            else:
                cc = sorted(keys)[0] if keys else ""

            info = self.case_list[case]
            label_keys = positive_label_keys(info)
            ccs = (
                label_keys
                if getattr(self.config.dataset, "multilabel", False)
                else ([cc] if cc else [])
            )

            images = {}
            if self.config.use_image:
                for m in self.modalities:
                    file_name = m + ".nii.gz"
                    img_path = os.path.join(self.data_folder, case, file_name)
                    do_aug = self.is_train and (m in self.drop_modals)
                    if do_aug:
                        drop_index = self.drop_modals.index(m)
                        do_aug = random.uniform(0, 1) < self.dropout_prob[drop_index]
                    if os.path.exists(img_path) and (not do_aug):
                        try:
                            images[m] = self.read_and_preprocess(img_path).unsqueeze(0)
                        except Exception as e:
                            raise RuntimeError(
                                f"Unreadable MRI modality: {img_path}"
                            ) from e

                if len(images) == 0 and self.is_train:
                    for m in self.modalities:
                        img_path = os.path.join(self.data_folder, case, m + ".nii.gz")
                        if os.path.exists(img_path):
                            images[m] = self.read_and_preprocess(img_path).unsqueeze(0)
                            break

                if len(images) == 0:
                    raise RuntimeError(f"Case {case} has no available images.")

            input_text = ""
            query_text = ""
            if self.config.use_text:
                clean_report = info["__clean_report__"]
                matches = self.find_imp_pattern.findall(clean_report.strip() + "\n")
                if matches and len(matches[0]) == 2:
                    find, imp = matches[0]
                    find = "" if find.strip(",，；。") == "无" else find
                    imp = "" if imp.strip(",，；。") == "无" else imp
                    input_text = f"图中{find}{imp}"
                else:
                    input_text = clean_report.strip()

                if needs_similarity_metrics(self.config.metrics):
                    query_text = self.query_prompts

            classification_labels = torch.zeros(self.config.num_classes)
            for d in ccs:
                if d in self.classes:
                    classification_labels[self.classes.index(d)] = 1

            return {
                "images": images,
                "text_global": input_text.strip(),
                "targets": {
                    "classification_labels": classification_labels.float(),
                    "query_text": query_text,
                    "num_prompts": getattr(self, "num_prompts", 1),
                },
                "metadata": {
                    "case_id": case,
                    "extracted_diseases": ccs,
                    "available_modalities": list(images.keys()),
                },
            }

        except Exception as e:
            identifier = case if case is not None else index
            raise RuntimeError(f"Failed to load case {identifier}.") from e
