# Data Preparation

## MRI Volumes

Store each case in a directory named by its case ID. Use the modality names configured in `image.modalities`; missing modalities are allowed.

```text
/path/to/images/example_case/
  T1.nii.gz
  T2.nii.gz
  FLAIR.nii.gz
```

## Reports and Labels

Training, validation, and test JSON files use the same format:

```json
{
  "example_case": {
    "__clean_report__": "影像所见：示例。\n诊断结论：示例。\n",
    "LABEL_A": 1,
    "LABEL_B": 0
  }
}
```

| Field | Meaning |
|---|---|
| `__clean_report__` | Report text, required when `use_text: true` |
| Class targets | `1` for positive and `0` for negative |

The class-list file contains one class key per line, in a fixed order shared by all splits. Set `num_classes` to its length. Class keys not listed in a case JSON are interpreted as `0`, so complete case-level target vectors are recommended.

Image-only linear probing uses `use_text: false` and therefore does not require report text.

## Prompts

For similarity-based diagnosis, set `query.caption_file` to a JSON dictionary keyed by the class list. Each entry requires `name`; optional definitions, imaging findings, locations, and synonyms expand the class prompt ensemble.

## Downstream Inputs

Each split is a JSON list:

```json
[
  {
    "case_id": "example_case",
    "image_path": "/path/to/T1.nii.gz",
    "class_name": "NC",
    "dataset": "ADNI",
    "label": 0
  }
]
```

ADNI uses NC=0 and MCI=1; BraTS uses LGG=0 and HGG=1. Set `dataset_info.brats.suffixes` to match the local BraTS filenames.

For multimodal records, `image_path` should point to one configured sequence file. The remaining paths are derived from the same prefix and the configured suffixes.

Place five-fold split files in `data.json_dir`:

| Filename | Use |
|---|---|
| `<dataset>_fold<fold>_train.json` | Training pool |
| `<dataset>_fold<fold>_val.json` | Held-out test fold |

Use `adni` or `brats` for `<dataset>` and `0` to `4` for `<fold>`. Validation is drawn from the training pool. See [Downstream Classification](downstream.md) for running the folds.
