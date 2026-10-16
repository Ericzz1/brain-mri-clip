# Training

Set the data and model paths in YAML before running. See [Data Preparation](data.md) for input formats.

## Pretraining

Choose a configuration for the method and visual encoder:

| Method | MedNeXt | ViT |
|---|---|---|
| CL-only | `config/pretrain_cl_only_mednext.yaml` | `config/pretrain_cl_only_vit.yaml` |
| Joint | `config/pretrain_joint_mednext.yaml` | `config/pretrain_joint_vit.yaml` |

```bash
bash scripts/run_pretraining.sh config/pretrain_cl_only_mednext.yaml
bash scripts/run_pretraining.sh config/pretrain_joint_mednext.yaml
```

CL-only uses symmetric InfoNCE. Joint adds multi-label BCE, with `loss.classification_weight` set to 0.6 by default and adjustable in YAML.

Validation selects the checkpoint.

## Linear Probing

Train a linear diagnostic classifier on the pretrained visual representations:

```bash
bash scripts/run_linear_probe.sh config/linear_probe_mednext_47.yaml /path/to/pretrained.pt
```

Only the classifier is updated. Use the configuration matching the checkpoint's encoder, modalities, and class list.

## Configure Paths and Resources

Paths can be supplied in YAML or as environment variables:

```bash
IMAGE_FOLDER=/path/to/images TEXT_MODEL_PATH=/path/to/chinese-roberta \
bash scripts/run_pretraining.sh config/pretrain_joint_mednext.yaml
```

| Environment variable | YAML setting |
|---|---|
| `IMAGE_FOLDER` | `dataset.image_folder` |
| `TRAIN_FILE`, `VAL_FILE`, `TEST_FILE` | `dataset.train_file`, `val_file`, `test_file` |
| `CLASS_LIST_FILE` | `dataset.class_list_file` |
| `TEXT_MODEL_PATH` | `text.model_path` |
| `BATCH_SIZE`, `NUM_WORKERS` | `trainer.batch_size`, `num_workers` |
| `EPOCHS`, `LR` | `trainer.epochs`, `lr` |
| `CLASSIFICATION_WEIGHT` | `loss.classification_weight` (pretraining) |

Use `DS_CONFIG_OVERRIDE` to supply a custom DeepSpeed configuration.

Continue with [Evaluation](evaluation.md) or [Downstream Classification](downstream.md).
