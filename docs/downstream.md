# Downstream Classification

Train a task-specific classifier on pretrained visual representations for ADNI or BraTS 2018. Prepare the split files described in [Data Preparation](data.md#downstream-inputs).

## Run a Fold

```bash
JSON_DIR=/path/to/splits bash scripts/run_downstream_transfer.sh config/downstream_transfer_mednext.yaml adni 0 downstream_classifier /path/to/pretrained.pt
```

Arguments are configuration, dataset, fold, classifier, and checkpoint. For ViT, use `config/downstream_transfer_vit.yaml`.

| Option | Use |
|---|---|
| `downstream_classifier` | Train a task-specific classifier on pretrained representations |
| `linear_probe` | Train a single linear classifier on pretrained representations |

The task classifier is an MLP configured under `head` in YAML. Extracted representations are reused automatically when the checkpoint, images, and preprocessing configuration match.

## Validation and Testing

Each fold uses a separate test set. By default, 20% of the training pool forms a stratified validation set for model and threshold selection; adjust `data.validation_fraction` in YAML.

ADNI compares NC (0) with MCI (1); BraTS compares LGG (0) with HGG (1). Results include balanced accuracy, ROC-AUC, positive-class F1, and a confusion matrix.

## Five-Fold Evaluation

```bash
export JSON_DIR=/path/to/splits
for fold in 0 1 2 3 4; do
  bash scripts/run_downstream_transfer.sh config/downstream_transfer_mednext.yaml adni "$fold" downstream_classifier /path/to/pretrained.pt
done
```

Summarize the five folds for one model:

```bash
python summarize_kfold.py --input_dir /path/to/model_runs --dataset adni --strategy downstream_classifier
```

The summary reports the mean and standard deviation across five folds. Use the same checkpoint and settings for all folds, with each sample appearing in one test fold.
