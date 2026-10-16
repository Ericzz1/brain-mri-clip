# Evaluation

Use the configuration matching the checkpoint and set `dataset.test_file` to the test set.

## Retrieval and Diagnosis

```bash
bash scripts/run_evaluation.sh config/pretrain_joint_mednext.yaml /path/to/model_best_metric.pt
```

Evaluate a trained linear probe with its probe configuration:

```bash
bash scripts/run_evaluation.sh config/linear_probe_mednext_47.yaml /path/to/probe_best.pt
```

Path overrides are listed in [Training](training.md#configure-paths-and-resources).

## Classification Thresholds

Training selects thresholds on validation and saves `thresholds.json` beside the checkpoint. Test evaluation reuses them; ROC-AUC is threshold-free.

For a checkpoint without saved thresholds, select them using `dataset.val_file`:

```bash
bash scripts/run_evaluation.sh config/linear_probe_mednext_47.yaml /path/to/probe_best.pt calibrate
```

Pass the generated `calibration_results/thresholds.json` as the third argument for test evaluation.

## Metrics

- Retrieval: bidirectional semantic R@1, R@5, and R@10 over the full test gallery. A hit shares at least one positive diagnostic label with the query.
- Diagnosis: macro ROC-AUC, F1, precision, recall, and accuracy across labels.

For similarity-based diagnosis, set `metrics.score_source: similarity` and provide `query.caption_file`.

See [Downstream Classification](downstream.md) for binary ADNI and BraTS metrics.
