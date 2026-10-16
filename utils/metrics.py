"""Classification and retrieval metrics."""

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve


def _arrays(probabilities, labels):
    def array(value):
        return value.detach().cpu().numpy() if torch.is_tensor(value) else np.asarray(value)
    p, y = array(probabilities).astype(float), array(labels)
    if p.ndim != 2 or p.shape != y.shape or len(y) == 0:
        raise ValueError("Probabilities and binary labels must have matching non-empty [N,K] shapes.")
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Probabilities must be finite and in [0,1].")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Labels must be binary.")
    return p, y


def fit_classification_thresholds(probabilities, labels, strategy="max_f1"):
    """Fit on validation data only. Unsupported classes retain the fixed 0.5 threshold."""
    p, y = _arrays(probabilities, labels)
    if strategy not in ("max_f1", "youden"):
        raise ValueError("Threshold strategy must be max_f1 or youden.")
    thresholds = np.full(y.shape[1], 0.5)
    for k in range(y.shape[1]):
        yy, pp = y[:, k], p[:, k]
        if len(np.unique(yy)) != 2:
            continue
        if strategy == "youden":
            fpr, tpr, ts = roc_curve(yy, pp)
            valid = np.isfinite(ts) & (ts >= 0) & (ts <= 1)
            scores, ts = (tpr - fpr)[valid], ts[valid]
        else:
            precision, recall, ts = precision_recall_curve(yy, pp)
            scores = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        if len(ts):
            best = np.flatnonzero(np.isclose(scores, scores.max(), rtol=0, atol=1e-12))
            chosen = best[np.argmin(np.abs(ts[best] - 0.5))]
            thresholds[k] = ts[chosen]
    return thresholds


def compute_metrics(probabilities, labels, thresholds=0.5):
    """Fixed decisions; F1 and precision use zero_division=0."""
    p, y = _arrays(probabilities, labels)
    ts = np.broadcast_to(np.asarray(thresholds, dtype=float), (y.shape[1],)).copy()
    if not np.isfinite(ts).all() or ((ts < 0) | (ts > 1)).any():
        raise ValueError("Thresholds must be finite and in [0,1].")
    names = ("auc", "f1", "precision", "recall", "sensitivity", "specificity", "accuracy")
    out = {f"class_{name}": np.full(y.shape[1], np.nan) for name in names}
    out["class_thresholds"] = ts
    pred = (p >= ts).astype(int)
    out["predicted_labels"] = pred
    out["class_support"] = np.zeros(y.shape[1], dtype=int)
    for k in range(y.shape[1]):
        yy, pp, yh = y[:, k], p[:, k], pred[:, k]
        tp = int(((yy == 1) & (yh == 1)).sum())
        tn = int(((yy == 0) & (yh == 0)).sum())
        fp = int(((yy == 0) & (yh == 1)).sum())
        fn = int(((yy == 1) & (yh == 0)).sum())
        out["class_support"][k] = tp + fn
        out["class_accuracy"][k] = (tp + tn) / len(yy)
        if len(np.unique(yy)) == 2:
            out["class_auc"][k] = roc_auc_score(yy, pp)
        out["class_precision"][k] = tp / max(tp + fp, 1)
        out["class_f1"][k] = 2 * tp / max(2 * tp + fp + fn, 1)
        if tp + fn:
            out["class_recall"][k] = out["class_sensitivity"][k] = tp / (tp + fn)
        if tn + fp:
            out["class_specificity"][k] = tn / (tn + fp)
    for name in names:
        vals = out[f"class_{name}"]
        valid = np.isfinite(vals)
        out[f"macro_{name}"] = float(vals[valid].mean()) if valid.any() else float("nan")
        out[f"valid_{name}_classes"] = int(valid.sum())
    return out


@torch.no_grad()
def compute_retrieval_metrics(image_features, text_features, labels, device="cpu", batch_size=256):
    """Semantic any-hit R@K (%), both directions, over the entire paired gallery."""
    image_features = F.normalize(torch.as_tensor(image_features).float(), dim=-1)
    text_features = F.normalize(torch.as_tensor(text_features).float(), dim=-1)
    labels = torch.as_tensor(labels).float()
    n = len(labels)
    if n == 0 or image_features.shape != text_features.shape or len(image_features) != n:
        raise ValueError("Retrieval requires aligned non-empty image, text and label rows.")
    if not all(torch.isfinite(v).all() for v in (image_features, text_features, labels)):
        raise ValueError("Retrieval inputs must be finite.")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("Retrieval relevance requires binary labels.")
    target_labels = labels.to(device)
    out = {"retrieval_gallery_size": n}
    for direction, queries, targets in (
        ("I2T", image_features, text_features),
        ("T2I", text_features, image_features),
    ):
        counts = {k: 0 for k in (1, 5, 10)}
        targets = targets.to(device)
        for start in range(0, n, batch_size):
            similarity = queries[start:start + batch_size].to(device) @ targets.T
            indices = similarity.topk(min(10, n), dim=1).indices
            matches = (target_labels[indices] * target_labels[start:start + batch_size, None, :]).sum(-1) > 0
            for k in counts:
                counts[k] += int(matches[:, :min(k, n)].any(dim=1).sum())
        for k, count in counts.items():
            out[f"{direction}_R@{k}"] = 100.0 * count / n
    out["Mean_R@1"] = (out["I2T_R@1"] + out["T2I_R@1"]) / 2
    return out
