import math
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .utils import compute_metrics, select_threshold


@torch.no_grad()
def predict(head, features, device, batch_size=256):
    head.eval()
    scores = [head(part.to(device)).float().softmax(-1)[:, 1].cpu()
              for part in features.split(batch_size)]
    return torch.cat(scores).numpy()


def train_head(head, train_features, train_labels, val_features, val_labels, cfg, device, log):
    settings = cfg["trainer"]
    epochs, batch_size = int(settings["epochs"]), int(settings["batch_size"])
    if epochs <= 0 or batch_size <= 0:
        raise ValueError("epochs and batch_size must be positive.")
    head.to(device)
    y = train_labels.long()
    counts = torch.bincount(y, minlength=2).float()
    if (counts == 0).any():
        raise ValueError("Training split needs both classes.")
    alpha = float(settings.get("class_weight_alpha", 0.5))
    weights = (len(y) / (2 * counts)).pow(alpha).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(head.parameters(), lr=float(settings["lr"]),
                                 weight_decay=float(settings.get("weight_decay", 1e-4)))
    loader = DataLoader(TensorDataset(train_features, y), batch_size=batch_size, shuffle=True)
    best, stale = None, 0
    warmup = int(settings.get("warmup_epochs", 5))
    select_metric = settings.get("best_model_metric", "balanced_acc")
    if select_metric not in ("balanced_acc", "auc", "f1"):
        raise ValueError("Select checkpoints with balanced_acc, auc or f1 on validation.")
    for epoch in range(epochs):
        factor = min(1.0, (epoch + 1) / max(warmup, 1))
        if epoch >= warmup:
            factor = 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup)))
        for group in optimizer.param_groups:
            group["lr"] = float(settings["lr"]) * factor
        head.train()
        loss_sum = 0.0
        for x, labels in loader:
            x, labels = x.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(x), labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite classifier loss; aborting instead of discarding a batch.")
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), float(settings.get("max_grad_norm", 1.0)))
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
        scores = predict(head, val_features, device)
        threshold = select_threshold(scores, val_labels.numpy(), settings.get("threshold_metric", "balanced_acc")) \
            if settings.get("tune_threshold", True) else 0.5
        metrics = compute_metrics(scores, val_labels.numpy(), threshold)
        log(f"epoch={epoch + 1} loss={loss_sum / len(y):.6f} val_balacc={metrics['balanced_acc']:.6f} "
            f"val_auc={metrics['auc']:.6f} threshold={threshold:.3f}")
        if best is None or metrics[select_metric] > best["validation_metrics"][select_metric]:
            best = {"epoch": epoch + 1, "threshold": threshold, "validation_metrics": metrics,
                    "head_state_dict": {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}}
            stale = 0
        else:
            stale += 1
        patience = int(settings.get("early_stopping_patience", 6))
        if patience > 0 and stale >= patience:
            break
    head.load_state_dict(best["head_state_dict"])
    return best
