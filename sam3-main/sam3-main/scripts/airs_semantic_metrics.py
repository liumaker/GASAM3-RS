"""ISPRS semantic metrics, excluding clutter/background as in the paper tables."""

from __future__ import annotations

import torch


METRIC_CLASS_COUNT = 5
IGNORE_INDEX = 255


@torch.no_grad()
def update_confusion(
    confusion: torch.Tensor,
    logits: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> None:
    """Accumulate a [5, 6] confusion matrix; target clutter pixels are ignored."""

    if confusion.ndim != 2 or confusion.shape[0] != METRIC_CLASS_COUNT:
        raise ValueError("ISPRS confusion matrix must have five evaluated class rows")
    if logits.ndim != 4 or target.ndim != 3 or logits.shape[0] != target.shape[0]:
        raise ValueError("Expected logits [B,C,H,W] and targets [B,H,W]")
    if logits.shape[1] != confusion.shape[1] or logits.shape[-2:] != target.shape[-2:]:
        raise ValueError("Logit and confusion dimensions must match the targets")

    prediction = logits.argmax(dim=1)
    valid = (target != ignore_index) & (target >= 0) & (target < METRIC_CLASS_COUNT)
    encoded = target[valid] * confusion.shape[1] + prediction[valid]
    confusion += torch.bincount(
        encoded, minlength=confusion.numel()
    ).reshape_as(confusion)


def confusion_metrics(confusion: torch.Tensor) -> tuple[float, float, float]:
    """Return OA, macro IoU, and macro F1 for the five evaluated classes."""

    if confusion.ndim != 2 or confusion.shape[0] != METRIC_CLASS_COUNT:
        raise ValueError("ISPRS confusion matrix must have five evaluated class rows")
    if confusion.shape[1] < METRIC_CLASS_COUNT:
        raise ValueError("Confusion matrix needs columns for all predicted classes")

    values = confusion.float()
    true_positive = values[:, :METRIC_CLASS_COUNT].diagonal()
    ground_truth_count = values.sum(dim=1)
    predicted_count = values[:, :METRIC_CLASS_COUNT].sum(dim=0)
    union = ground_truth_count + predicted_count - true_positive
    f1_denominator = ground_truth_count + predicted_count
    valid_pixels = values.sum().clamp_min(1.0)
    accuracy = true_positive.sum() / valid_pixels
    miou = (true_positive / union.clamp_min(1.0)).mean()
    mf1 = (2.0 * true_positive / f1_denominator.clamp_min(1.0)).mean()
    return float(accuracy.item()), float(miou.item()), float(mf1.item())
