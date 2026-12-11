import torch

from scripts.airs_semantic_metrics import confusion_metrics, update_confusion


def test_isprs_metrics_ignore_clutter_ground_truth_but_count_clutter_predictions():
    logits = torch.full((1, 6, 1, 3), -10.0)
    logits[0, 0, 0, 0] = 10.0  # Correct impervious surface.
    logits[0, 0, 0, 1] = 10.0  # Ground-truth clutter is excluded.
    logits[0, 5, 0, 2] = 10.0  # Clutter prediction on tree is an error.
    target = torch.tensor([[[0, 5, 3]]])
    confusion = torch.zeros(5, 6, dtype=torch.long)

    update_confusion(confusion, logits, target)

    assert confusion.sum().item() == 2
    assert confusion[0, 0].item() == 1
    assert confusion[3, 5].item() == 1
    oa, miou, mf1 = confusion_metrics(confusion)
    assert oa == 0.5
    assert abs(miou - 0.2) < 1e-6
    assert abs(mf1 - 0.2) < 1e-6
