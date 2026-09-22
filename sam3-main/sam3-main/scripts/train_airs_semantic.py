"""Train SAM3 GMF on the prepared AIRS semantic masks.

This entry point intentionally uses a semantic head on top of SAM3's visual
FPN. AIRS masks are per-pixel class ids, so the training objective is
cross-entropy plus multiclass Dice loss rather than SAM3's prompt/instance
matching loss.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Allow running this file directly from the repository checkout.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sam3.model_builder import _create_vision_backbone
from sam3.train.data.airs_rgb_dsm_dataset import AirsRgbDsmDataset


IGNORE_INDEX = 255


class AirsAugment:
    """Apply identical spatial transforms to RGB, DSM, and mask."""

    def __init__(self, resize: Optional[int] = None, training: bool = False):
        self.resize = resize
        self.training = training

    def __call__(self, sample: Dict) -> Dict:
        rgb, dsm, mask = sample["rgb"], sample["dsm"], sample["mask"]
        if self.resize is not None:
            size = (self.resize, self.resize)
            rgb = F.interpolate(rgb.unsqueeze(0), size=size, mode="bilinear", align_corners=False)[0]
            dsm = F.interpolate(dsm.unsqueeze(0), size=size, mode="bilinear", align_corners=False)[0]
            mask = F.interpolate(mask[None, None].float(), size=size, mode="nearest")[0, 0].long()
        if self.training:
            if random.random() < 0.5:
                rgb, dsm, mask = rgb.flip(-1), dsm.flip(-1), mask.flip(-1)
            if random.random() < 0.5:
                rgb, dsm, mask = rgb.flip(-2), dsm.flip(-2), mask.flip(-2)
        return {**sample, "rgb": rgb.contiguous(), "dsm": dsm.contiguous(), "mask": mask.contiguous()}


class AirsSemanticHead(nn.Module):
    def __init__(self, channels: int = 256, num_classes: int = 6):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, num_classes, kernel_size=1),
        )

    def forward(self, features: Iterable[torch.Tensor], output_size):
        # FPN level 0 is the highest-resolution SAM3 feature (1/4 input size).
        feature = list(features)[0]
        logits = self.layers(feature)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class AirsSemanticSegmenter(nn.Module):
    def __init__(self, num_classes: int = 6, freeze_backbone: bool = True):
        super().__init__()
        self.visual = _create_vision_backbone(
            enable_inst_interactivity=False,
            enable_gmoe=False,
            enable_gmf=True,
        )
        self.head = AirsSemanticHead(channels=256, num_classes=num_classes)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            for parameter in self.visual.parameters():
                parameter.requires_grad_(False)
            # GMF is the AIRS-specific trainable adapter.
            if getattr(self.visual.trunk, "gmf", None) is not None:
                for parameter in self.visual.trunk.gmf.parameters():
                    parameter.requires_grad_(True)

    def forward(self, rgb: torch.Tensor, dsm: torch.Tensor) -> torch.Tensor:
        features, _, _, _ = self.visual(rgb, dsm=dsm)
        return self.head(features, output_size=rgb.shape[-2:])


def semantic_loss(logits: torch.Tensor, target: torch.Tensor, num_classes: int):
    valid = target != IGNORE_INDEX
    if valid.any():
        ce = F.cross_entropy(logits, target, ignore_index=IGNORE_INDEX)
    else:
        ce = logits.sum() * 0.0
    safe_target = target.masked_fill(~valid, 0)
    one_hot = F.one_hot(safe_target, num_classes=num_classes).permute(0, 3, 1, 2).float()
    valid_f = valid.unsqueeze(1).float()
    probabilities = logits.softmax(dim=1) * valid_f
    one_hot = one_hot * valid_f
    intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
    denominator = probabilities.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    dice = ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
    dice_loss = 1.0 - dice
    return ce + dice_loss, {"ce": ce.detach(), "dice": dice_loss.detach()}


@torch.no_grad()
def update_confusion(confusion: torch.Tensor, logits: torch.Tensor, target: torch.Tensor):
    prediction = logits.argmax(dim=1)
    valid = target != IGNORE_INDEX
    encoded = target[valid] * confusion.shape[0] + prediction[valid]
    confusion += torch.bincount(encoded, minlength=confusion.numel()).reshape_as(confusion)


def run_epoch(model, loader, optimizer, device, num_classes, training):
    model.train(training)
    if model.freeze_backbone:
        model.visual.eval()
        if getattr(model.visual.trunk, "gmf", None) is not None:
            model.visual.trunk.gmf.train(training)
    total_loss = 0.0
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long, device=device)
    for batch in loader:
        rgb = batch["rgb"].to(device, non_blocking=True)
        dsm = batch["dsm"].to(device, non_blocking=True)
        target = batch["mask"].to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            logits = model(rgb, dsm)
            loss, _ = semantic_loss(logits, target, num_classes)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach()) * rgb.shape[0]
        update_confusion(confusion, logits, target)
    valid_pixels = confusion.sum().clamp_min(1).item()
    accuracy = float(confusion.diag().sum().item() / valid_pixels)
    intersection = confusion.diag().float()
    union = confusion.sum(0).float() + confusion.sum(1).float() - intersection
    miou = float((intersection / union.clamp_min(1)).mean().item())
    return total_loss / max(len(loader.dataset), 1), accuracy, miou


def load_visual_checkpoint(model: AirsSemanticSegmenter, checkpoint_path: Path) -> int:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model", checkpoint)
    target_state = model.visual.state_dict()
    selected = {}
    for key, value in state.items():
        key = key.removeprefix("detector.")
        prefix = "backbone.vision_backbone."
        if key.startswith(prefix):
            key = key[len(prefix) :]
        elif key.startswith("vision_backbone."):
            key = key[len("vision_backbone.") :]
        if key in target_state and target_state[key].shape == value.shape:
            selected[key] = value
    missing, _ = model.visual.load_state_dict(selected, strict=False)
    print(f"Loaded {len(selected)} visual checkpoint tensors; missing={len(missing)}")
    return len(selected)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional sam3.pt")
    parser.add_argument("--output-dir", type=Path, default=Path("airs_runs"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--resize", type=int, default=None, help="Optional square resize for smoke tests")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--unfreeze-backbone", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_set = AirsRgbDsmDataset(
        args.data_root, split="train", max_samples=args.max_train_samples,
        transform=AirsAugment(args.resize, training=True),
    )
    val_set = AirsRgbDsmDataset(
        args.data_root, split="val", max_samples=args.max_val_samples,
        transform=AirsAugment(args.resize, training=False),
    )
    num_classes = len(train_set.metadata["classes"])
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    model = AirsSemanticSegmenter(num_classes=num_classes, freeze_backbone=not args.unfreeze_backbone)
    if args.checkpoint is not None:
        load_visual_checkpoint(model, args.checkpoint)
    else:
        print("WARNING: --checkpoint was not supplied; the SAM3 visual backbone is randomly initialized.")
    model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    best_miou = -1.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_miou = run_epoch(model, train_loader, optimizer, device, num_classes, True)
        with torch.no_grad():
            val_loss, val_acc, val_miou = run_epoch(model, val_loader, optimizer, device, num_classes, False)
        print(
            f"epoch={epoch:03d} train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"train_mIoU={train_miou:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_mIoU={val_miou:.4f}"
        )
        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "num_classes": num_classes,
            "data_root": str(args.data_root),
            "args": vars(args),
        }
        torch.save(checkpoint, args.output_dir / "latest.pt")
        if val_miou > best_miou:
            best_miou = val_miou
            torch.save(checkpoint, args.output_dir / "best.pt")


if __name__ == "__main__":
    main()
