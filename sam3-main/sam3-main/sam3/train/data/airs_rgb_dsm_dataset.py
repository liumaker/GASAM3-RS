"""PyTorch loader for paired ISPRS RGB+DSM semantic segmentation data.

The preparation script writes a directory containing ``dataset.json`` and
``manifest.jsonl``. This loader returns the three modalities separately for
RDFF and keeps elevation values out of the RGB normalization path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class AirsRgbDsmDataset(Dataset):
    """Load prepared AIRS samples as ``rgb``, ``dsm``, and ``mask`` tensors.

    Args:
        root: Prepared dataset directory, or a directory containing the
            packaged files after extraction.
        split: Optional ``train``, ``val``, or ``test`` filter.
        transform: Optional callable receiving and returning the sample dict.
        max_samples: Optional deterministic limit after split filtering.
        return_meta: Include the JSON manifest record under ``meta``.

    Returned tensors:
        ``rgb``: float32 ``[3, H, W]`` in ``[0, 1]``.
        ``dsm``: float32 ``[1, H, W]`` in ``[0, 1]``.
        ``mask``: int64 ``[H, W]`` with class ids and ignore index 255.
    """

    def __init__(
        self,
        root: Union[str, Path],
        split: Optional[str] = None,
        transform=None,
        max_samples: Optional[int] = None,
        return_meta: bool = True,
        dataset: Optional[str] = None,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.transform = transform
        self.return_meta = return_meta
        self.dataset = dataset.casefold() if dataset is not None else None
        if self.dataset not in {None, "potsdam", "vaihingen"}:
            raise ValueError("dataset must be potsdam, vaihingen, or None")
        metadata_path = self.root / "dataset.json"
        manifest_path = self.root / "manifest.jsonl"
        if not metadata_path.is_file() or not manifest_path.is_file():
            raise FileNotFoundError(
                f"Expected dataset.json and manifest.jsonl under {self.root}"
            )
        self.metadata: Dict = json.loads(metadata_path.read_text(encoding="utf-8"))
        if split is not None and split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, test, or None")
        self.samples: List[Dict] = []
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                matches_split = split is None or item.get("split") == split
                matches_dataset = (
                    self.dataset is None
                    or str(item.get("dataset", "")).casefold() == self.dataset
                )
                if matches_split and matches_dataset:
                    self.samples.append(item)
        if max_samples is not None:
            if max_samples < 0:
                raise ValueError("max_samples must be non-negative")
            self.samples = self.samples[:max_samples]
        if not self.samples:
            raise ValueError(f"No samples found for split={split!r} in {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def _resolve(self, relative_path: str) -> Path:
        path = (self.root / relative_path).resolve()
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"Manifest path escapes dataset root: {relative_path}") from exc
        return path

    def __getitem__(self, index: int) -> Dict:
        item = self.samples[index]
        rgb_array = np.asarray(Image.open(self._resolve(item["rgb"])).convert("RGB"))
        rgb = torch.from_numpy(rgb_array.copy()).permute(2, 0, 1).float().div_(255.0)

        dsm_array = np.load(self._resolve(item["dsm"]), allow_pickle=False)
        if dsm_array.ndim == 3 and dsm_array.shape[0] == 1:
            dsm_array = dsm_array[0]
        if dsm_array.ndim != 2:
            raise ValueError(f"Expected HxW DSM array, got {dsm_array.shape}")
        dsm = torch.from_numpy(np.asarray(dsm_array, dtype=np.float32).copy()).unsqueeze(0)

        mask_array = np.asarray(Image.open(self._resolve(item["mask"])), dtype=np.uint8)
        if mask_array.ndim != 2:
            raise ValueError(f"Expected single-channel mask, got {mask_array.shape}")
        mask = torch.from_numpy(mask_array.copy()).long()
        if rgb.shape[-2:] != dsm.shape[-2:] or rgb.shape[-2:] != mask.shape[-2:]:
            raise ValueError(
                f"Modality shape mismatch for {item['id']}: "
                f"rgb={tuple(rgb.shape)}, dsm={tuple(dsm.shape)}, mask={tuple(mask.shape)}"
            )

        sample = {
            "rgb": rgb,
            "image": rgb,
            "dsm": dsm,
            "mask": mask,
            "id": item["id"],
        }
        if self.return_meta:
            sample["meta"] = item
        if self.transform is not None:
            sample = self.transform(sample)
        return sample

