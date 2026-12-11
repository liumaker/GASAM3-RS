"""Shared AIRS/ISPRS dataset version and tile-split protocol."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Tuple, Union


DATASET_FORMAT_VERSION = 2
SPLIT_PROTOCOL = "ISPRS standard tile splits specified in the GASAM3-RS paper"
PATCH_SIZE = 1024

POTSDAM_TEST_IDS = frozenset(
    {
        "2_13", "2_14", "3_13", "3_14", "4_13", "4_14", "4_15",
        "5_13", "5_14", "5_15", "6_13", "6_14", "6_15", "7_13",
    }
)
VAIHINGEN_TEST_IDS = frozenset(
    {
        "2", "4", "6", "8", "10", "12", "14", "16", "20",
        "22", "24", "27", "29", "31", "33", "35", "38",
    }
)


def paper_split(dataset: str, tile_id: str) -> str:
    """Return the fixed paper split for one Potsdam or Vaihingen tile."""

    dataset_key = dataset.casefold()
    if dataset_key == "potsdam":
        if tile_id == "7_10":
            return "excluded"
        if tile_id in POTSDAM_TEST_IDS:
            return "test"
        if tile_id == "2_10":
            return "val"
        return "train"
    if dataset_key == "vaihingen":
        if tile_id in VAIHINGEN_TEST_IDS:
            return "test"
        if tile_id == "30":
            return "val"
        return "train"
    raise ValueError(f"No paper split is defined for dataset {dataset!r}")


def validate_paper_dataset(root: Union[str, Path]) -> Dict:
    """Fail before training if a package uses stale/non-paper splits or patches."""

    root = Path(root).expanduser().resolve()
    metadata_path = root / "dataset.json"
    manifest_path = root / "manifest.jsonl"
    if not metadata_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(
            f"Expected dataset.json and manifest.jsonl under {root}"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("format_version") != DATASET_FORMAT_VERSION:
        raise ValueError(
            f"Dataset package format {metadata.get('format_version')!r} is stale; "
            "rerun scripts/prepare_airs_dataset.py to create format 2 with the "
            "paper's fixed splits."
        )
    if metadata.get("split_protocol") != SPLIT_PROTOCOL:
        raise ValueError(
            "Dataset split protocol does not match the paper; "
            "rerun scripts/prepare_airs_dataset.py."
        )
    if metadata.get("patch_size") != PATCH_SIZE or metadata.get("stride") != PATCH_SIZE:
        raise ValueError(
            "Paper training requires 1024x1024 patches with stride 1024; "
            "rerun scripts/prepare_airs_dataset.py with its default patch settings."
        )

    tiles = metadata.get("tiles")
    if not isinstance(tiles, list):
        raise ValueError("dataset.json must contain a tile list")
    tile_splits: Dict[Tuple[str, str], str] = {}
    tile_patch_counts: Counter = Counter()
    for record in tiles:
        dataset = record.get("dataset")
        tile_id = str(record.get("tile_id"))
        expected = paper_split(dataset, tile_id)
        key = (dataset, tile_id)
        if key in tile_splits:
            raise ValueError(f"Duplicate tile record in dataset.json: {key}")
        if record.get("split") != expected:
            raise ValueError(
                f"Incorrect split for {dataset}/{tile_id}: "
                f"{record.get('split')!r}, expected {expected!r}"
            )
        tile_splits[key] = expected
        if int(record.get("patches", 0)) < 0:
            raise ValueError(f"Negative patch count for {dataset}/{tile_id}")

    sample_count = 0
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            item = json.loads(line)
            key = (item.get("dataset"), str(item.get("tile_id")))
            expected = tile_splits.get(key)
            if expected is None or expected == "excluded":
                raise ValueError(
                    f"Manifest line {line_number} refers to an unknown or excluded tile: {key}"
                )
            if item.get("split") != expected:
                raise ValueError(
                    f"Incorrect manifest split for {key}: "
                    f"{item.get('split')!r}, expected {expected!r}"
                )
            if item.get("height") != PATCH_SIZE or item.get("width") != PATCH_SIZE:
                raise ValueError(
                    f"Manifest line {line_number} is not a 1024x1024 patch"
                )
            tile_patch_counts[key] += 1
            sample_count += 1

    for record in tiles:
        key = (record["dataset"], str(record["tile_id"]))
        if int(record.get("patches", 0)) != tile_patch_counts[key]:
            raise ValueError(
                f"Patch count mismatch for {key}: metadata says "
                f"{record.get('patches')}, manifest has {tile_patch_counts[key]}"
            )
    if metadata.get("num_patches") != sample_count:
        raise ValueError(
            f"Patch count mismatch: dataset.json says {metadata.get('num_patches')}, "
            f"manifest has {sample_count}"
        )
    expected_tile_count = sum(split != "excluded" for split in tile_splits.values())
    if metadata.get("num_tiles") != expected_tile_count:
        raise ValueError(
            f"Tile count mismatch: dataset.json says {metadata.get('num_tiles')}, "
            f"tile records contain {expected_tile_count} included tiles"
        )
    return metadata
