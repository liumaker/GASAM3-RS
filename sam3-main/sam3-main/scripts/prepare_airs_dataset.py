#!/usr/bin/env python3
"""Prepare paired RGB/DSM/semantic-mask patches from ISPRS AIRS data.

The input directory is expected to contain the original Potsdam and/or
Vaihingen downloads under ``Potsdam`` and ``Vaihingen``.  The output is a
portable directory with fixed-size RGB PNGs, normalized DSM NumPy arrays,
indexed semantic masks, and a JSONL manifest.

Only Python, NumPy, and Pillow are required at runtime.  Windows ``tar.exe``
is used for archives (it can read both ZIP and RAR on supported Windows 10/11
installations).  ``bsdtar`` or ``7z`` can be used when available as fallbacks.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


FORMAT_VERSION = 1
IGNORE_LABEL = 255
DEFAULT_PATCH_SIZE = 1008

# ISPRS semantic label colors.  The order is stable and becomes the class id
# stored in the output mask (0..5).  255 is reserved for unknown/boundary
# pixels and padding.
CLASS_DEFINITIONS = [
    {"id": 0, "name": "impervious_surface", "color": [255, 255, 255]},
    {"id": 1, "name": "building", "color": [0, 0, 255]},
    {"id": 2, "name": "low_vegetation", "color": [0, 255, 255]},
    {"id": 3, "name": "tree", "color": [0, 255, 0]},
    {"id": 4, "name": "car", "color": [255, 255, 0]},
    {"id": 5, "name": "clutter", "color": [255, 0, 0]},
]
COLOR_TO_CLASS = {tuple(item["color"]): item["id"] for item in CLASS_DEFINITIONS}


@dataclass(frozen=True)
class TilePair:
    dataset: str
    tile_id: str
    rgb: Path
    dsm: Path
    mask: Path
    resolution_m: float


@dataclass
class TileStats:
    dsm_min: float
    dsm_max: float
    dsm_p01: float
    dsm_p99: float
    dsm_finite_fraction: float


def log(message: str) -> None:
    print(f"[airs] {message}", flush=True)


def casefold_path(path: Path) -> str:
    return str(path).replace("\\", "/").casefold()


def find_archive(root: Path, name: str) -> Optional[Path]:
    wanted = name.casefold()
    for path in root.rglob("*"):
        if path.is_file() and path.name.casefold() == wanted:
            return path
    return None


def find_extractor() -> Optional[str]:
    for command in ("tar", "bsdtar", "7z", "7zz"):
        resolved = shutil.which(command)
        if resolved:
            return resolved
    return None


def extract_archive(archive: Path, destination: Path) -> None:
    """Extract ZIP/RAR using a system archive tool or Python ZIP support."""

    destination.mkdir(parents=True, exist_ok=True)
    tool = find_extractor()
    suffix = archive.suffix.casefold()
    if tool:
        tool_name = Path(tool).name.casefold()
        if tool_name in {"7z", "7zz", "7z.exe", "7zz.exe"}:
            command = [tool, "x", "-y", f"-o{destination}", str(archive)]
        else:
            command = [tool, "-xf", str(archive), "-C", str(destination)]
        log(f"extracting {archive.name}")
        subprocess.run(command, check=True)
        return

    if suffix == ".zip":
        log(f"extracting {archive.name} with Python zipfile")
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(destination)
        return

    raise RuntimeError(
        f"Cannot extract {archive}. Install Windows tar.exe, bsdtar, or 7-Zip."
    )


def ensure_extracted(archive: Path, destination: Path) -> Path:
    marker = destination / ".complete"
    if marker.exists():
        return destination
    if destination.exists():
        shutil.rmtree(destination)
    destination.mkdir(parents=True, exist_ok=True)
    extract_archive(archive, destination)
    marker.write_text(
        json.dumps(
            {"archive": str(archive), "size": archive.stat().st_size},
            indent=2,
        ),
        encoding="utf-8",
    )
    return destination


def iter_tifs(root: Path) -> Iterable[Path]:
    if not root.exists():
        return
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.casefold() in {".tif", ".tiff"}:
            yield path


def parse_potsdam_id(name: str) -> Optional[str]:
    match = re.search(
        r"(?:top|dsm)_potsdam_0*(\d+)_0*(\d+)", name.casefold()
    )
    if not match:
        return None
    return f"{int(match.group(1))}_{int(match.group(2))}"


def parse_vaihingen_area(name: str) -> Optional[str]:
    match = re.search(r"area0*(\d+)", name.casefold())
    return str(int(match.group(1))) if match else None


def build_potsdam_pairs(data_root: Path, cache_root: Path) -> List[TilePair]:
    dataset_root = data_root / "Potsdam"
    if not dataset_root.exists():
        raise FileNotFoundError(f"Missing Potsdam directory: {dataset_root}")

    # Prefer already extracted files.  Otherwise extract only the canonical
    # RGB, DSM, and complete-label archives into a local cache.
    files = list(iter_tifs(dataset_root))
    rgb_files = {
        parse_potsdam_id(path.stem): path
        for path in files
        if "_rgb" in path.stem.casefold() and parse_potsdam_id(path.stem)
    }
    dsm_files = {
        parse_potsdam_id(path.stem): path
        for path in files
        if path.stem.casefold().startswith("dsm_potsdam_")
        and parse_potsdam_id(path.stem)
    }
    mask_files = {
        parse_potsdam_id(path.stem): path
        for path in files
        if "_label" in path.stem.casefold() and parse_potsdam_id(path.stem)
    }

    if not (rgb_files and dsm_files and mask_files):
        archive_specs = (
            ("2_Ortho_RGB.zip", "rgb"),
            ("1_DSM.rar", "dsm"),
            ("5_Labels_all.zip", "labels"),
        )
        extracted_roots = []
        for archive_name, kind in archive_specs:
            archive = find_archive(dataset_root, archive_name)
            if archive is None:
                raise FileNotFoundError(
                    f"Cannot find {archive_name} under {dataset_root}"
                )
            extracted_roots.append(
                ensure_extracted(archive, cache_root / "Potsdam" / kind)
            )
        files = [path for root in extracted_roots for path in iter_tifs(root)]
        rgb_files = {
            parse_potsdam_id(path.stem): path
            for path in files
            if "_rgb" in path.stem.casefold() and parse_potsdam_id(path.stem)
        }
        dsm_files = {
            parse_potsdam_id(path.stem): path
            for path in files
            if path.stem.casefold().startswith("dsm_potsdam_")
            and parse_potsdam_id(path.stem)
        }
        mask_files = {
            parse_potsdam_id(path.stem): path
            for path in files
            if "_label" in path.stem.casefold() and parse_potsdam_id(path.stem)
        }

    common = sorted(set(rgb_files) & set(dsm_files) & set(mask_files), key=_tile_key)
    if not common:
        raise RuntimeError("No complete Potsdam RGB/DSM/label pairs found")
    missing = {
        "rgb": sorted(
            (set(dsm_files) | set(mask_files)) - set(rgb_files), key=_tile_key
        ),
        "dsm": sorted(
            (set(rgb_files) | set(mask_files)) - set(dsm_files), key=_tile_key
        ),
        "mask": sorted(
            (set(rgb_files) | set(dsm_files)) - set(mask_files), key=_tile_key
        ),
    }
    missing = {key: value for key, value in missing.items() if value}
    if missing:
        raise RuntimeError(f"Incomplete Potsdam tile pairing: {missing}")
    return [
        TilePair(
            dataset="potsdam",
            tile_id=tile_id,
            rgb=rgb_files[tile_id],
            dsm=dsm_files[tile_id],
            mask=mask_files[tile_id],
            resolution_m=0.05,
        )
        for tile_id in common
    ]


def build_vaihingen_pairs(data_root: Path, cache_root: Path) -> List[TilePair]:
    dataset_root = data_root / "Vaihingen"
    if not dataset_root.exists():
        raise FileNotFoundError(f"Missing Vaihingen directory: {dataset_root}")

    def collect() -> Tuple[Dict[str, Path], Dict[str, Path], Dict[str, Path]]:
        files = list(iter_tifs(dataset_root))
        tops = {
            parse_vaihingen_area(path.stem): path
            for path in files
            if path.parent.name.casefold() == "top"
            and path.stem.casefold().startswith("top_mosaic_09cm_area")
            and parse_vaihingen_area(path.stem)
        }
        dsms = {
            parse_vaihingen_area(path.stem): path
            for path in files
            if path.parent.name.casefold() == "dsm"
            and path.stem.casefold().startswith("dsm_09cm_matching_area")
            and parse_vaihingen_area(path.stem)
        }
        labels = {
            parse_vaihingen_area(path.stem): path
            for path in files
            if "ground_truth_complete" in casefold_path(path)
            and "_noboundary" not in path.stem.casefold()
            and parse_vaihingen_area(path.stem)
        }
        return tops, dsms, labels

    top_files, dsm_files, mask_files = collect()
    if not (top_files and dsm_files and mask_files):
        semantic_archive = find_archive(
            dataset_root, "ISPRS_semantic_labeling_Vaihingen.zip"
        )
        gt_archive = find_archive(
            dataset_root,
            "ISPRS_semantic_labeling_Vaihingen_ground_truth_COMPLETE.zip",
        )
        if semantic_archive is None or gt_archive is None:
            raise FileNotFoundError(
                "Vaihingen tile files are incomplete and canonical archives were not found"
            )
        ensure_extracted(
            semantic_archive,
            cache_root / "Vaihingen" / "ISPRS_semantic_labeling_Vaihingen",
        )
        ensure_extracted(
            gt_archive,
            cache_root
            / "Vaihingen"
            / "ISPRS_semantic_labeling_Vaihingen_ground_truth_COMPLETE",
        )
        # Search the cache as well as the source directory.
        original_root = dataset_root
        dataset_root = cache_root / "Vaihingen"
        top_files = {}
        dsm_files = {}
        mask_files = {}
        for path in iter_tifs(dataset_root):
            area = parse_vaihingen_area(path.stem)
            if not area:
                continue
            if path.parent.name.casefold() == "top":
                top_files[area] = path
            elif path.parent.name.casefold() == "dsm":
                dsm_files[area] = path
            elif "ground_truth_complete" in casefold_path(path):
                mask_files[area] = path
        if not (top_files and dsm_files and mask_files):
            raise RuntimeError(
                f"Could not discover Vaihingen files after extraction under {dataset_root}"
            )
        # Keep the variable used for diagnostics meaningful.
        _ = original_root

    common = sorted(set(top_files) & set(dsm_files) & set(mask_files), key=_tile_key)
    if not common:
        raise RuntimeError("No complete Vaihingen RGB/DSM/label pairs found")
    orphan_labels = sorted(set(mask_files) - set(top_files) - set(dsm_files), key=_tile_key)
    if orphan_labels:
        log(f"ignoring Vaihingen labels without RGB+DSM: areas {orphan_labels}")
    missing = {
        "rgb": sorted((set(dsm_files) | set(mask_files)) - set(top_files), key=_tile_key),
        "dsm": sorted((set(top_files) | set(mask_files)) - set(dsm_files), key=_tile_key),
        "mask": sorted((set(top_files) | set(dsm_files)) - set(mask_files), key=_tile_key),
    }
    missing = {key: value for key, value in missing.items() if value}
    if missing:
        raise RuntimeError(f"Incomplete Vaihingen tile pairing: {missing}")
    return [
        TilePair(
            dataset="vaihingen",
            tile_id=tile_id,
            rgb=top_files[tile_id],
            dsm=dsm_files[tile_id],
            mask=mask_files[tile_id],
            resolution_m=0.09,
        )
        for tile_id in common
    ]


def _tile_key(tile_id: str) -> Tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", tile_id))


def open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def open_dsm(path: Path) -> Image.Image:
    with Image.open(path) as image:
        if image.mode == "F":
            return image.copy()
        return image.convert("F")


def dsm_stats(image: Image.Image, sample_size: int = 512) -> TileStats:
    width, height = image.size
    scale = min(1.0, float(sample_size) / max(width, height))
    sample_size_xy = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    sample = np.asarray(
        image.resize(sample_size_xy, Image.Resampling.BILINEAR), dtype=np.float32
    )
    finite = sample[np.isfinite(sample)]
    if finite.size == 0:
        raise ValueError("DSM contains no finite values")
    p01, p99 = np.percentile(finite, [1.0, 99.0]).astype(np.float64)
    minimum = float(np.min(finite))
    maximum = float(np.max(finite))
    if maximum <= minimum:
        p01, p99 = minimum, maximum
    return TileStats(
        dsm_min=minimum,
        dsm_max=maximum,
        dsm_p01=float(p01),
        dsm_p99=float(p99),
        dsm_finite_fraction=float(finite.size / sample.size),
    )


def crop_float(
    image: Image.Image,
    box: Tuple[int, int, int, int],
    patch_size: int,
    fill_value: float = 0.0,
) -> np.ndarray:
    left, top, right, bottom = box
    crop = np.asarray(image.crop(box), dtype=np.float32)
    height, width = crop.shape[:2]
    output = np.full((patch_size, patch_size), fill_value, dtype=np.float32)
    output[:height, :width] = crop.reshape(height, width)
    return output


def crop_rgb(image: Image.Image, box: Tuple[int, int, int, int], patch_size: int) -> Image.Image:
    crop = image.crop(box)
    output = Image.new("RGB", (patch_size, patch_size), (0, 0, 0))
    output.paste(crop, (0, 0))
    return output


def crop_mask(
    image: Image.Image,
    box: Tuple[int, int, int, int],
    patch_size: int,
) -> np.ndarray:
    crop = np.asarray(image.crop(box).convert("RGB"), dtype=np.uint8)
    height, width = crop.shape[:2]
    output = np.full((patch_size, patch_size), IGNORE_LABEL, dtype=np.uint8)
    for color, class_id in COLOR_TO_CLASS.items():
        output[:height, :width][np.all(crop == color, axis=2)] = class_id
    return output


def normalize_dsm(values: np.ndarray, stats: TileStats) -> np.ndarray:
    low, high = stats.dsm_p01, stats.dsm_p99
    if high <= low + 1e-6:
        output = np.zeros_like(values, dtype=np.float32)
    else:
        output = (values - low) / (high - low)
        output = np.clip(output, 0.0, 1.0).astype(np.float32, copy=False)
    output[~np.isfinite(values)] = 0.0
    return output


def assign_splits(
    pairs: Sequence[TilePair], val_ratio: float, test_ratio: float, seed: int
) -> Dict[Tuple[str, str], str]:
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio and test_ratio must be non-negative and sum to < 1")
    result: Dict[Tuple[str, str], str] = {}
    by_dataset: Dict[str, List[str]] = {}
    for pair in pairs:
        by_dataset.setdefault(pair.dataset, []).append(pair.tile_id)
    for dataset, tile_ids in sorted(by_dataset.items()):
        tile_ids = sorted(set(tile_ids), key=_tile_key)
        random.Random(seed + sum(ord(c) for c in dataset)).shuffle(tile_ids)
        count = len(tile_ids)
        test_count = max(1, int(round(count * test_ratio))) if test_ratio else 0
        val_count = max(1, int(round(count * val_ratio))) if val_ratio else 0
        if test_count + val_count >= count:
            val_count = max(0, min(val_count, count - test_count - 1))
        for index, tile_id in enumerate(tile_ids):
            split = "test" if index < test_count else (
                "val" if index < test_count + val_count else "train"
            )
            result[(dataset, tile_id)] = split
    return result


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def process_pair(
    pair: TilePair,
    output_root: Path,
    split: str,
    patch_size: int,
    stride: int,
    min_valid_ratio: float,
    dsm_sample_size: int,
    manifest_handle,
) -> int:
    rgb = open_rgb(pair.rgb)
    dsm = open_dsm(pair.dsm)
    mask = open_rgb(pair.mask)
    source_sizes = {
        "rgb": [rgb.width, rgb.height],
        "dsm": [dsm.width, dsm.height],
        "mask": [mask.width, mask.height],
    }
    common_width = min(rgb.width, dsm.width, mask.width)
    common_height = min(rgb.height, dsm.height, mask.height)
    if common_width <= 0 or common_height <= 0:
        raise ValueError(f"Empty source tile: {pair.dataset}/{pair.tile_id}")
    if len({tuple(size) for size in source_sizes.values()}) != 1:
        log(
            f"{pair.dataset}/{pair.tile_id} dimensions differ; cropping all modalities "
            f"to common top-left overlap {(common_width, common_height)} from {source_sizes}"
        )
        rgb = rgb.crop((0, 0, common_width, common_height))
        dsm = dsm.crop((0, 0, common_width, common_height))
        mask = mask.crop((0, 0, common_width, common_height))

    stats = dsm_stats(dsm, sample_size=dsm_sample_size)
    width, height = rgb.size
    patch_count = 0
    for top in range(0, height, stride):
        for left in range(0, width, stride):
            right = min(left + patch_size, width)
            bottom = min(top + patch_size, height)
            box = (left, top, right, bottom)
            mask_patch = crop_mask(mask, box, patch_size)
            valid_ratio = float(np.count_nonzero(mask_patch != IGNORE_LABEL)) / float(
                patch_size * patch_size
            )
            if valid_ratio < min_valid_ratio:
                continue
            rgb_patch = crop_rgb(rgb, box, patch_size)
            dsm_patch = normalize_dsm(
                crop_float(dsm, box, patch_size, fill_value=stats.dsm_p01), stats
            )
            sample_id = (
                f"{pair.dataset}_{pair.tile_id.replace('_', '-')}_"
                f"y{top:05d}_x{left:05d}"
            )
            rgb_rel = Path("rgb") / f"{sample_id}.png"
            dsm_rel = Path("dsm") / f"{sample_id}.npy"
            mask_rel = Path("mask") / f"{sample_id}.png"
            rgb_path = output_root / rgb_rel
            dsm_path = output_root / dsm_rel
            mask_path = output_root / mask_rel
            rgb_path.parent.mkdir(parents=True, exist_ok=True)
            dsm_path.parent.mkdir(parents=True, exist_ok=True)
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            rgb_patch.save(rgb_path, format="PNG", optimize=True)
            np.save(dsm_path, dsm_patch.astype(np.float32), allow_pickle=False)
            Image.fromarray(mask_patch, mode="L").save(
                mask_path, format="PNG", optimize=True
            )
            manifest_handle.write(
                json.dumps(
                    {
                        "id": sample_id,
                        "dataset": pair.dataset,
                        "tile_id": pair.tile_id,
                        "split": split,
                        "rgb": rgb_rel.as_posix(),
                        "dsm": dsm_rel.as_posix(),
                        "mask": mask_rel.as_posix(),
                        "height": patch_size,
                        "width": patch_size,
                        "valid_height": bottom - top,
                        "valid_width": right - left,
                        "x": left,
                        "y": top,
                        "resolution_m": pair.resolution_m,
                        "dsm_normalization": {
                            "method": "tile_percentile_01_99",
                            "source_min": stats.dsm_min,
                            "source_max": stats.dsm_max,
                            "low": stats.dsm_p01,
                            "high": stats.dsm_p99,
                        },
                        "valid_mask_ratio": valid_ratio,
                        "source_sizes": source_sizes,
                        "aligned_size": [common_width, common_height],
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )
            patch_count += 1
    rgb.close()
    dsm.close()
    mask.close()
    return patch_count


def make_archive(output_root: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.exists():
        archive_path.unlink()
    log(f"writing package {archive_path}")
    with zipfile.ZipFile(
        archive_path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=6,
        allowZip64=True,
    ) as archive:
        for path in sorted(output_root.rglob("*")):
            if path.is_file() and ".cache" not in path.parts:
                archive.write(path, arcname=path.relative_to(output_root).as_posix())


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Directory containing Potsdam and Vaihingen (default: repository airs/data)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: airs/processed_rgb_dsm)",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=("potsdam", "vaihingen"),
        default=("potsdam", "vaihingen"),
    )
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-valid-ratio", type=float, default=0.0)
    parser.add_argument("--dsm-sample-size", type=int, default=512)
    parser.add_argument("--limit-tiles", type=int, default=None)
    parser.add_argument("--pack", action="store_true", help="Create a ZIP package")
    parser.add_argument("--package-path", type=Path, default=None)
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="Keep temporary extracted archives under output/.cache",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output directory",
    )
    return parser.parse_args(argv)


def repository_root() -> Path:
    # scripts/prepare_airs_dataset.py -> sam3-main/sam3-main/scripts -> D:/SAM
    return Path(__file__).resolve().parents[3]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.patch_size <= 0 or args.stride is not None and args.stride <= 0:
        raise ValueError("patch-size and stride must be positive")
    stride = args.stride or args.patch_size
    root = repository_root()
    data_root = (args.data_root or root / "airs" / "data").resolve()
    output_root = (args.output_dir or root / "airs" / "processed_rgb_dsm").resolve()
    if output_root.exists() and any(output_root.iterdir()):
        if not args.overwrite:
            raise FileExistsError(
                f"Output is not empty: {output_root}. Use --overwrite to replace it."
            )
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    cache_root = output_root / ".cache"

    pairs: List[TilePair] = []
    if "potsdam" in args.datasets:
        pairs.extend(build_potsdam_pairs(data_root, cache_root))
    if "vaihingen" in args.datasets:
        pairs.extend(build_vaihingen_pairs(data_root, cache_root))
    pairs = sorted(pairs, key=lambda item: (item.dataset, _tile_key(item.tile_id)))
    if args.limit_tiles is not None:
        pairs = pairs[: args.limit_tiles]
    if not pairs:
        raise RuntimeError("No dataset tiles selected")
    split_map = assign_splits(pairs, args.val_ratio, args.test_ratio, args.seed)

    manifest_path = output_root / "manifest.jsonl"
    start = time.time()
    total_patches = 0
    tile_records = []
    with manifest_path.open("w", encoding="utf-8", newline="\n") as handle:
        for index, pair in enumerate(pairs, start=1):
            split = split_map[(pair.dataset, pair.tile_id)]
            log(
                f"[{index}/{len(pairs)}] {pair.dataset}/{pair.tile_id} "
                f"split={split} source={pair.rgb.name}"
            )
            count = process_pair(
                pair,
                output_root,
                split,
                args.patch_size,
                stride,
                args.min_valid_ratio,
                args.dsm_sample_size,
                handle,
            )
            total_patches += count
            tile_records.append(
                {
                    "dataset": pair.dataset,
                    "tile_id": pair.tile_id,
                    "split": split,
                    "patches": count,
                    "source_rgb": pair.rgb.name,
                    "source_dsm": pair.dsm.name,
                    "source_mask": pair.mask.name,
                }
            )

    metadata = {
        "format_version": FORMAT_VERSION,
        "task": "semantic_segmentation",
        "modalities": ["rgb", "dsm"],
        "rgb": {"storage": "png", "channels": 3, "range": [0, 1]},
        "dsm": {
            "storage": "npy",
            "dtype": "float32",
            "channels": 1,
            "range": [0, 1],
            "normalization": "tile_percentile_01_99",
            "padding_value": 0.0,
        },
        "mask": {
            "storage": "png",
            "dtype": "uint8",
            "ignore_index": IGNORE_LABEL,
        },
        "patch_size": args.patch_size,
        "stride": stride,
        "seed": args.seed,
        "classes": CLASS_DEFINITIONS,
        "tiles": tile_records,
        "num_tiles": len(pairs),
        "num_patches": total_patches,
        "created_by": "scripts/prepare_airs_dataset.py",
    }
    write_json(output_root / "dataset.json", metadata)
    write_json(output_root / "classes.json", CLASS_DEFINITIONS)
    (output_root / "README.txt").write_text(
        "AIRS RGB+DSM dataset package.\n"
        "Read manifest.jsonl and resolve rgb/dsm/mask paths relative to this directory.\n"
        "RGB is uint8 PNG converted to float32 [0, 1]. DSM is float32 NPY normalized\n"
        "per source tile using the 1st and 99th percentiles. Mask is uint8 with\n"
        f"class ids 0..5 and ignore/padding id {IGNORE_LABEL}.\n",
        encoding="utf-8",
    )
    if not args.keep_cache and cache_root.exists():
        shutil.rmtree(cache_root)
    if args.pack:
        package_path = args.package_path or output_root.with_suffix(".zip")
        make_archive(output_root, package_path.resolve())
        log(f"package ready: {package_path.resolve()}")
    log(
        f"finished {len(pairs)} tiles / {total_patches} patches "
        f"in {time.time() - start:.1f}s: {output_root}"
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"[airs] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
