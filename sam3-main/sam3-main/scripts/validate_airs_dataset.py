#!/usr/bin/env python3
"""Validate a prepared AIRS RGB+DSM dataset package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Prepared dataset directory")
    parser.add_argument(
        "--sample-count",
        type=int,
        default=0,
        help="Validate only the first N records (0 validates all)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = args.root.expanduser().resolve()
    metadata = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    if metadata.get("format_version") != 1:
        raise ValueError(f"Unsupported format_version: {metadata.get('format_version')}")
    if metadata.get("modalities") != ["rgb", "dsm"]:
        raise ValueError(f"Unexpected modalities: {metadata.get('modalities')}")
    records = []
    with (root / "manifest.jsonl").open("r", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if not records:
        raise ValueError("manifest.jsonl contains no samples")
    selected = records if args.sample_count <= 0 else records[: args.sample_count]
    if args.sample_count < 0:
        raise ValueError("sample-count must be non-negative")

    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("manifest contains duplicate sample ids")
    split_counts = {}
    for record in records:
        split_counts[record["split"]] = split_counts.get(record["split"], 0) + 1

    class_ids = {item["id"] for item in metadata["classes"]}
    ignore_index = int(metadata["mask"]["ignore_index"])
    for index, record in enumerate(selected, start=1):
        def resolve(relative: str) -> Path:
            path = (root / relative).resolve()
            path.relative_to(root)
            if not path.is_file():
                raise FileNotFoundError(path)
            return path

        rgb = np.asarray(Image.open(resolve(record["rgb"])).convert("RGB"))
        dsm = np.load(resolve(record["dsm"]), allow_pickle=False)
        mask = np.asarray(Image.open(resolve(record["mask"])), dtype=np.uint8)
        if dsm.ndim == 3 and dsm.shape[0] == 1:
            dsm = dsm[0]
        if rgb.shape[:2] != dsm.shape or rgb.shape[:2] != mask.shape:
            raise ValueError(
                f"shape mismatch for {record['id']}: "
                f"rgb={rgb.shape}, dsm={dsm.shape}, mask={mask.shape}"
            )
        if rgb.shape[:2] != (
            int(metadata["patch_size"]),
            int(metadata["patch_size"]),
        ):
            raise ValueError(f"non-fixed RGB shape for {record['id']}: {rgb.shape}")
        if not np.isfinite(dsm).all():
            raise ValueError(f"DSM contains non-finite values for {record['id']}")
        if float(dsm.min()) < -1e-5 or float(dsm.max()) > 1.00001:
            raise ValueError(f"DSM is outside [0, 1] for {record['id']}")
        observed = set(np.unique(mask).tolist())
        allowed = class_ids | {ignore_index}
        unexpected = observed - allowed
        if unexpected:
            raise ValueError(f"unexpected mask ids {unexpected} for {record['id']}")
        if index == 1 or index % 1000 == 0:
            print(f"validated {index}/{len(selected)} samples", flush=True)

    print(
        json.dumps(
            {
                "root": str(root),
                "tiles": metadata["num_tiles"],
                "records": len(records),
                "validated": len(selected),
                "splits": split_counts,
                "status": "ok",
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)

