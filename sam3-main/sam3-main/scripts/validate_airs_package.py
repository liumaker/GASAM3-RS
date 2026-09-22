#!/usr/bin/env python3
"""Dependency-free structural validation for a prepared AIRS package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Prepared dataset directory")
    return parser.parse_args(argv)


def safe_resolve(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    path.relative_to(root)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = args.root.expanduser().resolve()
    metadata = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    if metadata.get("format_version") != 1:
        raise ValueError(f"Unsupported format_version: {metadata.get('format_version')}")
    manifest_path = root / "manifest.jsonl"
    records = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    expected = int(metadata.get("num_patches", len(records)))
    if len(records) != expected:
        raise ValueError(f"manifest records={len(records)} but metadata says {expected}")
    ids = [record["id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("manifest contains duplicate sample ids")
    for record in records:
        safe_resolve(root, record["rgb"])
        safe_resolve(root, record["dsm"])
        safe_resolve(root, record["mask"])
    print(
        json.dumps(
            {
                "root": str(root),
                "tiles": metadata.get("num_tiles"),
                "records": len(records),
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

