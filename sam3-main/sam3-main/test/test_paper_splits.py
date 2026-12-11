from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root / "scripts"))
import prepare_airs_dataset as prep
from airs_dataset_protocol import DATASET_FORMAT_VERSION, validate_paper_dataset


def test_preprocessor_uses_paper_standard_tile_splits():
    pairs = [
        SimpleNamespace(dataset="potsdam", tile_id="2_13"),
        SimpleNamespace(dataset="potsdam", tile_id="2_10"),
        SimpleNamespace(dataset="potsdam", tile_id="7_10"),
        SimpleNamespace(dataset="potsdam", tile_id="2_11"),
        SimpleNamespace(dataset="vaihingen", tile_id="30"),
        SimpleNamespace(dataset="vaihingen", tile_id="2"),
        SimpleNamespace(dataset="vaihingen", tile_id="1"),
    ]
    splits = prep.assign_splits(pairs)
    assert splits[("potsdam", "2_13")] == "test"
    assert splits[("potsdam", "2_10")] == "val"
    assert splits[("potsdam", "7_10")] == "excluded"
    assert splits[("potsdam", "2_11")] == "train"
    assert splits[("vaihingen", "30")] == "val"
    assert splits[("vaihingen", "2")] == "test"
    assert splits[("vaihingen", "1")] == "train"


def test_preprocessor_defaults_to_paper_patch_size():
    assert prep.DEFAULT_PATCH_SIZE == 1024
    assert DATASET_FORMAT_VERSION == 2


def test_training_preflight_rejects_mislabeled_dataset(tmp_path):
    import json

    metadata = {
        "format_version": 2,
        "split_protocol": "ISPRS standard tile splits specified in the GASAM3-RS paper",
        "patch_size": 1024,
        "stride": 1024,
        "num_tiles": 1,
        "num_patches": 1,
        "tiles": [
            {"dataset": "vaihingen", "tile_id": "30", "split": "train", "patches": 1}
        ],
    }
    (tmp_path / "dataset.json").write_text(json.dumps(metadata), encoding="utf-8")
    (tmp_path / "manifest.jsonl").write_text(
        json.dumps(
            {
                "dataset": "vaihingen",
                "tile_id": "30",
                "split": "train",
                "height": 1024,
                "width": 1024,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Incorrect split"):
        validate_paper_dataset(tmp_path)
