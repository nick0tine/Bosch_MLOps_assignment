"""Unit tests for data ingestion (_ingest_local)."""

from pathlib import Path

import pytest

from src.data_ingestion.blob_reader import _ingest_local

EXPECTED_KEYS = {"id", "fingerprint_path", "iris_left_path", "iris_right_path", "split"}

def tmp_path_factory():
    return Path("tests/tmp_data")  # Use fixed tmp for simplicity

def setup_module():
    tmp_root = tmp_path_factory()
    tmp_root.mkdir(exist_ok=True)

def _make_dataset(root: Path, pairs: list[str], iris_left_only: list[str] = None, iris_right_only: list[str] = None, fp_only: list[str] = None):
    """Helper to create test dataset."""
    (root / "fingerprint").mkdir(exist_ok=True)
    (root / "iris_left").mkdir(exist_ok=True)
    (root / "iris_right").mkdir(exist_ok=True)
    for stem in pairs:
        (root / "fingerprint" / f"{stem}.bmp").touch()
        (root / "iris_left" / f"{stem}.bmp").touch()
        (root / "iris_right" / f"{stem}.bmp").touch()
    for stem in iris_left_only or []:
        (root / "iris_left" / f"{stem}.bmp").touch()
    for stem in iris_right_only or []:
        (root / "iris_right" / f"{stem}.bmp").touch()
    for stem in fp_only or []:
        (root / "fingerprint" / f"{stem}.bmp").touch()

def test_ingest_local_empty(tmp_path):
    _make_dataset(tmp_path, [])
    records = _ingest_local(str(tmp_path))
    assert records == []

def test_ingest_local_paired(tmp_path):
    _make_dataset(tmp_path, ["001", "002"])
    records = _ingest_local(str(tmp_path))
    assert len(records) == 2
    assert {r["id"] for r in records} == {"001", "002"}

def test_schema(tmp_path):
    _make_dataset(tmp_path, ["001"])
    records = _ingest_local(str(tmp_path))
    rec = records[0]
    assert set(rec.keys()) >= EXPECTED_KEYS
    assert rec["split"] == "train"
    assert rec["id"] == "001"

def test_no_pair(tmp_path):
    _make_dataset(tmp_path, [], iris_left_only=["a"], fp_only=["b"])
    records = _ingest_local(str(tmp_path))
    assert records == []

def test_partial(tmp_path):
    _make_dataset(tmp_path, ["001"], iris_left_only=["002"])
    records = _ingest_local(str(tmp_path))
    assert len(records) == 1

def test_paths_str(tmp_path):
    _make_dataset(tmp_path, ["test"])
    records = _ingest_local(str(tmp_path))
    rec = records[0]
    assert all(isinstance(p, str) for p in [rec["fingerprint_path"], rec["iris_left_path"], rec["iris_right_path"]])

