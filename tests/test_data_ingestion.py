"""Unit tests for the data ingestion stage (_ingest_local and record schema)."""

from pathlib import Path

import pytest

from src.data_ingestion.blob_reader import _ingest_local

EXPECTED_KEYS = {"id", "iris_path", "fingerprint_path", "split"}


def _make_dataset(root: Path, pairs: list[str], iris_only: list[str] = None, fp_only: list[str] = None):
    """Helper to create a local dataset directory structure for testing."""
    (root / "iris").mkdir(parents=True, exist_ok=True)
    (root / "fingerprint").mkdir(parents=True, exist_ok=True)
    for stem in pairs:
        (root / "iris" / f"{stem}.jpg").write_bytes(b"")
        (root / "fingerprint" / f"{stem}.jpg").write_bytes(b"")
    for stem in (iris_only or []):
        (root / "iris" / f"{stem}.jpg").write_bytes(b"")
    for stem in (fp_only or []):
        (root / "fingerprint" / f"{stem}.jpg").write_bytes(b"")


def test_ingest_local_empty_dirs(tmp_path):
    _make_dataset(tmp_path, pairs=[])
    records = _ingest_local(str(tmp_path))
    assert records == []


def test_ingest_local_paired(tmp_path):
    _make_dataset(tmp_path, pairs=["001", "002", "003"])
    records = _ingest_local(str(tmp_path))
    assert len(records) == 3
    ids = {r["id"] for r in records}
    assert ids == {"001", "002", "003"}


def test_ingest_local_record_schema(tmp_path):
    _make_dataset(tmp_path, pairs=["001"])
    records = _ingest_local(str(tmp_path))
    assert len(records) == 1
    rec = records[0]
    assert EXPECTED_KEYS.issubset(rec.keys()), f"Missing keys: {EXPECTED_KEYS - rec.keys()}"
    assert rec["split"] == "train"
    assert rec["id"] == "001"


def test_ingest_local_no_match(tmp_path):
    """Unmatched iris/fingerprint files should not produce records."""
    _make_dataset(tmp_path, pairs=[], iris_only=["001"], fp_only=["002"])
    records = _ingest_local(str(tmp_path))
    assert records == []


def test_ingest_local_partial_match(tmp_path):
    """Only matched pairs should appear in output."""
    _make_dataset(tmp_path, pairs=["001"], iris_only=["002"], fp_only=["003"])
    records = _ingest_local(str(tmp_path))
    assert len(records) == 1
    assert records[0]["id"] == "001"


def test_ingest_local_missing_dirs(tmp_path):
    """Missing iris/ or fingerprint/ dirs should return empty list without raising."""
    records = _ingest_local(str(tmp_path))
    assert records == []


def test_ingest_local_paths_are_strings(tmp_path):
    _make_dataset(tmp_path, pairs=["sample"])
    records = _ingest_local(str(tmp_path))
    rec = records[0]
    assert isinstance(rec["iris_path"], str)
    assert isinstance(rec["fingerprint_path"], str)
