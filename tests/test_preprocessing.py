"""Unit tests for the Ray/local preprocessing stage."""

import pyarrow.parquet as pq
import pytest
from src.pre_processing.ray_preprocessor import (_process_one_local,
                                                 preprocess_pipeline)


def _make_sample(stem: str, split: str = "train") -> dict:
    return {
        "id": stem,
        "iris_path": f"data/raw/iris/{stem}.jpg",
        "fingerprint_path": f"data/raw/fingerprint/{stem}.jpg",
        "split": split,
    }


def test_process_one_local_output_keys():
    sample = _make_sample("001")
    result = _process_one_local(sample)
    assert {"id", "iris_path", "fingerprint_path", "split", "status"}.issubset(result.keys())


def test_process_one_local_values_preserved():
    sample = _make_sample("001")
    result = _process_one_local(sample)
    assert result["id"] == "001"
    assert result["iris_path"] == sample["iris_path"]
    assert result["fingerprint_path"] == sample["fingerprint_path"]
    assert result["split"] == "train"
    assert result["status"] == "processed"


def test_process_one_local_default_split():
    """Missing split key should default to 'train'."""
    sample = {"id": "002", "iris_path": "i.jpg", "fingerprint_path": "f.jpg"}
    result = _process_one_local(sample)
    assert result["split"] == "train"


def test_preprocess_pipeline_local_empty(tmp_path):
    """Pipeline on empty records should write manifest with 0 rows."""
    meta = preprocess_pipeline(records=[], output_dir=str(tmp_path), use_ray=False)
    assert meta["num_samples"] == 0
    assert meta["backend"] == "local"
    manifest = tmp_path / "processed_manifest.parquet"
    assert manifest.exists()
    table = pq.read_table(manifest)
    assert table.num_rows == 0


def test_preprocess_pipeline_local_multiple(tmp_path):
    records = [_make_sample(str(i)) for i in range(5)]
    meta = preprocess_pipeline(records=records, output_dir=str(tmp_path), use_ray=False)
    assert meta["num_samples"] == 5
    assert meta["backend"] == "local"
    table = pq.read_table(meta["manifest_path"])
    assert table.num_rows == 5


def test_preprocess_pipeline_manifest_schema(tmp_path):
    records = [_make_sample("abc")]
    preprocess_pipeline(records=records, output_dir=str(tmp_path), use_ray=False)
    table = pq.read_table(tmp_path / "processed_manifest.parquet")
    col_names = set(table.schema.names)
    assert {"id", "status", "split"}.issubset(col_names)
