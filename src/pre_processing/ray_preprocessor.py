"""Ray-based preprocessing pipeline for multimodal biometric images with PyArrow manifest output."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pyarrow as pa
import pyarrow.parquet as pq
import ray


@ray.remote
def _process_one(sample: Dict[str, str]) -> Dict[str, str]:
    # Placeholder transform stage. Can be expanded with PIL/OpenCV transforms.
    return {
        "id": sample["id"],
        "fingerprint_path": sample["fingerprint_path"],
        "iris_left_path": sample["iris_left_path"],
        "iris_right_path": sample["iris_right_path"],
        "split": sample.get("split", "train"),
        "status": "processed",
    }


def preprocess_pipeline(records: List[Dict], output_dir: str, use_ray: bool = True) -> dict:
    """
    Preprocess paired multimodal records in parallel and persist PyArrow parquet manifest.
    Args:
        records: list of dicts from ingestion stage
        output_dir: processed output dir
        use_ray: ray/local processing switch
    Returns:
        Run metadata dict.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if use_ray and records:
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True, include_dashboard=False)
        futures = [_process_one.remote(r) for r in records]
        processed = ray.get(futures)
    else:
        processed = [_process_one_local(r) for r in records]

    # Persist parquet manifest for downstream reproducibility.
    manifest_path = out_dir / "processed_manifest.parquet"
    table = pa.Table.from_pylist(processed)
    pq.write_table(table, manifest_path)

    return {
        "output_dir": str(out_dir),
        "num_samples": len(processed),
        "backend": "ray" if use_ray else "local",
        "manifest_path": str(manifest_path),
    }


def _process_one_local(sample: Dict[str, str]) -> Dict[str, str]:
    return {
        "id": sample["id"],
        "fingerprint_path": sample["fingerprint_path"],
        "iris_left_path": sample["iris_left_path"],
        "iris_right_path": sample["iris_right_path"],
        "split": sample.get("split", "train"),
        "status": "processed",
    }
