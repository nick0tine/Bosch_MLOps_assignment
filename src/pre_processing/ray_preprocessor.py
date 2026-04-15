"""Ray-based preprocessing pipeline for multimodal biometric images with PyArrow manifest output."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pyarrow as pa
import pyarrow.parquet as pq
import ray


@ray.remote(num_cpus=0.2)
def _process_one(sample: Dict[str, str], output_dir: str, img_size: tuple = (224, 224)) -> Dict[str, str]:
    from PIL import Image

    out_base = Path(output_dir)
    
    # Iris left
    il_raw_path = Path(sample["iris_left_path"])
    il_img = Image.open(il_raw_path).convert("L")
    il_img = il_img.resize(img_size)
    il_save_path = out_base / "iris_left" / il_raw_path.with_suffix('.png').name
    il_save_path.parent.mkdir(parents=True, exist_ok=True)
    il_img.save(il_save_path)
    il_rel_path = str(il_save_path.relative_to(out_base))
    
    # Iris right
    ir_raw_path = Path(sample["iris_right_path"])
    ir_img = Image.open(ir_raw_path).convert("L")
    ir_img = ir_img.resize(img_size)
    ir_save_path = out_base / "iris_right" / ir_raw_path.with_suffix('.png').name
    ir_save_path.parent.mkdir(parents=True, exist_ok=True)
    ir_img.save(ir_save_path)
    ir_rel_path = str(ir_save_path.relative_to(out_base))
    
    # Fingerprint
    fp_raw_path = Path(sample["fingerprint_path"])
    fp_img = Image.open(fp_raw_path).convert("RGB")
    fp_img = fp_img.resize(img_size)
    fp_save_path = out_base / "fingerprint" / fp_raw_path.with_suffix('.png').name
    fp_save_path.parent.mkdir(parents=True, exist_ok=True)
    fp_img.save(fp_save_path)
    fp_rel_path = str(fp_save_path.relative_to(out_base))
    
    return {
        "id": sample["id"],
        "fingerprint_path": fp_rel_path,
        "iris_left_path": il_rel_path,
        "iris_right_path": ir_rel_path,
        "split": sample.get("split", "train"),
        "status": "processed",
    }


def preprocess_pipeline(records: List[Dict], output_dir: str, use_ray: bool = True, img_size=(224, 224)) -> dict:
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
        futures = [_process_one.remote(r, str(out_dir), img_size) for r in records]
        processed = ray.get(futures)
    else:
        processed = [_process_one_local(r, str(out_dir), img_size) for r in records]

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


def _process_one_local(sample: Dict[str, str], output_dir: str, img_size: tuple = (224, 224)) -> Dict[str, str]:
    from PIL import Image

    out_base = Path(output_dir)
    
    # Iris left
    il_raw_path = Path(sample["iris_left_path"])
    il_img = Image.open(il_raw_path).convert("L")
    il_img = il_img.resize(img_size)
    il_save_path = out_base / "iris_left" / il_raw_path.with_suffix('.png').name
    il_save_path.parent.mkdir(parents=True, exist_ok=True)
    il_img.save(il_save_path)
    il_rel_path = str(il_save_path.relative_to(out_base))
    
    # Iris right
    ir_raw_path = Path(sample["iris_right_path"])
    ir_img = Image.open(ir_raw_path).convert("L")
    ir_img = ir_img.resize(img_size)
    ir_save_path = out_base / "iris_right" / ir_raw_path.with_suffix('.png').name
    ir_save_path.parent.mkdir(parents=True, exist_ok=True)
    ir_img.save(ir_save_path)
    ir_rel_path = str(ir_save_path.relative_to(out_base))
    
    # Fingerprint
    fp_raw_path = Path(sample["fingerprint_path"])
    fp_img = Image.open(fp_raw_path).convert("RGB")
    fp_img = fp_img.resize(img_size)
    fp_save_path = out_base / "fingerprint" / fp_raw_path.with_suffix('.png').name
    fp_save_path.parent.mkdir(parents=True, exist_ok=True)
    fp_img.save(fp_save_path)
    fp_rel_path = str(fp_save_path.relative_to(out_base))
    
    return {
        "id": sample["id"],
        "fingerprint_path": fp_rel_path,
        "iris_left_path": il_rel_path,
        "iris_right_path": ir_rel_path,
        "split": sample.get("split", "train"),
        "status": "processed",
    }
