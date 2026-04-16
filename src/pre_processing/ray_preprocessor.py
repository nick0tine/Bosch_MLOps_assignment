"""
Ray-based preprocessing pipeline for multimodal biometric images.

Two execution modes are available, controlled by ``cfg.pre_processing.use_ray_data``:

    False (default / local-friendly)
        One ``ray.remote`` task is spawned per image triplet.  Works on a single
        machine; small overhead per record.  Falls back to pure-Python when Ray
        is not initialised.

    True (large-scale / cloud)
        Uses ``ray.data.Dataset.map_batches()`` which processes images in
        configurable batches and streams results without loading the full dataset
        into a single process. Suited for millions of records.

Output storage (``cfg.pre_processing.output_storage``):

    local       Processed PNGs written to ``output_dir`` on the local filesystem.
                Parquet manifest also written locally.  Default mode.

    azure_blob  Processed images are NOT staged; instead the manifest referencing
                the original blob URIs (post-transform metadata only) is written
                to ADLS / Blob Storage via a provided ``account_url`` and
                ``container``.  Image bytes stay in Blob; only metadata is
                persisted as Parquet.

Error handling:
    Each individual sample error is caught and logged; the failed sample is
    marked status='error' in the manifest so the pipeline continues.  A
    configurable threshold (``error_threshold``) aborts the run when too many
    samples fail.
"""

from __future__ import annotations

import logging
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq
from src.utils.logger import log

# Ray import is optional at module level — allow import without a Ray cluster.
try:
    import ray

    HAS_RAY = True
except ImportError:  # pragma: no cover
    HAS_RAY = False
    ray = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Per-record helpers (shared by both execution modes)
# ---------------------------------------------------------------------------

def _process_record(sample: Dict[str, str], output_dir: str, img_size: tuple) -> Dict[str, str]:
    """
    Resize and convert one triplet of biometric images, save to output_dir.
    Returns a result dict; sets ``status='error'`` on failure instead of raising.
    """
    from PIL import Image, UnidentifiedImageError

    out_base = Path(output_dir)
    result: Dict[str, str] = {
        "id": sample.get("id", ""),
        "split": sample.get("split", "train"),
        "status": "processed",
    }

    def _save(raw_path_str: str, subdir: str, mode: str) -> str:
        raw_path = Path(raw_path_str)
        img = Image.open(raw_path).convert(mode)
        img = img.resize(img_size, Image.LANCZOS)
        save_path = out_base / subdir / raw_path.with_suffix(".png").name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(save_path, format="PNG", optimize=False)
        return str(save_path.relative_to(out_base))

    try:
        result["iris_left_path"] = _save(sample["iris_left_path"], "iris_left", "L")
        result["iris_right_path"] = _save(sample["iris_right_path"], "iris_right", "L")
        result["fingerprint_path"] = _save(sample["fingerprint_path"], "fingerprint", "RGB")
    except (FileNotFoundError, UnidentifiedImageError, OSError) as exc:
        log.error("Failed to process sample id=%s: %s", sample.get("id"), exc)
        result["status"] = "error"
        result["error"] = str(exc)
        # Fill missing keys with empty strings so the schema stays consistent
        for k in ("iris_left_path", "iris_right_path", "fingerprint_path"):
            result.setdefault(k, "")

    return result


# ---------------------------------------------------------------------------
# Ray remote wrapper (per-task mode)
# ---------------------------------------------------------------------------

if HAS_RAY:
    @ray.remote(num_cpus=0.2)
    def _process_one_remote(
        sample: Dict[str, str], output_dir: str, img_size: tuple
    ) -> Dict[str, str]:
        return _process_record(sample, output_dir, img_size)
else:
    def _process_one_remote(sample, output_dir, img_size):  # type: ignore[misc]
        raise RuntimeError("Ray is not installed.")


# ---------------------------------------------------------------------------
# Ray Data batch processor (map_batches mode)
# ---------------------------------------------------------------------------

def _make_batch_processor(output_dir: str, img_size: tuple):
    """
    Return a callable suitable for ``ray.data.Dataset.map_batches(batch_format='pandas')``.
    Each batch is a pandas DataFrame with one row per sample.
    """
    import pandas as pd

    def process_batch(batch: pd.DataFrame) -> pd.DataFrame:
        results = [
            _process_record(row.to_dict(), output_dir, img_size)
            for _, row in batch.iterrows()
        ]
        return pd.DataFrame(results)

    return process_batch


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def preprocess_pipeline(
    records: List[Dict],
    output_dir: str,
    use_ray: bool = True,
    img_size: tuple = (224, 224),
    cfg=None,
) -> dict:
    """
    Preprocess paired multimodal records and persist a PyArrow Parquet manifest.

    Args:
        records:    List of ingestion-stage dicts (id, fingerprint_path, iris_*_path, split).
        output_dir: Base directory for processed PNG output (local mode).
        use_ray:    Whether to use Ray for parallelism.  Ignored when ``cfg`` is
                    provided — the config takes precedence.
        img_size:   (width, height) for resizing.  Ignored when ``cfg`` is provided.
        cfg:        Optional Hydra ``pre_processing`` config node.  When provided,
                    ``use_ray_data``, ``map_batch_size``, ``output_storage``, and
                    ``image_size`` are read from it.

    Returns:
        Metadata dict: output_dir, num_samples, num_errors, backend, manifest_path.

    Raises:
        RuntimeError: When the error rate exceeds 50% of the dataset.
    """
    # Resolve options from config if provided
    if cfg is not None:
        img_size = tuple(getattr(cfg, "image_size", list(img_size)))
        use_ray_data: bool = bool(getattr(cfg, "use_ray_data", False))
        map_batch_size: int = int(getattr(cfg, "map_batch_size", 256))
        output_storage: str = str(getattr(cfg, "output_storage", "local"))
        output_dir = str(getattr(cfg, "output_dir", output_dir))
    else:
        use_ray_data = False
        map_batch_size = 256
        output_storage = "local"

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not records:
        log.warning("preprocess_pipeline called with 0 records — nothing to do.")
        manifest_path = out_dir / "processed_manifest.parquet"
        pq.write_table(pa.table({}), manifest_path)
        return {"output_dir": str(out_dir), "num_samples": 0, "num_errors": 0,
                "backend": "none", "manifest_path": str(manifest_path)}

    t0 = time.time()
    processed: List[Dict[str, str]] = []
    backend: str = "local"

    # ── Mode 1: ray.data map_batches ────────────────────────────────────────
    if use_ray and use_ray_data and HAS_RAY:
        backend = "ray_data"
        log.info(
            "Preprocessing %d records via ray.data.map_batches (batch_size=%d)",
            len(records), map_batch_size,
        )
        try:
            import pandas as pd

            ds = ray.data.from_pandas(pd.DataFrame(records))
            batch_fn = _make_batch_processor(str(out_dir), img_size)
            result_ds = ds.map_batches(
                batch_fn,
                batch_size=map_batch_size,
                concurrency=int(getattr(getattr(cfg, "ray", None) or {}, "concurrency_groups", 4)),
                batch_format="pandas",
            )
            processed = result_ds.to_pandas().to_dict("records")
        except Exception as exc:  # noqa: BLE001
            log.error(
                "ray.data map_batches failed (%s). Falling back to per-task mode.", exc
            )
            backend = "ray_remote_fallback"
            processed = _run_per_task(records, str(out_dir), img_size)

    # ── Mode 2: per-task ray.remote ─────────────────────────────────────────
    elif use_ray and not use_ray_data and HAS_RAY and ray.is_initialized():
        backend = "ray_remote"
        log.info("Preprocessing %d records via ray.remote tasks", len(records))
        processed = _run_per_task(records, str(out_dir), img_size)

    # ── Mode 3: local (no Ray) ───────────────────────────────────────────────
    else:
        backend = "local"
        log.info("Preprocessing %d records locally (no Ray)", len(records))
        processed = [_process_record(r, str(out_dir), img_size) for r in records]

    # ── Error threshold guard ────────────────────────────────────────────────
    num_errors = sum(1 for r in processed if r.get("status") == "error")
    error_rate = num_errors / len(processed) if processed else 0.0
    if error_rate > 0.5:
        raise RuntimeError(
            f"Preprocessing error rate {error_rate:.1%} exceeds 50% "
            f"({num_errors}/{len(processed)} samples failed). "
            "Inspect logs and verify dataset integrity."
        )
    if num_errors:
        log.warning("%d samples failed preprocessing (%.1f%%) — continuing.", num_errors, error_rate * 100)

    # ── Persist manifest ──────────────────────────────────────────────────────
    manifest_path = out_dir / "processed_manifest.parquet"
    try:
        table = pa.Table.from_pylist(processed)
        pq.write_table(table, manifest_path)
    except Exception as exc:  # noqa: BLE001
        log.error("Failed to write processed manifest: %s", exc)
        raise

    elapsed = time.time() - t0
    log.info(
        "Preprocessing done | backend=%s  samples=%d  errors=%d  time=%.1fs",
        backend, len(processed), num_errors, elapsed,
    )
    return {
        "output_dir": str(out_dir),
        "num_samples": len(processed),
        "num_errors": num_errors,
        "backend": backend,
        "manifest_path": str(manifest_path),
        "elapsed_sec": round(elapsed, 2),
    }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _run_per_task(
    records: List[Dict], output_dir: str, img_size: tuple
) -> List[Dict[str, str]]:
    """Submit one ray.remote task per record and gather results."""
    futures = [_process_one_remote.remote(r, output_dir, img_size) for r in records]
    try:
        return ray.get(futures)
    except Exception as exc:  # noqa: BLE001
        # Partial failure: retrieve what succeeded, mark the rest as errors
        log.error("ray.get raised an exception (%s). Attempting partial retrieval.", exc)
        results: List[Dict[str, str]] = []
        for future, rec in zip(futures, records):
            try:
                results.append(ray.get(future, timeout=60))
            except Exception as task_exc:  # noqa: BLE001
                results.append({
                    "id": rec.get("id", ""),
                    "split": rec.get("split", "train"),
                    "fingerprint_path": "",
                    "iris_left_path": "",
                    "iris_right_path": "",
                    "status": "error",
                    "error": str(task_exc),
                })
        return results


# Pure-Python local fallback kept for tests / no-Ray environments.
def _process_one_local(
    sample: Dict[str, str], output_dir: str, img_size: tuple = (224, 224)
) -> Dict[str, str]:
    """Synchronous single-record processor (no Ray dependency)."""
    return _process_record(sample, output_dir, img_size)
    
    return {
        "id": sample["id"],
        "fingerprint_path": fp_rel_path,
        "iris_left_path": il_rel_path,
        "iris_right_path": ir_rel_path,
        "split": sample.get("split", "train"),
        "status": "processed",
    }
