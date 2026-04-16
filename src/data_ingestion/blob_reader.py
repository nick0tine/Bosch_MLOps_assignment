"""
Data ingestion utilities for multimodal biometric datasets.

This module implements stage-1 ingestion for the end-to-end pipeline:
1) Discover paired iris/fingerprint samples from local filesystem or Azure Blob / ADLS paths.
2) Normalize records into a shared schema consumed by downstream stages.
3) Optionally merge split/auxiliary attributes from a PyArrow parquet metadata table.
4) Persist an ingestion manifest parquet for traceability and reproducibility.

Record schema used across stages:
    {
        "id": "<sample_id>",
        "fingerprint_path": "<path-or-uri>",
        "iris_left_path": "<path-or-uri>",
        "iris_right_path": "<path-or-uri>",
        "split": "train|val|test"
    }

Retry behaviour is controlled by the root-level ``retry`` config group and
applies to all Azure network operations (blob listing, manifest writes).
Local filesystem operations do not retry — failures surface immediately.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

from omegaconf import DictConfig, OmegaConf

try:
    from azure.core.exceptions import (AzureError, HttpResponseError,
                                       ServiceRequestError)
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import BlobServiceClient

    HAS_AZURE = True
except ImportError:
    HAS_AZURE = False
    BlobServiceClient = None  # type: ignore[assignment,misc]
    AzureError = Exception  # type: ignore[assignment,misc]

try:
    from tenacity import (before_sleep_log, retry, retry_if_exception_type,
                          stop_after_attempt, wait_exponential)

    HAS_TENACITY = True
except ImportError:  # pragma: no cover
    HAS_TENACITY = False

import pyarrow as pa
import pyarrow.parquet as pq
from src.utils.keyvault_client import keyvault_resolver
from src.utils.logger import log

_MODALITIES = ("fingerprint", "iris_left", "iris_right")


# ---------------------------------------------------------------------------
# Retry helpers
# ---------------------------------------------------------------------------

def _make_retry(attempts: int = 3, wait: int = 2, max_wait: int = 30):
    """Return a tenacity retry decorator, or a no-op decorator when tenacity is unavailable."""
    if HAS_TENACITY:
        return retry(
            retry=retry_if_exception_type((AzureError, OSError, ConnectionError)),
            stop=stop_after_attempt(attempts),
            wait=wait_exponential(multiplier=wait, max=max_wait),
            reraise=True,
            before_sleep=before_sleep_log(log, logging.WARNING),
        )
    # Fallback: plain decorator that just calls through
    def _noop(fn):
        return fn
    return _noop


def _simple_retry(fn, attempts: int, wait_s: float, *args, **kwargs):
    """Inline retry loop used where a decorator cannot be applied dynamically."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < attempts:
                sleep_s = min(wait_s * (2 ** (attempt - 1)), 30)
                log.warning("Attempt %d/%d failed (%s). Retrying in %.1fs…", attempt, attempts, exc, sleep_s)
                time.sleep(sleep_s)
    raise RuntimeError(f"All {attempts} attempts failed") from last_exc


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def ingest_data(cfg: DictConfig, retry_cfg: Optional[DictConfig] = None) -> List[Dict[str, str]]:
    """
    Ingest paired multimodal sample records from the configured source.

    Args:
        cfg:        Hydra/OmegaConf node for the ``data_ingestion`` config group.
        retry_cfg:  Optional root-level ``retry`` config node
                    (``{attempts, wait_seconds, max_wait_seconds}``).
                    When None, defaults to 3 attempts with exponential backoff.

    Returns:
        List[Dict[str, str]] with canonical fields: id, fingerprint_path,
        iris_left_path, iris_right_path, split.

    Raises:
        ValueError:       Unsupported source value.
        RuntimeError:     Azure operations exhausted all retry attempts.
        EnvironmentError: Azure SDK not installed and source is not ``local``.
    """
    source: str = str(cfg.source).lower()
    max_samples: Optional[int] = getattr(cfg, "max_samples", None)

    # Build retry params from config (with safe defaults)
    r_attempts = int(getattr(retry_cfg, "attempts", 3)) if retry_cfg else 3
    r_wait = float(getattr(retry_cfg, "wait_seconds", 2)) if retry_cfg else 2.0
    r_max_wait = float(getattr(retry_cfg, "max_wait_seconds", 30)) if retry_cfg else 30.0

    log.info("Data ingestion | source=%s  max_samples=%s", source, max_samples)

    records: List[Dict[str, str]] = []

    if source == "local":
        records = _ingest_local(cfg.local_path)

    elif source in ("azure_blob", "adls"):
        if not HAS_AZURE:
            raise EnvironmentError(
                "azure-storage-blob / azure-identity not installed. "
                "Install them or set data_ingestion.source=local."
            )
        account_url = (
            keyvault_resolver.resolve_interpolation(cfg.azure.account_url, cfg.azure)
            if keyvault_resolver
            else cfg.azure.account_url
        )
        container = str(cfg.azure.container)
        retry_dec = _make_retry(r_attempts, int(r_wait), int(r_max_wait))
        records = _simple_retry(
            retry_dec(_ingest_blob),
            r_attempts, r_wait,
            account_url, container,
        )
    else:
        raise ValueError(
            f"Unsupported data_ingestion.source={source!r}. "
            "Allowed values: 'local', 'azure_blob', 'adls'."
        )

    records = _merge_with_metadata(records, r_attempts, r_wait)

    if max_samples and len(records) > int(max_samples):
        log.info(
            "Capping samples %d → %d (max_samples=%d)",
            len(records), int(max_samples), int(max_samples),
        )
        records = records[: int(max_samples)]

    log.info("Ingestion complete — %d paired samples", len(records))
    return records


# ---------------------------------------------------------------------------
# Local ingestion
# ---------------------------------------------------------------------------

def _ingest_local(local_path: str) -> List[Dict[str, str]]:
    """
    Discover and pair local multimodal samples by filename stem.

    Expects:
        <local_path>/fingerprint/*.bmp  (or .png / .jpg)
        <local_path>/iris_left/*.bmp
        <local_path>/iris_right/*.bmp

    Returns empty list when directories are absent (non-fatal — allows dry-runs
    and test runs without a real dataset).
    """
    base = Path(local_path)
    fp_dir = base / "fingerprint"
    il_dir = base / "iris_left"
    ir_dir = base / "iris_right"

    missing = [str(d) for d in (fp_dir, il_dir, ir_dir) if not d.exists()]
    if missing:
        log.warning(
            "Missing expected directories under %s: %s — returning 0 samples.",
            base, missing,
        )
        return []

    records: List[Dict[str, str]] = []
    skipped = 0
    for fp_img in sorted(fp_dir.glob("*")):
        if fp_img.suffix.lower() not in {".bmp", ".png", ".jpg", ".jpeg"}:
            continue
        sample_id = fp_img.stem
        # Try same extension first, then common alternatives
        il_img: Optional[Path] = None
        ir_img: Optional[Path] = None
        for ext in (fp_img.suffix, ".bmp", ".png", ".jpg"):
            candidate_il = il_dir / f"{sample_id}{ext}"
            candidate_ir = ir_dir / f"{sample_id}{ext}"
            if candidate_il.exists() and candidate_ir.exists():
                il_img, ir_img = candidate_il, candidate_ir
                break
        if il_img and ir_img:
            records.append(
                {
                    "id": sample_id,
                    "fingerprint_path": str(fp_img),
                    "iris_left_path": str(il_img),
                    "iris_right_path": str(ir_img),
                    "split": "train",
                }
            )
        else:
            skipped += 1
            log.debug("No iris pair found for fingerprint ID=%s — skipping.", sample_id)

    if skipped:
        log.warning("%d fingerprint samples had no matching iris pair and were skipped.", skipped)
    return records


# ---------------------------------------------------------------------------
# Azure Blob ingestion
# ---------------------------------------------------------------------------

def _ingest_blob(account_url: str, container: str) -> List[Dict[str, str]]:
    """
    Discover paired multimodal objects from an Azure Blob Storage container.

    Pairing is done by intersecting filename stems across three modality prefixes.
    No data is downloaded — only blob names are listed.

    Args:
        account_url: Azure storage account URL (https://<account>.blob.core.windows.net).
        container:   Blob container name.

    Notes:
        Uses DefaultAzureCredential (Managed Identity → Service Principal → CLI).
        Decorated by a tenacity retry when the caller wraps it via _make_retry.
    """
    credential = DefaultAzureCredential()
    blob_service = BlobServiceClient(account_url, credential=credential)
    container_client = blob_service.get_container_client(container)

    modality_ids: Dict[str, set] = {m: set() for m in _MODALITIES}

    for modality in _MODALITIES:
        for blob in container_client.list_blobs(name_starts_with=f"{modality}/"):
            stem = Path(blob.name).stem
            modality_ids[modality].add(stem)
        log.debug("Listed %d blobs for modality '%s'", len(modality_ids[modality]), modality)

    paired = sorted(
        modality_ids["fingerprint"]
        .intersection(modality_ids["iris_left"])
        .intersection(modality_ids["iris_right"])
    )
    log.info("Azure Blob: %d paired samples found in container '%s'", len(paired), container)

    return [
        {
            "id": sid,
            "fingerprint_path": f"azure://{container}/fingerprint/{sid}.bmp",
            "iris_left_path": f"azure://{container}/iris_left/{sid}.bmp",
            "iris_right_path": f"azure://{container}/iris_right/{sid}.bmp",
            "split": "train",
        }
        for sid in paired
    ]


# ---------------------------------------------------------------------------
# Metadata merge + manifest persist
# ---------------------------------------------------------------------------

def _merge_with_metadata(
    records: List[Dict[str, str]],
    retry_attempts: int = 3,
    retry_wait: float = 2.0,
) -> List[Dict[str, str]]:
    """
    Enrich ingestion records from an optional metadata parquet and persist the
    merged ingestion manifest.

    Args:
        records:        Records from local / blob discovery.
        retry_attempts: Attempts for the manifest-write step.
        retry_wait:     Base wait (seconds) between write retries.

    Returns:
        Records with ``split`` updated from metadata when available.

    Side Effects:
        Writes ``data/processed/ingested_manifest.parquet``.

    Metadata Contract:
        - Path: ``data/processed/metadata.parquet``
        - Required column: ``id``
        - Optional column: ``split`` (overrides discovery default)
    """
    metadata_path = Path("data/processed/metadata.parquet")
    if not records:
        return records

    if metadata_path.exists():
        try:
            table = pq.read_table(metadata_path)
            meta_by_id: Dict[str, Dict] = {
                str(r.get("id")): r for r in table.to_pylist()
            }
            merged: List[Dict[str, str]] = []
            for rec in records:
                out = dict(rec)
                meta = meta_by_id.get(rec["id"], {})
                if meta.get("split"):
                    out["split"] = str(meta["split"])
                merged.append(out)
            records = merged
            log.debug("Metadata enrichment applied from %s", metadata_path)
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not read metadata parquet (%s) — proceeding without enrichment.", exc)

    # Persist manifest (with retry in case of transient I/O errors)
    manifest_path = Path("data/processed/ingested_manifest.parquet")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    def _write():
        pq.write_table(pa.Table.from_pylist(records), manifest_path)

    _simple_retry(_write, retry_attempts, retry_wait)
    log.info("Ingestion manifest written -> %s", manifest_path)
    return records
