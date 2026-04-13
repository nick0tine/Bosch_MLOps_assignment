"""
Data ingestion utilities for multimodal biometric datasets.

This module implements stage-1 ingestion for the end-to-end pipeline:
1) Discover paired iris/fingerprint samples from local filesystem or Azure Blob paths.
2) Normalize records into a shared schema consumed by downstream stages.
3) Optionally merge split/auxiliary attributes from a PyArrow parquet metadata table.
4) Persist an ingestion manifest parquet for traceability and reproducibility.

Record schema used across stages:
    {
        "id": "<sample_id>",
        "iris_path": "<path-or-uri>",
        "fingerprint_path": "<path-or-uri>",
        "split": "train|val|test"
    }
"""

from pathlib import Path
from typing import Dict, List

from omegaconf import DictConfig

try:
    from azure.identity import DefaultAzureCredential
    from azure.storage.blob import BlobServiceClient

    HAS_AZURE = True
except ImportError:
    HAS_AZURE = False
    BlobServiceClient = None

import pyarrow as pa
import pyarrow.parquet as pq

from src.utils.keyvault_client import keyvault_resolver
from src.utils.logger import log


def ingest_data(cfg: DictConfig) -> List[Dict[str, str]]:
    """
    Ingest paired multimodal sample records from configured source.

    Args:
        cfg: Hydra/OmegaConf node for `data_ingestion` config group.
            Expected fields:
                - source: "local" | "azure_blob"
                - local_path: root directory for local ingestion
                - azure.account_url: blob account endpoint (optionally keyvault interpolation)
                - azure.container: blob container name

    Returns:
        List[Dict[str, str]]:
            Standardized records containing:
                - id
                - iris_path
                - fingerprint_path
                - split

    Raises:
        ValueError: If source is unsupported or required backend is unavailable.

    Notes:
        - For local ingestion, image pairing uses filename stem equality between
          `iris/*.jpg` and `fingerprint/*.jpg`.
        - If `data/processed/metadata.parquet` exists, records are enriched via
          `_merge_with_metadata`.
    """
    source = cfg.source
    records: List[Dict[str, str]] = []

    if source == "local":
        records = _ingest_local(cfg.local_path)

    elif source == "azure_blob" and HAS_AZURE:
        account_url = (
            keyvault_resolver.resolve_interpolation(cfg.azure.account_url, cfg.azure)
            if keyvault_resolver
            else cfg.azure.account_url
        )
        records = _ingest_blob(account_url, cfg.azure.container)

    else:
        raise ValueError(f"Unsupported source: {source}")

    records = _merge_with_metadata(records)
    log.info(f"📥 Ingested {len(records)} paired samples")
    return records


def _ingest_local(local_path: str) -> List[Dict[str, str]]:
    """
    Discover and pair local iris/fingerprint samples by filename stem.

    Args:
        local_path: Base directory expected to contain:
            - <local_path>/iris/*.jpg
            - <local_path>/fingerprint/*.jpg

    Returns:
        List of paired records in canonical ingestion schema.
        Returns an empty list when expected directories are missing.
    """
    base = Path(local_path)
    iris_dir = base / "iris"
    fp_dir = base / "fingerprint"

    if not iris_dir.exists() or not fp_dir.exists():
        log.warning(f"Expected dirs missing under {base}. Returning 0 samples.")
        return []

    records: List[Dict[str, str]] = []
    for img in iris_dir.glob("*.jpg"):
        sample_id = img.stem
        fp_img = fp_dir / f"{sample_id}.jpg"
        if fp_img.exists():
            records.append(
                {
                    "id": sample_id,
                    "iris_path": str(img),
                    "fingerprint_path": str(fp_img),
                    "split": "train",
                }
            )
    return records


def _ingest_blob(account_url: str, container: str) -> List[Dict[str, str]]:
    """
    Discover paired iris/fingerprint objects from Azure Blob container.

    Args:
        account_url: Azure storage account URL.
        container: Blob container containing modality prefixes:
            - iris/
            - fingerprint/

    Returns:
        List of paired records represented as Azure-style URIs.

    Notes:
        - Pairing is computed by intersecting blob stem IDs under both prefixes.
        - This function performs listing only; no blob download is performed here.
    """
    credential = DefaultAzureCredential()
    blob_service = BlobServiceClient(account_url, credential=credential)
    container_client = blob_service.get_container_client(container)

    iris_ids = set()
    fp_ids = set()

    for blob in container_client.list_blobs(name_starts_with="iris/"):
        name = Path(blob.name).name
        iris_ids.add(Path(name).stem)

    for blob in container_client.list_blobs(name_starts_with="fingerprint/"):
        name = Path(blob.name).name
        fp_ids.add(Path(name).stem)

    paired = sorted(iris_ids.intersection(fp_ids))
    return [
        {
            "id": sid,
            "iris_path": f"azure://{container}/iris/{sid}.jpg",
            "fingerprint_path": f"azure://{container}/fingerprint/{sid}.jpg",
            "split": "train",
        }
        for sid in paired
    ]


def _merge_with_metadata(records: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Merge ingestion records with optional parquet metadata and persist manifest.

    Args:
        records: Canonical ingestion records produced by local/blob discovery.

    Returns:
        Records enriched with metadata fields when available.
        At minimum, updates `split` when metadata has a non-null split value.

    Side Effects:
        Writes merged ingestion manifest to:
            data/processed/ingested_manifest.parquet

    Metadata Contract:
        - Expected parquet file path: data/processed/metadata.parquet
        - Expected columns: `id` (required for join), `split` (optional), others ignored.
    """
    metadata_path = Path("data/processed/metadata.parquet")
    if not metadata_path.exists() or not records:
        return records

    table = pq.read_table(metadata_path)
    meta_rows = table.to_pylist()
    meta_by_id: Dict[str, Dict] = {str(r.get("id")): r for r in meta_rows}

    merged: List[Dict[str, str]] = []
    for rec in records:
        rec_id = rec["id"]
        meta = meta_by_id.get(rec_id, {})
        out = dict(rec)
        if "split" in meta and meta["split"]:
            out["split"] = str(meta["split"])
        merged.append(out)

    # Persist merged manifest for traceability
    merged_manifest = Path("data/processed/ingested_manifest.parquet")
    merged_manifest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(merged), merged_manifest)

    return merged
