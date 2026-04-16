# Stage 1 — Data Ingestion

## Purpose

Discover, pair, and normalise multimodal biometric samples (iris left/right + fingerprint)
from a local filesystem or Azure Blob / ADLS Gen2 storage into a canonical record list.
Persists an `ingested_manifest.parquet` for downstream traceability.

## Module

`blob_reader.py` — public entry-point: `ingest_data(cfg, retry_cfg)`

## Supported Sources

| `source` value | Backend            | Notes                                                                                                                        |
| -------------- | ------------------ | ---------------------------------------------------------------------------------------------------------------------------- |
| `local`        | Local filesystem   | Default. Pairs by filename stem across `fingerprint/`, `iris_left/`, `iris_right/`. Accepts `.bmp`, `.png`, `.jpg`, `.jpeg`. |
| `azure_blob`   | Azure Blob Storage | Uses `DefaultAzureCredential` (Managed Identity → SP → CLI). Lists blobs under each modality prefix and intersects stems.    |
| `adls`         | Azure ADLS Gen2    | Same code path as `azure_blob` (Blob SDK covers ADLS Gen2 via DFS endpoint).                                                 |

## Record Schema

```python
{
    "id":               "<filename stem, e.g. '001'>",
    "fingerprint_path": "<absolute path or azure://container/fingerprint/001.bmp>",
    "iris_left_path":   "<path>",
    "iris_right_path":  "<path>",
    "split":            "train"   # overridden by metadata.parquet when present
}
```

## Output

`data/processed/ingested_manifest.parquet` — written on every run.

## Config Reference (`configs/data_ingestion/default.yaml`)

| Key                 | Default           | Description                                   |
| ------------------- | ----------------- | --------------------------------------------- |
| `source`            | `local`           | Backend selector                              |
| `local_path`        | `data/raw`        | Root dir for local ingestion                  |
| `max_samples`       | `null`            | Cap total samples (useful during development) |
| `azure.account_url` | KeyVault ref      | Storage account endpoint                      |
| `azure.container`   | `multimodal-data` | Blob container name                           |

## Retry Behaviour

Azure blob listing and manifest writes respect the root `retry` config
(`attempts`, `wait_seconds`, `max_wait_seconds`) via exponential backoff.
Local filesystem operations fail immediately — no retry.

## Metadata Enrichment

If `data/processed/metadata.parquet` exists with columns `id` + `split`,
records are enriched with the correct split assignment before the manifest is written.

## Usage

```python
from src.data_ingestion.blob_reader import ingest_data
records = ingest_data(cfg.data_ingestion, retry_cfg=cfg.retry)
```

```bash
# Override source at CLI
python scripts/train.py data_ingestion.source=azure_blob
python scripts/train.py data_ingestion.max_samples=200
```
