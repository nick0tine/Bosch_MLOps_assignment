# Data Ingestion Stage

## Purpose
Load multimodal biometric records (iris + fingerprint) from local filesystem or cloud-style sources (Azure Blob/ADLS design path).

## Module
- `blob_reader.py`

## Current Contract
### Input
Hydra config group: `data_ingestion` (from `configs/data_ingestion/default.yaml`)

### Output
List of records like:
```python
{
  "iris_path": Path(...),
  "fingerprint_path": Path(...),
  "split": "train"
}
```

## Supported Modes
- `source: local`
- `source: azure_blob` (scaffold)

## Key Design Notes
- Local mode expects pairable file naming between `iris/` and `fingerprint/`.
- Azure mode uses SDK scaffold and is ready for production completion.
- PyArrow metadata hook exists for parquet-backed enrichment.

## Extension Tasks
1. Complete Azure pairing logic.
2. Add ADLS Gen2 support path.
3. Implement metadata join from parquet table.
4. Add validation for missing modality pairs.
