# Tests Overview (CI-Ready)

This directory contains pytest unit tests validating the core pipeline stages.

**CI**: GitHub Actions runs `pytest tests/ -v --cov=src` on push/PR.

Local: `pytest tests/ -v --cov=src --cov-report=html`

**19/19 tests pass** ✅

## Running Tests

```bash
pytest tests/ -v
```

All tests pass ✅ (19/19).

## Test Coverage by Module

### `test_data_ingestion.py`
Validates `_ingest_local` from `src/data_ingestion/blob_reader.py`:

- **test_ingest_local_empty**: Empty dirs → []
- **test_ingest_local_paired**: Paired BMPs → matching records by stem
- **test_schema**: Records have exact keys (`id`, `fingerprint_path`, `iris_left_path`, `iris_right_path`, `split="train"`)
- **test_no_pair**: Unmatched files ignored
- **test_partial**: Only matched triples produce records
- **test_paths_str**: Paths are str, relative

Tests mock flat `fingerprint/*.bmp`, `iris_left/*.bmp`, `iris_right/*.bmp`.

### `test_preprocessing.py`
Validates `ray_preprocessor.py`:

- **test_process_one_local_output_keys**: Output has all keys + status
- **test_process_one_local_values_preserved**: Inputs preserved
- **test_process_one_local_default_split**: split defaults 'train'
- **test_preprocess_pipeline_local_empty**: Empty input → empty parquet
- **test_preprocess_pipeline_local_multiple**: N input → N rows parquet
- **test_preprocess_pipeline_manifest_schema**: Parquet cols correct

Uses local backend (use_ray=False), validates PyArrow manifest.

### `test_model.py`
Validates `src/models/biometric_model.py` (PyTorch multimodal):

- Output shapes for iris_net, fingerprint_net (MobileNet), fusion
- num_classes param
- return_embeddings=True
- Model factory, checkpoint loading

## Pipeline Validation Flow

```
download_data.py → data/raw/[fingerprint|iris_left|iris_right]/*.bmp
         ↓ ingest_data(local)
test_data_ingestion → records list
         ↓ preprocess_pipeline
test_preprocessing → processed_manifest.parquet
         ↓ trainer
test_model → model checkpoint
```

Tests ensure end-to-end reproducibility post-data alignment.

