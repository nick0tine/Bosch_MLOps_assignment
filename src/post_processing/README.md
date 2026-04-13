# Post-processing Stage

## Purpose
Finalize model artifacts after training and route them to selected storage/registry backend.

## Config Source
`configs/post_processing/default.yaml`:
- `export_format` (e.g., torchscript)
- `storage` (`local`, `azure_blob`)

## Expected Responsibilities
- Serialize model (TorchScript/ONNX as applicable)
- Capture inference signature/schema
- Push artifacts to local path or cloud target
- Register model metadata in MLflow/Azure ML (planned)

## Design Notes
- Isolated stage avoids mixing model export logic inside trainer.
- Enables environment-dependent export targets via config overrides.

## Extension Tasks
1. Implement exporter module.
2. Add checksum/version tagging.
3. Add cloud upload adapters.
4. Add rollback-safe artifact promotion.
