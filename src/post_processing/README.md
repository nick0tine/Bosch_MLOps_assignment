# Stage 5 — Post-processing

## Purpose

Export the trained model to a portable format (TorchScript or ONNX) and push
it to the configured model registry.

## Module

`exporter.py` — public entry-point: `export_and_register(model, cfg, run_id, model_name)`

## Export Formats

| `post_processing.export_format` | Output file                            | Notes                                             |
| ------------------------------- | -------------------------------------- | ------------------------------------------------- |
| `torchscript` (default)         | `outputs/exports/model.torchscript.pt` | `torch.jit.trace`; loadable without Python source |
| `onnx`                          | `outputs/exports/model.onnx`           | opset 17; dynamic batch axis on all three inputs  |

## Registry Backends

| `training.model_registry` | Behaviour                                                                                                                                                   |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `local` (default)         | Artifact saved to `outputs/exports/` — no network calls                                                                                                     |
| `mlflow`                  | `mlflow.register_model()` from `run_id`, transitions version to **Staging**                                                                                 |
| `azure_ml`                | Registers via Azure ML SDK v2 `MLClient.models.create_or_update()`; requires `AZURE_SUBSCRIPTION_ID`, `AZURE_RESOURCE_GROUP`, `AZURE_ML_WORKSPACE` env vars |

## Retry Behaviour

All registry calls (`_register_mlflow`, `_register_azure_ml`) are wrapped with
exponential-backoff retry. Attempt count is read from `cfg.retry.attempts` (default 3).
If `azure-ai-ml` is not installed, the Azure ML path silently falls back to `local`.

## Config Reference

| Key                             | Default       | Description                 |
| ------------------------------- | ------------- | --------------------------- |
| `post_processing.export_format` | `torchscript` | Export serialisation format |
| `post_processing.storage`       | `local`       | Artifact storage target     |
| `training.model_registry`       | `local`       | Registry backend            |

## Usage

```python
from src.post_processing.exporter import export_and_register
summary = export_and_register(
    model=trainer._last_model,
    cfg=cfg,
    run_id=train_result.run_id,
    model_name="BiometricFusionModel",
)
```

```bash
# ONNX export + MLflow registry push
python scripts/train.py post_processing.export_format=onnx training.model_registry=mlflow

# Azure ML registry
python scripts/train.py training.model_registry=azure_ml
```
