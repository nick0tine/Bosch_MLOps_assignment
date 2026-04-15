# Training Stage

## Purpose
Run reproducible model training using PyTorch modules with Hydra-driven parameters and extensible registry hooks.

## Modules
- `trainer.py`
- model dependency from `src/models/biometric_model.py`

## Current Contract
`BiometricTrainer` accepts config and manages:
- model init
- optimizer/loss setup (scaffold)
- train/eval loop structure (scaffold)
- checkpoint/logging integration points

## Config Source
`configs/training/default.yaml`:
- `epochs`
- `lr`
- `batch_size`
- `optimizer`
- `model_registry`

## Design Notes
- Stage is intentionally isolated from ingestion/preprocess internals.
- Supports future DDP, AMP, gradient accumulation, and scheduler integration.

## Usage

```
python scripts/train.py training.epochs=50
```

**CI**: Tests validate trainer via `test_model.py`.

**Registry**: `model_registry=mlflow|azure_ml`.

## Implemented
- 3-modality forward (iris_left/right, fp)
- MLflow logging
- Checkpoint best_val_acc
- Reproducibility (seeds)

✅ Ready for E2E runs.
