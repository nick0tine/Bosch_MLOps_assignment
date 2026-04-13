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

## Extension Tasks
1. Implement full train/val loop with dataloaders.
2. Add checkpoint saver + resume.
3. Add metric logging to MLflow/W&B.
4. Add early stopping and lr scheduler.
