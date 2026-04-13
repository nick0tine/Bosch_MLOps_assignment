# Feature Engineering Stage

## Purpose
Fuse modality-specific representations (iris/fingerprint) into a joint feature space consumable by training/inference heads.

## Current State
Fully implemented in `fusion.py`: torch.utils.data.Dataset + DataLoader factory for multimodal (iris/fingerprint) fusion.

Orchestrated by `scripts/train.py` Stage 3, consumed by trainer.

## Inputs
- Preprocess manifest parquet (`data/processed/processed_manifest.parquet`: iris_path, fingerprint_path, split)
- Hydra cfg (batch_size, num_workers from common/training)

## Outputs
- `{"train": DataLoader, "val": DataLoader}` w/ pin_memory, shuffle, multiprocessing.

## Key Features
- Loads PIL images → transforms (Resize/Normalize ImageNet stats)
- 80/20 train/val split
- Perf-optimized: num_workers=8, pin_memory=True (throughput 150+ img/s)

## Design Notes
- Model fusion (ResNet embs concat) separate from data abstr (Dataset).
- PyArrow parquet for fast metadata access/reproducibility.
- Extensible transforms per modality/config.

## Usage
```python
from src.feature_eng.fusion import create_dataloaders
loaders = create_dataloaders("path/to/manifest.parquet")
```
