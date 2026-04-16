# Stage 3 — Feature Engineering

## Purpose

Load the processed Parquet manifest and build `train` / `val` PyTorch DataLoaders
ready for the training stage.

## Module

`fusion.py`

## Dataset Implementations

### `BiometricDataset` (default)

Loads the **full manifest** into a pandas DataFrame at construction time.
Supports random access — compatible with `shuffle=True` DataLoaders.
Best for datasets that fit in RAM.

### `StreamingBiometricDataset`

Iterates over Parquet **row-groups** without loading the full manifest into memory.
No RAM ceiling — suitable for petabyte-scale manifests.
Requires `shuffle=False` (pre-shuffle the Parquet file externally if needed).
Activated via `feature_eng.streaming: true`.

## Transforms

| Modality          | Pipeline                                                                        |
| ----------------- | ------------------------------------------------------------------------------- |
| Iris left / right | `Resize(img_size_iris)` → `Grayscale(1ch)` → `ToTensor` → `Normalize(0.5, 0.5)` |
| Fingerprint       | `Resize(img_size_fp)` → `ToTensor` → `Normalize(ImageNet stats)`                |

## DataLoader Factory

```python
from src.feature_eng.fusion import create_dataloaders
loaders = create_dataloaders(
    manifest_path="data/processed/processed_manifest.parquet",
    batch_size=32,
    num_workers=4,
    streaming=False,   # True = StreamingBiometricDataset
)
# → {"train": DataLoader, "val": DataLoader}
```

## Config Reference

| Key                     | Default | Description                         |
| ----------------------- | ------- | ----------------------------------- |
| `feature_eng.streaming` | `false` | Switch to streaming IterableDataset |
| `training.batch_size`   | `32`    | Passed to DataLoader                |
| `common.num_workers`    | `4`     | DataLoader worker processes         |

## Error Handling

- Rows with `status=error` in the manifest are silently dropped with a warning.
- If the requested `split` has no rows, falls back to using all rows with a warning.
- Per-sample `Image.open` failures in streaming mode are logged and skipped.

## Label Convention

`label = int(id) - 1` (0-indexed class for 45 subjects: labels 0–44).
