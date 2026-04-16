# Stage 2 — Pre-processing

## Purpose

Resize and colour-convert raw biometric images in parallel, then persist a
`processed_manifest.parquet` for the Feature Engineering stage.

## Module

`ray_preprocessor.py` — public entry-point: `preprocess_pipeline(records, output_dir, use_ray, img_size, cfg)`

## Execution Modes

| Mode                       | Activated by                                                  | Best for                                                                                                             |
| -------------------------- | ------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| **Local** (no Ray)         | `use_ray=False` or Ray not initialised                        | Unit tests, CI, debugging                                                                                            |
| **Ray per-task**           | `use_ray=True`, `pre_processing.use_ray_data=false` (default) | Small–medium datasets on a single node                                                                               |
| **Ray Data `map_batches`** | `pre_processing.use_ray_data=true`                            | Large-scale / cloud; processes images in configurable batches, streams results without loading full dataset into RAM |

## Transforms Applied

| Modality          | Colour          | Resize                         |
| ----------------- | --------------- | ------------------------------ |
| Iris left / right | Greyscale (`L`) | `image_size` (default 224×224) |
| Fingerprint       | RGB             | `image_size`                   |

Images are saved as lossless PNG inside `output_dir/{modality}/`.

## Output Schema (`processed_manifest.parquet`)

```
id, fingerprint_path, iris_left_path, iris_right_path, split, status
```

`status` is `"processed"` on success, `"error"` on per-sample failure.

## Error Handling

- Per-sample errors are **caught and logged** — the pipeline continues.
- If more than **50%** of samples fail, a `RuntimeError` is raised to abort the run.
- Ray per-task mode performs partial retrieval on `ray.get` failure.
- `ray.data` mode falls back to per-task mode on failure.

## Config Reference (`configs/pre_processing/default.yaml`)

| Key              | Default          | Description                                   |
| ---------------- | ---------------- | --------------------------------------------- |
| `output_dir`     | `data/processed` | Where processed images + manifest are written |
| `image_size`     | `[224, 224]`     | Resize target (width, height)                 |
| `use_ray_data`   | `false`          | Enable `ray.data.map_batches` mode            |
| `map_batch_size` | `256`            | Batch size for `map_batches` mode             |
| `output_storage` | `local`          | `local` or `azure_blob`                       |

## Usage

```python
from src.pre_processing.ray_preprocessor import preprocess_pipeline
meta = preprocess_pipeline(records, output_dir="data/processed", use_ray=True, cfg=cfg.pre_processing)
```

```bash
# Enable Ray Data batched mode
python scripts/train.py pre_processing.use_ray_data=true pre_processing.map_batch_size=512
```
