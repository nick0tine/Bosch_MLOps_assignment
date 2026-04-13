# Pre-processing Stage

## Purpose
Perform scalable preprocessing for multimodal images using Ray-backed parallel workers.

## Module
- `ray_preprocessor.py`

## Current Contract
### Input
- `input_dir` (string path)
- `output_dir` (string path)
- `use_ray` (bool)

### Output
Dictionary metadata:
```python
{
  "input_dir": "...",
  "output_dir": "...",
  "num_samples": 123,
  "backend": "ray" | "local"
}
```

## Design Notes
- Ray actor/task pattern is prepared for high-throughput processing.
- Current transform path is placeholder for resize/normalize/augment logic.
- Can be extended to modality-specific pipelines.

## Extension Tasks
1. Add PIL/OpenCV transforms.
2. Persist processed outputs (e.g., parquet/index manifest).
3. Add retry/error buckets for corrupted files.
4. Add deterministic seed controls for augment reproducibility.
