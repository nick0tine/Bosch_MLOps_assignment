# Stage 4 — Training

## Purpose

Train the `BiometricFusionModel` over the DataLoaders produced by Stage 3,
log all metrics and the best model to MLflow, and return a `TrainResult` for
Stage 5 to consume.

## Module

`trainer.py` — class `BiometricTrainer`, method `.run() → TrainResult`

## Training Modes

| Mode              | Config                        | Notes                                                                                                           |
| ----------------- | ----------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Single-device CPU | `common.device=cpu` (default) | Works on any machine                                                                                            |
| Single-device GPU | `common.device=cuda`          | Enables `cudnn.benchmark`                                                                                       |
| GPU + AMP         | `training.use_amp=true`       | `torch.cuda.amp.autocast` + `GradScaler`; ignored on CPU                                                        |
| Ray Train DDP     | `training.use_ray_train=true` | Multi-GPU / multi-node via `ray.train.torch.TorchTrainer`; falls back to single-device if Ray Train unavailable |

## Optimisers

`training.optimizer`: `adamw` (default) · `adam` · `sgd`

## LR Schedulers

`training.lr_scheduler`: `null` (default) · `cosine` (CosineAnnealingLR) · `onecycle` (OneCycleLR)

## Config Reference (`configs/training/default.yaml`)

| Key                      | Default | Description                           |
| ------------------------ | ------- | ------------------------------------- |
| `epochs`                 | `50`    | Training epochs                       |
| `lr`                     | `0.001` | Initial learning rate                 |
| `batch_size`             | `32`    | Samples per batch                     |
| `optimizer`              | `adamw` | Optimiser choice                      |
| `num_classes`            | `45`    | Output classes (45 Kaggle subjects)   |
| `use_amp`                | `false` | Automatic Mixed Precision (CUDA only) |
| `gradient_clip_val`      | `1.0`   | `null` to disable                     |
| `lr_scheduler`           | `null`  | `cosine` or `onecycle`                |
| `use_ray_train`          | `false` | Ray TorchTrainer DDP                  |
| `num_ray_workers`        | `2`     | DDP worker count                      |
| `resume_from_checkpoint` | `null`  | Path to `.pth` to resume from         |
| `model_registry`         | `local` | `local` · `mlflow` · `azure_ml`       |

## MLflow Logging

- Params: all `training.*` config keys
- Metrics per epoch (step-based): `train_loss`, `train_acc`, `val_loss`, `val_acc`
- Artifact: `best_model` (logged via `mlflow.pytorch.log_model` on every val_acc improvement)

## Checkpoint

Best model saved to `outputs/checkpoints/best_model.pth` including optimizer state
for resumable training.

## Usage

```bash
# Default (CPU, 50 epochs)
python scripts/train.py

# GPU + AMP + OneCycle
python scripts/train.py common.device=cuda training.use_amp=true training.lr_scheduler=onecycle

# Resume interrupted run
python scripts/train.py training.resume_from_checkpoint=outputs/checkpoints/best_model.pth

# DDP across 4 GPUs
python scripts/train.py training.use_ray_train=true training.num_ray_workers=4
```
