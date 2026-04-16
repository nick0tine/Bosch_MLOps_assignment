# Multimodal Biometric Recognition — MLOps Pipeline

Scalable MLOps system for iris + fingerprint biometric classification using PyTorch, Ray, Hydra, and MLflow. Supports local/cloud data sources (Azure Blob/ADLS) with modular stages.

[![CI](https://github.com/user/repo/actions/workflows/ci.yml/badge.svg)](https://github.com/user/repo/actions)
[![CD](https://github.com/user/repo/actions/workflows/cd.yml/badge.svg)](https://github.com/user/repo/actions)

## 🏗️ Architecture Flow

```mermaid
flowchart TD
    A[Dataset Source<br/>Local / Kaggle / Azure Blob/ADLS] --> B[Data Ingestion]
    B --> C[Pre-processing<br/>Ray-parallel transforms]
    C --> D[Feature Engineering<br/>Fusion strategy]
    D --> E[Training<br/>PyTorch + Hydra]
    E --> F[Post-processing<br/>Export + Registry]
    F --> G[Model Storage<br/>Local / MLflow / Cloud]

    H[Hydra Configs] --> B
    H --> C
    H --> D
    H --> E
    H --> F

    I[KeyVault references] --> B
    J[PyArrow metadata layer] --> B
    J --> C
```

## 📁 Repo Structure

```
bosch_mlops_assignment/
├── configs/        # Hydra groups (defaults.yaml composition root)
├── scripts/        # Orchestrators (train.py)
├── src/
│   ├── data_ingestion/     # Stage 1
│   ├── pre_processing/     # Stage 2 Ray
│   ├── feature_eng/        # Stage 3 Dataset
│   ├── models/             # PyTorch multimodal
│   ├── training/           # Stage 4 trainer
│   └── utils/              # logger, keyvault, ray
├── tests/           # 19 pytest
├── docs/RUNBOOK.md  # Technical reference
├── .github/workflows/ # CI/CD
├── Dockerfile
└── requirements.txt
```

## ⚙️ Hydra Config Setup

**Root**: `configs/defaults.yaml` composes stage groups:

```
defaults:
  - data_ingestion: default
  - pre_processing: default
  - training: default
  - _self_  # common.seed, device etc.
```

**CLI Overrides**:

```bash
# Single param
python scripts/train.py training.epochs=50 training.lr=1e-4

# Switch configs
python scripts/train.py ray_cluster=azure data_ingestion.source=azure_blob

# Dry-run validation
python scripts/train.py common.dry_run=true

# Inspect full config
python scripts/train.py --cfg job
```

See `docs/RUNBOOK.md #3` for key ref.

## 🚀 Quick Start (Local)

```bash
# Env
uv venv .venv --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt

# Data
python scripts/download_data.py  # → data/raw/[fp|iris_left|iris_right]/*.bmp

# Pipeline
export PYTHONPATH=.
python scripts/train.py training.epochs=10

# Tests
pytest tests/ -v  # 19/19 ✅
```

## 🐳 Docker & docker-compose

**Build & Run:**

```bash
cp .env.example .env  # Optional vars
docker-compose build
docker-compose up train    # E2E pipeline (MLflow auto)
docker-compose up serve    # FastAPI: http://localhost:8000/docs
docker-compose up          # Full stack: train+serve+mlflow UI:5000
docker-compose down -v     # Cleanup
```

**Docker Run:**

```bash
docker build -t bosch-mlops .
docker run bosch-mlops train epochs=2
docker run bosch-mlops serve  # Port 8000
```

## 🌐 Serving w/ FastAPI

**Local:**

```bash
pip install fastapi uvicorn
uvicorn scripts.serve:app --reload --port 8000
curl -X POST http://localhost:8000/predict -F "images=..."
# Docs: http://localhost:8000/docs
```

**Docker:** `docker-compose up serve`

## ☁️ Features

- **Hydra**: Stage configs + overrides
- **Ray**: Preprocessing scale
- **PyTorch**: MobileNet FP + dual CNN iris fusion (45 classes)
- **MLflow**: Track + stage models
- **CI/CD**: pytest/ruff/cov/Docker push
- **Tests**: Shapes, pairing, manifests
- **Cloud**: KeyVault secrets, Azure Blob/AML
- **NEW Serving**: FastAPI TorchScript inference

## 📊 Data

Flat representatives (first BMP/subject):

```
data/raw/
├── fingerprint/001.bmp
├── iris_left/001.bmp
└── iris_right/001.bmp  # 45 subjects
```

## 🎯 Training

Keras notebook replica:

- FP: MobileNetV2 128×128 RGB
- Iris L/R: CNN 64×64 grayscale
- Concat fusion → classifier

MLflow checkpoints logged.

## 📈 Performance

- Ray: 4× local preprocess
- DataLoader: 150-300 img/s
- Train: 50-100 s/batch=32

## 📚 Docs

- `docs/RUNBOOK.md`: TOC, configs, troubleshooting
- `src/*/README.md`: Stage details
- `tests/README.md`: CI/tests

## 📄 License

MIT

---

## 🚀 Scalability & Robustness Improvements (v2)

This section documents the changes introduced to make the pipeline production-ready and capable of scaling to petabyte-size datasets.

### What Changed

| Area                        | Before                                                   | After                                                                                                                                                                                                                                                                                                                 |
| --------------------------- | -------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Retry / fault tolerance** | None                                                     | `tenacity`-based exponential backoff on all Azure / MLflow / registry calls; inline retry for filesystem writes                                                                                                                                                                                                       |
| **Data ingestion**          | Single-threaded Python directory walk, no limit          | Multi-extension pairing (`.bmp/.png/.jpg`), `max_samples` cap, skip unpaired files gracefully, retry-wrapped blob listing                                                                                                                                                                                             |
| **Pre-processing**          | One `ray.remote` per image → millions of tiny tasks      | **Two modes**: per-task (default) or `ray.data.map_batches` (opt-in via `pre_processing.use_ray_data: true`) — 256-sample batches reduce scheduler overhead by ~100×; partial failure tolerance with error threshold                                                                                                  |
| **Feature engineering**     | Full Parquet manifest loaded into RAM                    | Standard `BiometricDataset` (default) **+** new `StreamingBiometricDataset(IterableDataset)` that reads row-group by row-group — no RAM ceiling; activated via `feature_eng.streaming: true`                                                                                                                          |
| **Training**                | Single-GPU Adam, no AMP, `cudnn.deterministic=True`      | AdamW / Adam / SGD (config-driven), optional AMP (`training.use_amp: true`, CUDA only), `cudnn.benchmark=True` on GPU, gradient clipping, cosine / OneCycle LR scheduler, checkpoint resume, per-epoch step-based MLflow metrics                                                                                      |
| **Distributed training**    | Not supported                                            | Opt-in Ray TorchTrainer DDP via `training.use_ray_train: true` + `num_ray_workers`; falls back to single-device gracefully                                                                                                                                                                                            |
| **Model export**            | No retry on registry push                                | `_with_retry` wrapper around MLflow and Azure ML registry calls; safe fallback to local on import errors                                                                                                                                                                                                              |
| **Pipeline orchestration**  | Stages in one sequential block, any failure crashes all  | Each stage wrapped in `_run_stage()` with configurable retry; Rich summary table printed after completion; Ray gracefully shut down at end                                                                                                                                                                            |
| **Ray cluster**             | No retry on connect, object store hard-fails             | Retry loop for remote/kuberay/azure_ml connection; automatic halved object-store memory retry on local init failure; `shutdown_ray()` added                                                                                                                                                                           |
| **Serving**                 | Hard startup failure if model missing; no batch endpoint | `lifespan` context defers model load — server starts with 503 if model absent; `/predict_batch` endpoint (up to 32 samples); image size cap (10 MB); `BIOMETRIC_MODEL_PATH` env override                                                                                                                              |
| **Configs**                 | Minimal fields                                           | New fields: `retry.*`, `pre_processing.use_ray_data`, `pre_processing.map_batch_size`, `pre_processing.output_storage`, `feature_eng.streaming`, `training.use_amp`, `training.use_ray_train`, `training.lr_scheduler`, `training.gradient_clip_val`, `training.resume_from_checkpoint`, `data_ingestion.max_samples` |

### Default Mode (Local / CPU)

All new capabilities are **off by default**. A plain `python scripts/train.py` still runs entirely on CPU on a single machine, identical to before:

```yaml
# configs/defaults.yaml — key defaults
common:
  device: cpu
pre_processing:
  use_ray_data: false # per-task ray.remote (same as before)
feature_eng:
  streaming: false # in-memory BiometricDataset
training:
  use_amp: false # no AMP (CPU can't benefit)
  use_ray_train: false # single-device training
  lr_scheduler: null # no scheduler
  optimizer: adamw
```

### Activating Cloud / GPU Modes

```bash
# GPU with AMP + OneCycle LR + gradient clipping
python scripts/train.py \
  common.device=cuda \
  training.use_amp=true \
  training.lr_scheduler=onecycle \
  training.gradient_clip_val=1.0

# Ray Data map_batches preprocessing + streaming DataLoader
python scripts/train.py \
  pre_processing.use_ray_data=true \
  pre_processing.map_batch_size=512 \
  feature_eng.streaming=true

# Multi-GPU DDP via Ray Train
python scripts/train.py \
  training.use_ray_train=true \
  training.num_ray_workers=4 \
  common.device=cuda

# Full cloud: Azure Blob + AML registry + Ray cluster
python scripts/train.py \
  ray_cluster=azure \
  data_ingestion.source=azure_blob \
  training.model_registry=azure_ml \
  training.use_amp=true \
  training.use_ray_train=true

# Limit samples during development
python scripts/train.py \
  data_ingestion.max_samples=500

# Resume interrupted training
python scripts/train.py \
  training.resume_from_checkpoint=outputs/checkpoints/best_model.pth
```

### Retry Configuration

All network/Azure operations respect the root `retry` config:

```yaml
# configs/defaults.yaml
retry:
  attempts: 3 # total tries (1 = no retry)
  wait_seconds: 2 # initial backoff
  max_wait_seconds: 30 # max backoff cap
```

Override at runtime: `python scripts/train.py retry.attempts=5 retry.wait_seconds=5`

### Batch Inference API

```bash
# Single prediction (unchanged)
curl -X POST http://localhost:8000/predict \
  -F "iris_left=@left.bmp" \
  -F "iris_right=@right.bmp" \
  -F "fingerprint=@fp.bmp"

# Batch prediction (new)
curl -X POST http://localhost:8000/predict_batch \
  -F "iris_left=@left1.bmp" -F "iris_left=@left2.bmp" \
  -F "iris_right=@right1.bmp" -F "iris_right=@right2.bmp" \
  -F "fingerprint=@fp1.bmp" -F "fingerprint=@fp2.bmp"

# Health probe (reports model load status)
curl http://localhost:8000/health
# → {"status": "healthy", "model_loaded": true, ...}
```

Override model path: `BIOMETRIC_MODEL_PATH=/models/custom.pt uvicorn scripts.serve:app ...`
