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
├── docs/
│   ├── architecture.md          # Mermaid pipeline + Azure + MLflow diagrams
│   ├── RUNBOOK.md               # Technical reference
│   ├── COMPREHENSIVE_GUIDE.md   # Full guide Part 1 (foundations, setup, data)
│   ├── COMPREHENSIVE_GUIDE_PART2.md  # Part 2 (models, training)
│   ├── COMPREHENSIVE_GUIDE_PART3.md  # Part 3 (deployment, CI/CD, interview prep)
│   ├── GUIDE_INDEX.md           # Navigation hub for all guide parts
│   └── DOCUMENTATION_README.md # Docs overview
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
