# Multimodal Biometric MLOps — Complete Guide

## Part 1: Foundations, Setup & Technology Stack

> **Reading level:** Zero assumed prior knowledge. Start here if you are new to ML, MLOps, or the project.

---

## Table of Contents — Part 1

1. [What Is This Project?](#1-what-is-this-project)
2. [What Is MLOps?](#2-what-is-mlops)
3. [How the Pipeline Fits Together](#3-how-the-pipeline-fits-together)
4. [Repository Layout](#4-repository-layout)
5. [Prerequisites & Background Knowledge](#5-prerequisites--background-knowledge)
6. [Environment Setup](#6-environment-setup)
7. [Dependency Deep-Dive](#7-dependency-deep-dive)
8. [Hydra Configuration System](#8-hydra-configuration-system)

---

## 1. What Is This Project?

### 1.1 The Business Problem

Proving someone's identity electronically is hard. Passwords get stolen. Cards get cloned. This project builds a **biometric identity classifier**: given images of a person's fingerprint and both irises, predict **which of 45 known subjects** the person is.

Using **three modalities** (fingerprint + left iris + right iris) at once makes the system more accurate and harder to spoof than single-modality approaches.

### 1.2 Why 45 Classes?

The dataset contains **45 unique subjects**, one sample each — a representative "flat" dataset used in academic benchmarks. In a real deployment the same architecture scales to thousands of registered subjects.

### 1.3 Why "MLOps"?

A Jupyter notebook can train a model. An MLOps project can:

| Concern              | Notebook       | This project                           |
| -------------------- | -------------- | -------------------------------------- |
| Reproduce results    | Manual         | Automated via seeds + Hydra logging    |
| Scale to larger data | Hard           | Ray parallel preprocessing + streaming |
| Track experiments    | Manual         | MLflow automatic logging               |
| Deploy model         | Export by hand | Docker + FastAPI serve endpoint        |
| Test on every commit | No             | GitHub Actions CI                      |
| Switch cloud ↔ local | Edit code      | Change one config flag                 |

---

## 2. What Is MLOps?

**MLOps = ML + DevOps.** It applies software-engineering discipline (version control, testing, CI/CD, automation) to machine-learning workflows.

```mermaid
graph LR
    subgraph Traditional["Without MLOps"]
        A1[Notebook] -->|manual| B1[Model file]
        B1 -->|manual copy| C1[Production server]
    end

    subgraph MLOps["With MLOps (this project)"]
        A2[Versioned Code] -->|CI tests every push| B2[Tested Image]
        B2 -->|CD on tag| C2[Registry / Endpoint]
        D2[MLflow] -.->|tracks every experiment| A2
        E2[Hydra Config] -.->|drives all parameters| A2
    end

    style Traditional fill:#f8d7da
    style MLOps fill:#d4edda
```

**Core pillars in this project:**

1. **Reproducibility** — `torch.manual_seed`, locked `requirements.txt`, Hydra-yaml logged per run
2. **Scalability** — Ray parallel preprocessing; optional Ray Train DDP; streaming Dataset
3. **Observability** — MLflow metrics/params/artifacts; Rich console progress; structured logging
4. **Automation** — CI (lint + test on every push) + CD (Docker build + push on version tag)
5. **Portability** — Same Python/config code runs on a laptop, Docker container, or Azure ML GPU cluster

---

## 3. How the Pipeline Fits Together

```mermaid
flowchart TD
    DS1[("Local filesystem\ndata/raw/")]
    DS2[("Azure Blob / ADLS Gen2")]

    subgraph PIPELINE["scripts/train.py — Orchestrator"]
        direction TB
        S1["Stage 1 · Data Ingestion\nblob_reader.py\n━━━━━━━━━━━━\n• Discover & pair iris↔fingerprint\n• KeyVault secret resolution\n• Retry on Azure errors\n• Emit ingested_manifest.parquet"]
        S2["Stage 2 · Pre-processing\nray_preprocessor.py\n━━━━━━━━━━━━\n• Ray per-task OR ray.data map_batches\n• Resize, convert, save PNG\n• Error isolation per sample\n• Emit processed_manifest.parquet"]
        S3["Stage 3 · Feature Engineering\nfusion.py\n━━━━━━━━━━━━\n• BiometricDataset (in-memory)\n• StreamingBiometricDataset (row-groups)\n• Train/Val DataLoaders"]
        S4["Stage 4 · Training\ntrainer.py\n━━━━━━━━━━━━\n• AMP, gradient clip, LR scheduler\n• Resume from checkpoint\n• Single-device OR Ray Train DDP\n• MLflow metric/model logging"]
        S5["Stage 5 · Post-processing\nexporter.py\n━━━━━━━━━━━━\n• TorchScript / ONNX export\n• Registry: local | MLflow | Azure ML"]
        S1 --> S2 --> S3 --> S4 --> S5
    end

    DS1 & DS2 --> S1

    HC{"Hydra\nconfigs/defaults.yaml\n+ stage groups\n+ CLI overrides"}
    HC --> S1 & S2 & S3 & S4 & S5

    MLF[("MLflow Server\nparams · metrics · artifacts")]
    S4 -->|log_params, log_metrics, log_model| MLF

    REG["Model Registry\nlocal · MLflow · Azure ML"]
    S5 --> REG

    SRV["FastAPI serve\nscripts/serve.py\n/health · /predict · /predict_batch"]
    REG --> SRV

    CI["CI (ci.yml)\nruff · pytest · dry-run"]
    CD["CD (cd.yml)\nDocker build + push ghcr.io"]
    CI & CD -.->|gate PRs / publish releases| PIPELINE
```

**Every stage is independently retried.** The orchestrator (`scripts/train.py`) wraps each stage in `_run_stage(name, fn, attempts, wait_s)` — if a stage fails transiently it retries with exponential backoff before aborting.

---

## 4. Repository Layout

```
Bosch_MLOps_assignment/
│
├── configs/                    # Hydra YAML configuration (all parameters live here)
│   ├── defaults.yaml           # Root — composes all stage groups
│   ├── data_ingestion/default.yaml
│   ├── pre_processing/default.yaml
│   ├── feature_eng/default.yaml
│   ├── training/default.yaml
│   ├── post_processing/default.yaml
│   └── ray_cluster/
│       ├── local.yaml          # ray.init() on current machine
│       └── azure.yaml          # Ray inside Azure ML job (RAY_ADDRESS injected)
│
├── scripts/
│   ├── train.py                # E2E pipeline orchestrator (Hydra entry-point)
│   ├── serve.py                # FastAPI inference server (TorchScript model)
│   ├── download_data.py        # Kaggle dataset download helper
│   └── mlflow_ui.bat           # Windows convenience launcher for MLflow UI
│
├── src/
│   ├── __init__.py
│   ├── data_ingestion/
│   │   └── blob_reader.py      # Stage 1: local + Azure Blob/ADLS discovery & pairing
│   ├── pre_processing/
│   │   ├── ray_preprocessor.py # Stage 2: Ray parallel image transforms
│   │   └── _process_one_local.py  # Fallback single-process helper
│   ├── feature_eng/
│   │   └── fusion.py           # Stage 3: BiometricDataset + StreamingBiometricDataset
│   ├── models/
│   │   └── biometric_model.py  # IrisCNN, FingerprintNet, BiometricFusionModel
│   ├── training/
│   │   └── trainer.py          # Stage 4: AMP, grad clip, LR sched, Ray DDP
│   ├── post_processing/
│   │   └── exporter.py         # Stage 5: TorchScript/ONNX export + registry
│   └── utils/
│       ├── logger.py           # Rich + file logger
│       ├── hydra_config.py     # Config helper
│       ├── keyvault_client.py  # Azure KeyVault secret resolver
│       └── ray_cluster.py      # Ray init (local/remote/azure_ml/kuberay)
│                               # + shutdown_ray helper (NEW)
│
├── tests/
│   ├── conftest.py             # Shared fixtures
│   ├── test_model.py           # Shape contracts for all model components
│   ├── test_data_ingestion.py  # Local ingestion unit tests
│   └── test_preprocessing.py  # Per-record processing unit tests
│
├── infra/
│   └── azure/
│       └── aml_ray_job.yaml    # Azure ML job submission YAML (IaC)
│
├── docs/                       # ← You are here
│   ├── GUIDE_PART1_Foundations.md       # This file
│   ├── GUIDE_PART2_DataPipeline.md      # Stages 1-3 deep-dive
│   ├── GUIDE_PART3_ModelsTrainingServing.md  # Stages 4-5 + FastAPI
│   ├── GUIDE_PART4_Operations.md        # CI/CD, Azure, tests, best practices
│   ├── GUIDE_INDEX.md                   # Navigation hub
│   ├── architecture.md                  # Mermaid architecture diagrams
│   └── RUNBOOK.md                       # On-call / production reference
│
├── Dockerfile                  # Multi-stage builder + slim runtime
├── docker-compose.yml          # train / serve / mlflow services
├── entrypoint.sh               # Docker CMD dispatcher (train | serve | shell)
├── pyproject.toml              # Ruff lint config + project metadata
├── requirements.txt            # Pinned Python dependencies
├── .env.example               # Template for local secret overrides
├── .gitignore
└── .github/
    └── workflows/
        ├── ci.yml              # Continuous Integration (every push/PR)
        └── cd.yml              # Continuous Deployment (version tags)
```

---

## 5. Prerequisites & Background Knowledge

### 5.1 Python Fundamentals

You need to be comfortable with:

```python
# Functions and classes
class MyClass:
    def __init__(self, value):
        self.value = value

# Context managers
with open("file.txt") as f:
    data = f.read()

# List comprehensions
squares = [x**2 for x in range(10)]

# Pathlib for file paths (preferred over string concatenation)
from pathlib import Path
path = Path("data/raw") / "fingerprint" / "001.bmp"
```

**Learning resources:** [Python Official Tutorial](https://docs.python.org/3/tutorial/)

### 5.2 Machine Learning Basics

**The core idea — supervised classification:**

```
Input:  3 images (fingerprint, iris_left, iris_right)
Output: An integer 0-44 (which of 45 subjects?)
```

**Training in one paragraph:**  
Start with a model whose weights are random. Feed an image through it to get a wrong prediction. Calculate the _loss_ (how wrong). Use _backpropagation_ to compute which weights caused the error, then nudge each weight in the direction that reduces the loss (_optimizer step_). Repeat for millions of batches until the model's predictions become correct.

**Key terms:**

| Term               | Plain English                                             |
| ------------------ | --------------------------------------------------------- |
| Epoch              | One complete pass through all training data               |
| Batch              | A small group of samples processed together               |
| Loss               | Number measuring how wrong the model is — lower is better |
| Learning rate (lr) | How large a step to take per optimizer update             |
| Accuracy           | What fraction of predictions are correct                  |
| Overfitting        | Model memorises training data but fails on unseen data    |
| Validation set     | Held-out data used to detect overfitting                  |

**Learning resources:**

- [3Blue1Brown Neural Networks series](https://www.youtube.com/watch?v=aircAruvnKk)
- [Fast.ai Practical Deep Learning](https://course.fast.ai/)

### 5.3 PyTorch Basics

```python
import torch
import torch.nn as nn

# Tensor: the fundamental unit (GPU-capable ndarray)
x = torch.randn(8, 3, 224, 224)   # [batch=8, channels=3, height=224, width=224]

# Model: subclass nn.Module, implement forward()
class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 2)

    def forward(self, x):
        return self.fc(x)

model = TinyNet()
out = model(torch.randn(4, 10))   # shape: [4, 2]
```

**Learning resource:** [PyTorch 60-Minute Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)

### 5.4 Git Basics

```bash
git clone <url>         # Download repository
git status              # See what changed
git add .               # Stage all changes
git commit -m "msg"     # Save checkpoint locally
git push origin main    # Upload to GitHub
git pull                # Download upstream changes
```

---

## 6. Environment Setup

### 6.1 Requirements

| Item   | Minimum             | Recommended                       |
| ------ | ------------------- | --------------------------------- |
| Python | 3.10                | 3.11                              |
| RAM    | 8 GB                | 16 GB                             |
| GPU    | none                | CUDA-capable (RTX 30xx or better) |
| Disk   | 10 GB               | 20 GB                             |
| OS     | Windows/Linux/macOS | Ubuntu 22.04                      |

### 6.2 Step-by-Step

**Step 1 — Clone:**

```bash
git clone <repo-url>
cd Bosch_MLOps_assignment
```

**Step 2 — Create virtual environment:**

Option A — Standard `venv`:

```bash
python -m venv .venv
source .venv/bin/activate    # Linux / macOS
.venv\Scripts\Activate.ps1   # Windows PowerShell
```

Option B — `uv` (10× faster installs):

```bash
pip install uv
uv venv .venv --python 3.11
source .venv/bin/activate
```

**Step 3 — Install dependencies:**

```bash
pip install -r requirements.txt
# or: uv pip install -r requirements.txt
```

**Step 4 — Set PYTHONPATH** (so `import src.*` resolves correctly):

```bash
export PYTHONPATH=.            # Linux / macOS
$env:PYTHONPATH = '.'         # Windows PowerShell
```

**Step 5 — Smoke-test:**

```bash
# Validate config without running the pipeline
python scripts/train.py common.dry_run=true

# Run the full test suite
pytest tests/ -v
```

**Step 6 — Download sample data:**

```bash
python scripts/download_data.py
# Creates: data/raw/fingerprint/*.bmp, iris_left/*.bmp, iris_right/*.bmp
```

### 6.3 GPU Setup (Optional)

```bash
# Install CUDA-enabled PyTorch (adjust CUDA version to match your driver)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Run training on GPU + Automatic Mixed Precision
python scripts/train.py common.device=cuda training.use_amp=true training.epochs=50
```

### 6.4 Environment Variables

Copy `.env.example` to `.env` and fill in only what you need:

```env
# Required only for Azure Blob source
AZURE_STORAGE_CONNECTION_STRING=...

# Required only for Azure ML registry
AZURE_SUBSCRIPTION_ID=...
AZURE_RESOURCE_GROUP=...
AZURE_ML_WORKSPACE=...

# Required only for KeyVault secret injection
KEYVAULT_URL=https://my-vault.vault.azure.net/

# Point MLflow at a remote server (leave empty for local mlruns/)
MLFLOW_TRACKING_URI=http://mlflow-server:5000

# Override model path for inference server
BIOMETRIC_MODEL_PATH=outputs/exports/model.torchscript.pt
```

---

## 7. Dependency Deep-Dive

Understanding _why_ each package is in `requirements.txt` is an interview favourite.

| Package                       | Role in this project                               | Why chosen over alternatives                                             |
| ----------------------------- | -------------------------------------------------- | ------------------------------------------------------------------------ |
| `torch ≥ 2.0`                 | Model definition, training loop, export            | Best ecosystem for custom architectures; dynamic graphs ease debugging   |
| `torchvision ≥ 0.15`          | MobileNetV2 pretrained weights; transforms         | Official PyTorch vision library                                          |
| `hydra-core ≥ 1.3`            | All configuration management                       | Eliminates argparse boilerplate; composable YAML; CLI override syntax    |
| `ray[data] ≥ 2.10`            | Parallel preprocessing; optional DDP via Ray Train | Scales from laptop to multi-node with zero code changes                  |
| `pyarrow ≥ 14`                | Parquet manifest I/O                               | Columnar, typed, compressed; 10-100× faster than CSV for structured data |
| `mlflow ≥ 2.9`                | Experiment tracking + model registry               | Open-source; Azure ML native integration; broad ecosystem                |
| `azure-storage-blob`          | Azure Blob / ADLS data read                        | Official Microsoft SDK                                                   |
| `azure-identity`              | Managed Identity / Service Principal auth          | No hardcoded credentials; tries CLI/env/managed-identity transparently   |
| `azure-keyvault-secrets`      | Secret resolution at runtime                       | OWASP vault pattern — secrets never enter the codebase                   |
| `azure-ai-ml ≥ 1.14`          | Azure ML SDK v2 model registry                     | Required when `model_registry: azure_ml`                                 |
| `omegaconf ≥ 2.3`             | Structured config typing                           | Bundled with Hydra; DictConfig type checking                             |
| `tenacity`                    | Retry with exponential backoff                     | Cleaner than hand-rolled loops; used in blob_reader.py                   |
| `rich ≥ 13.7`                 | Pretty console, rule separators, tables            | train.py stage banners and summary table                                 |
| `scikit-learn ≥ 1.3`          | `accuracy_score` in trainer                        | Avoid re-implementing a standard metric                                  |
| `pillow ≥ 10`                 | Image open / convert / resize                      | PIL is the standard Python image I/O library                             |
| `fastapi ≥ 0.104`             | REST inference server                              | Async, auto-generates OpenAPI docs                                       |
| `uvicorn[standard]`           | ASGI server for FastAPI                            | Production-grade async server                                            |
| `pydantic`                    | Request/response model validation                  | Native to FastAPI; catches bad inputs at boundary                        |
| `accelerate ≥ 0.24`           | Mixed-precision + multi-GPU helpers                | Listed for optional DDP extension                                        |
| `wandb ≥ 0.16`                | Optional W&B tracker                               | Listed; not wired in current code                                        |
| `pytest ≥ 7.4` + `pytest-cov` | Test runner + coverage                             | Standard; CI uses `--cov=src`                                            |
| `ruff`                        | Lint + format                                      | Orders of magnitude faster than flake8+isort+black combined              |

---

## 8. Hydra Configuration System

### 8.1 Why Hydra?

**Problem:** ML experiments live and die by hyperparameter choices. Without a config system, parameters are scattered across scripts or buried in argparse boilerplate.

**Hydra solution:**

- All settings live in YAML files
- Compose configs from multiple files
- Override any key from the CLI without editing files
- The full resolved config is printed and logged per run (reproducibility)

### 8.2 How Config Composition Works

```
configs/defaults.yaml          ← root (loaded first)
  └── defaults list:
      data_ingestion: default  → loads configs/data_ingestion/default.yaml
      pre_processing: default  → loads configs/pre_processing/default.yaml
      feature_eng: default     → loads configs/feature_eng/default.yaml
      training: default        → loads configs/training/default.yaml
      post_processing: default → loads configs/post_processing/default.yaml
      ray_cluster: local       → loads configs/ray_cluster/local.yaml
      _self_                   → merges keys written directly in defaults.yaml last
```

The `_self_` at the bottom means: "keys defined directly in `defaults.yaml` (like `common:`, `mlflow:`, `retry:`) take precedence over anything in the stage group files."

### 8.3 Full Config Key Reference

> **`defaults.yaml` root-level sections (always loaded):**

| Key                      | Default                     | Meaning                                                            |
| ------------------------ | --------------------------- | ------------------------------------------------------------------ |
| `common.seed`            | `42`                        | `torch.manual_seed` + `cuda.manual_seed_all`                       |
| `common.device`          | `cpu`                       | Training device: `cpu`, `cuda`, `cuda:0`, etc.                     |
| `common.dry_run`         | `false`                     | If `true`, print resolved config then exit — no data/model ops     |
| `common.num_workers`     | `4`                         | DataLoader parallel loading processes (keep ≤ 4 on laptops)        |
| `retry.attempts`         | `3`                         | Total tries for each stage (1 = no retry)                          |
| `retry.wait_seconds`     | `2`                         | Initial backoff delay; doubles each attempt                        |
| `retry.max_wait_seconds` | `30`                        | Cap for exponential backoff                                        |
| `mlflow.experiment_name` | `biometric_fusion_pipeline` | Name in MLflow UI                                                  |
| `mlflow.tracking_uri`    | `''`                        | Empty = use local `mlruns/` dir; set to remote URL for team server |
| `mlflow.artifact_root`   | azure blob URI              | Override where MLflow stores large artifacts                       |

> **`data_ingestion` section:**

| Key                 | Default                           | Meaning                                                       |
| ------------------- | --------------------------------- | ------------------------------------------------------------- |
| `source`            | `local`                           | `local` \| `azure_blob` \| `adls`                             |
| `local_path`        | `data/raw`                        | Root for local BMP files                                      |
| `max_samples`       | `null`                            | Integer cap on samples loaded (useful for fast dev iteration) |
| `azure.account_url` | `${keyvault:storage_account_url}` | Storage account URL (can be KeyVault ref)                     |
| `azure.container`   | `multimodal-data`                 | Blob container name                                           |

> **`pre_processing` section:**

| Key              | Default          | Meaning                                                                 |
| ---------------- | ---------------- | ----------------------------------------------------------------------- |
| `output_dir`     | `data/processed` | Where processed PNGs + manifest go                                      |
| `image_size`     | `[224, 224]`     | Resize target for all images                                            |
| `use_ray_data`   | `false`          | `false` = one `ray.remote` per triplet; `true` = `ray.data.map_batches` |
| `map_batch_size` | `256`            | Rows per batch in `map_batches` mode                                    |
| `output_storage` | `local`          | `local` \| `azure_blob` (azure writes manifest to ADLS)                 |

> **`feature_eng` section:**

| Key         | Default  | Meaning                                                              |
| ----------- | -------- | -------------------------------------------------------------------- |
| `fusion`    | `concat` | Feature fusion strategy (`attention` not yet implemented)            |
| `dropout`   | `0.5`    | Dropout rate in the fusion classifier                                |
| `streaming` | `false`  | `false` = full manifest in RAM; `true` = row-group `IterableDataset` |

> **`training` section:**

| Key                      | Default | Meaning                                                    |
| ------------------------ | ------- | ---------------------------------------------------------- |
| `epochs`                 | `50`    | Total training epochs                                      |
| `lr`                     | `0.001` | Initial learning rate                                      |
| `batch_size`             | `32`    | Samples per mini-batch                                     |
| `optimizer`              | `adamw` | `adam` \| `adamw` \| `sgd`                                 |
| `num_classes`            | `45`    | Output classes (subjects)                                  |
| `model_registry`         | `local` | `local` \| `mlflow` \| `azure_ml`                          |
| `use_amp`                | `false` | Automatic Mixed Precision — enable only with `device=cuda` |
| `gradient_clip_val`      | `1.0`   | Max gradient norm clip (`null` = disabled)                 |
| `lr_scheduler`           | `null`  | `null` \| `cosine` \| `onecycle`                           |
| `use_ray_train`          | `false` | Wrap in Ray TorchTrainer for DDP                           |
| `num_ray_workers`        | `2`     | DDP worker count (only when `use_ray_train=true`)          |
| `resume_from_checkpoint` | `null`  | Path to `.pth` checkpoint to resume from                   |

> **`post_processing` section:**

| Key             | Default       | Meaning                 |
| --------------- | ------------- | ----------------------- |
| `export_format` | `torchscript` | `torchscript` \| `onnx` |
| `storage`       | `local`       | `local` \| `azure_blob` |

### 8.4 CLI Override Examples

```bash
# ── Quick dev run (2 epochs, small batch) ─────────────────────────────────
python scripts/train.py training.epochs=2 training.batch_size=4

# ── Full GPU training with AMP and LR schedule ────────────────────────────
python scripts/train.py common.device=cuda training.use_amp=true \
  training.lr_scheduler=cosine training.epochs=100

# ── Resume from checkpoint ────────────────────────────────────────────────
python scripts/train.py training.resume_from_checkpoint=outputs/checkpoints/best_model.pth

# ── Azure Blob source, cap at 200 samples ─────────────────────────────────
python scripts/train.py data_ingestion.source=azure_blob data_ingestion.max_samples=200

# ── Streaming dataset (large data) ────────────────────────────────────────
python scripts/train.py feature_eng.streaming=true common.num_workers=0

# ── Ray Data preprocessing mode ───────────────────────────────────────────
python scripts/train.py pre_processing.use_ray_data=true pre_processing.map_batch_size=128

# ── Ray Train distributed (2 GPUs) ────────────────────────────────────────
python scripts/train.py ray_cluster=azure training.use_ray_train=true \
  training.num_ray_workers=2 common.device=cuda

# ── ONNX export + MLflow registry ─────────────────────────────────────────
python scripts/train.py post_processing.export_format=onnx training.model_registry=mlflow

# ── Dry-run: validate config without running pipeline ─────────────────────
python scripts/train.py common.dry_run=true

# ── Print the resolved config ─────────────────────────────────────────────
python scripts/train.py --cfg job
```

### 8.5 How `_run_stage` Works (Retry Logic)

Every stage in `scripts/train.py` goes through:

```python
def _run_stage(name: str, fn, attempts: int, wait_s: float, *args, **kwargs):
    """Execute fn with up to `attempts` retries, logging each failure."""
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            if attempt < attempts:
                sleep_s = min(wait_s * (2 ** (attempt - 1)), 30)  # exponential backoff
                console.print(f"[yellow]Attempt {attempt}/{attempts} failed: {exc}. Retrying in {sleep_s}s…")
                time.sleep(sleep_s)
            else:
                console.print(f"[bold red]Stage '{name}' failed after {attempts} attempts.")
    raise RuntimeError(f"Stage '{name}' could not complete.") from last_exc
```

**Exponential backoff sequence (default: 3 attempts, 2 s base):**

```
Attempt 1 fails → wait 2 s
Attempt 2 fails → wait 4 s
Attempt 3 fails → raise RuntimeError (pipeline aborts)
```

The `retry_cfg` is populated from `configs/defaults.yaml`:

```yaml
retry:
  attempts: 3
  wait_seconds: 2
  max_wait_seconds: 30
```

Tune per environment:

```bash
# Production: more resilient to Azure throttling
python scripts/train.py retry.attempts=5 retry.wait_seconds=5

# Local dev: fail fast
python scripts/train.py retry.attempts=1
```

### 8.6 KeyVault Interpolation

When `data_ingestion.azure.account_url` is `${keyvault:storage_account_url}`:

```mermaid
sequenceDiagram
    participant Script as train.py
    participant Hydra as Hydra
    participant Resolver as KeyVaultResolver
    participant KV as Azure Key Vault

    Script->>Hydra: cfg.data_ingestion.azure.account_url
    Hydra->>Resolver: value starts with ${keyvault:…}
    Resolver->>KV: get_secret("storage_account_url")
    KV->>Resolver: "https://myaccount.blob.core.windows.net/"
    Resolver->>Hydra: resolved string
    Hydra->>Script: "https://myaccount.blob.core.windows.net/"
```

**Setup:** Set `KEYVAULT_URL` env var; ensure `DefaultAzureCredential` can authenticate (run `az login` locally or use Managed Identity in Azure).

---

> **Next:** [Part 2 — Data Pipeline Deep-Dive (Stages 1, 2, 3)](GUIDE_PART2_DataPipeline.md)
