# Multimodal Biometric MLOps — Complete Guide

## Part 4: Operations, CI/CD, Azure, Testing & Interview Prep

> **Dependencies:** Read Parts 1–3 first for full context. This part can also be read independently for DevOps/cloud questions.

---

## Table of Contents — Part 4

- [17. Docker & Containerisation](#17-docker--containerisation)
- [18. CI/CD with GitHub Actions](#18-cicd-with-github-actions)
- [19. Azure Cloud Integration](#19-azure-cloud-integration)
- [20. Testing Strategy](#20-testing-strategy)
- [21. Utilities Deep-Dive](#21-utilities-deep-dive)
- [22. Running the Pipeline — Annotated Examples](#22-running-the-pipeline--annotated-examples)
- [23. Troubleshooting Guide](#23-troubleshooting-guide)
- [24. Architecture Best Practices Explained](#24-architecture-best-practices-explained)
- [25. Interview Q&A](#25-interview-qa)

---

## 17. Docker & Containerisation

### 17.1 Why Docker?

The classic problem: "It works on my machine." Docker solves this by packaging the application **plus its entire environment** (OS libraries, Python version, CUDA version) into an **image** that runs identically everywhere.

```mermaid
graph LR
    CODE["Your Code"] --> IMG
    DEPS["requirements.txt"] --> IMG
    PY["Python 3.11"] --> IMG
    IMG["Docker Image"] -->|run| C1["Container: your laptop"]
    IMG -->|run| C2["Container: Azure ML compute"]
    IMG -->|run| C3["Container: Kubernetes pod"]
    C1 & C2 & C3 -.->|"identical behaviour"| OK["✓"]
```

### 17.2 Dockerfile Deep-Dive

The project uses a **multi-stage build** — two `FROM` instructions in one Dockerfile. This produces a smaller final image.

```dockerfile
# ─── Stage 1: builder ───────────────────────────────────────────────────────
FROM python:3.11-slim AS builder
WORKDIR /build

# Install build tools (NOT included in final image)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential git curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python deps into a virtual env
# (venv makes it easy to copy into the runtime image)
COPY requirements.txt .
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# ─── Stage 2: runtime ───────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime
WORKDIR /app

# Copy ONLY the venv from builder — no build tools bloating the image
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONPATH="/app"

# Copy application code
COPY src/ src/
COPY scripts/ scripts/
COPY configs/ configs/

# Entrypoint routes "train" or "serve" commands
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8080
ENTRYPOINT ["/entrypoint.sh"]
CMD ["train"]
```

**Multi-stage benefits:**

| Single stage                   | Multi-stage            |
| ------------------------------ | ---------------------- |
| build-essential in final image | Only runtime libs      |
| `git`, `curl` attack surface   | Minimal attack surface |
| 1.2 GB typical                 | ~650 MB typical        |

**`--no-install-recommends`:** Tells `apt-get` not to install "recommended" packages (docs, locales, etc.) — commonly saves 50–200 MB.

**`PYTHONPATH="/app"`:** Ensures `import src.models.biometric_model` resolves even when the container's CWD is not `/app`.

### 17.3 `entrypoint.sh`

```bash
#!/bin/bash
set -e       # exit on any error
set -u       # treat unset variables as errors

case "${1:-train}" in
  train)
    exec python scripts/train.py "${@:2}"   # forward extra args to Hydra
    ;;
  serve)
    exec uvicorn scripts.serve:app --host 0.0.0.0 --port 8080
    ;;
  shell)
    exec bash                               # interactive debug shell
    ;;
  *)
    echo "Unknown command: $1. Use train | serve | shell" >&2
    exit 1
    ;;
esac
```

**`exec`:** Replaces the shell process with the target process — the Python/uvicorn process becomes PID 1 inside the container, allowing it to receive SIGTERM properly for graceful shutdown.

### 17.4 `docker-compose.yml` Services

```yaml
version: "3.9"

services:
  # ── Training pipeline ───────────────────────────────────────────────────
  train:
    build: .
    command: train
    environment:
      - MLFLOW_TRACKING_URI=http://mlflow:5000
    volumes:
      - ./data:/app/data # mount raw data
      - ./outputs:/app/outputs # persist checkpoints + exports
    depends_on:
      mlflow:
        condition: service_healthy # wait for MLflow to be ready

  # ── Inference server ────────────────────────────────────────────────────
  serve:
    build: .
    command: serve
    ports:
      - "8080:8080"
    environment:
      - BIOMETRIC_MODEL_PATH=/app/outputs/exports/model.torchscript.pt
    volumes:
      - ./outputs:/app/outputs # read trained model
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8080/health"]
      interval: 10s
      timeout: 5s
      retries: 5

  # ── MLflow tracking server ──────────────────────────────────────────────
  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.9.2
    ports:
      - "5000:5000"
    command: mlflow server --host 0.0.0.0 --port 5000
    volumes:
      - ./mlruns:/mlflow/mlruns # persist experiment data
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:5000/health"]
      interval: 5s
      retries: 10
```

**`condition: service_healthy`:** The `train` service waits until MLflow's healthcheck passes before starting. This prevents `mlflow.log_metric` failures at startup.

**Useful Docker Compose commands:**

```bash
# Build all images
docker-compose build

# Run full pipeline (train → logs to MLflow)
docker-compose up train

# Start serve + MLflow only
docker-compose up serve mlflow

# View logs
docker-compose logs -f train

# Stop and remove containers
docker-compose down

# Rebuild from scratch (no cached layers)
docker-compose build --no-cache
```

---

## 18. CI/CD with GitHub Actions

### 18.1 What CI/CD Means

**Continuous Integration (CI):** Automatically run tests + linters on every code change to catch issues before they merge.

**Continuous Deployment (CD):** Automatically build and publish the Docker image when a release is tagged.

```mermaid
graph LR
    DEV["Developer\npushes code"] --> GH["GitHub"]
    GH -->|"triggers"| CI["CI Workflow\n(ci.yml)\n─────────────\n1. ruff lint\n2. pytest + coverage"]
    CI -->|"PR must pass CI\nto merge"| PR["Pull Request\nmerges into main"]
    PR -->|"git tag v1.2.3"| CD["CD Workflow\n(cd.yml)\n─────────────\n1. docker build\n2. docker push ghcr.io"]
    CD --> REG["GitHub Container Registry\nghcr.io/org/biometric:1.2.3"]
```

### 18.2 CI Workflow (`ci.yml`)

```yaml
name: CI

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  lint-and-test:
    runs-on: ubuntu-latest

    steps:
      - uses: actions/checkout@v4

      - name: Set up Python 3.11
        uses: actions/setup-python@v5
        with:
          python-version: "3.11"

      - name: Cache pip dependencies
        uses: actions/cache@v3
        with:
          path: ~/.cache/pip
          key: pip-${{ hashFiles('requirements.txt') }}

      - name: Install dependencies
        run: pip install -r requirements.txt

      - name: Lint with ruff
        run: ruff check src/ scripts/ tests/

      - name: Run tests with coverage
        run: |
          pytest tests/ -v \
            --cov=src \
            --cov-report=xml \
            --cov-fail-under=80    # fail if coverage < 80%

      - name: Upload coverage to Codecov
        uses: codecov/codecov-action@v3
        with:
          files: coverage.xml
```

**Key concepts:**

| Concept                     | Explanation                                                    |
| --------------------------- | -------------------------------------------------------------- |
| `on: push` / `pull_request` | When to trigger the workflow                                   |
| `runs-on: ubuntu-latest`    | GitHub-hosted runner (fresh Ubuntu VM each run)                |
| `actions/checkout@v4`       | Clones repository into runner                                  |
| `actions/cache@v3`          | Cache pip deps by `requirements.txt` hash — speeds up by ~60%  |
| `ruff check`                | Lint: PEP8, unused imports, undefined names, security patterns |
| `--cov-fail-under=80`       | Hard gate: PR cannot merge if < 80% code coverage              |

### 18.3 CD Workflow (`cd.yml`)

```yaml
name: CD

on:
  push:
    tags:
      - "v*" # triggers on: v1.0.0, v2.1.3, etc.

env:
  REGISTRY: ghcr.io
  IMAGE_NAME: ${{ github.repository }} # org/repo

jobs:
  build-and-push:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write # allow pushing to ghcr.io

    steps:
      - uses: actions/checkout@v4

      - name: Log in to GitHub Container Registry
        uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}

      - name: Extract version tag
        id: meta
        uses: docker/metadata-action@v5
        with:
          images: ${{ env.REGISTRY }}/${{ env.IMAGE_NAME }}
          tags: |
            type=semver,pattern={{version}}    # e.g. 1.2.3
            type=semver,pattern={{major}}.{{minor}}  # e.g. 1.2
            type=raw,value=latest,enable={{is_default_branch}}

      - name: Build and push Docker image
        uses: docker/build-push-action@v5
        with:
          context: .
          push: true
          tags: ${{ steps.meta.outputs.tags }}
          labels: ${{ steps.meta.outputs.labels }}
          cache-from: type=gha # GitHub Actions cache for Docker layers
          cache-to: type=gha,mode=max
```

**Publishing a release:**

```bash
git tag v1.2.3
git push origin v1.2.3
# → CD triggers → image published as ghcr.io/org/biometric:1.2.3
```

**Why `GITHUB_TOKEN` instead of a personal token?** `GITHUB_TOKEN` is auto-generated per-job by GitHub, scoped to only this repository, and expires when the job ends — much safer than a long-lived personal access token.

### 18.4 Ruff Linting

Ruff is a Rust-based linter that replaces flake8 + isort + pyupgrade and runs ~100× faster. Configuration is in `ruff.toml` or `pyproject.toml`:

```toml
[tool.ruff.lint]
select = [
    "E",    # pycodestyle errors
    "W",    # pycodestyle warnings
    "F",    # pyflakes (undefined names, unused imports)
    "I",    # isort (import order)
    "B",    # bugbear (common Python bugs)
    "S",    # bandit (security checks)
    "UP",   # pyupgrade (modernise syntax)
]
ignore = ["S101"]     # allow assert in tests
```

Fix all auto-fixable issues:

```bash
ruff check --fix src/ scripts/ tests/
ruff format src/ scripts/ tests/     # also formats like Black
```

---

## 19. Azure Cloud Integration

### 19.1 Architecture Overview

```mermaid
graph TB
    subgraph AZURE["Azure (cloud)"]
        subgraph STORAGE["Storage"]
            BLOB["Azure Blob Storage\nraw images\nprocessed manifest"]
            ADLS["ADLS Gen2\nalternative hierarchical storage"]
        end
        subgraph SECRETS["Security"]
            KV["Azure Key Vault\nconnection strings\nAPI keys\ncerts"]
        end
        subgraph ML["Azure Machine Learning"]
            AML["Azure ML Workspace\ncompute clusters\nexperiments\nmodel registry"]
            RAY["Ray cluster on AML\n(managed via job YAML)"]
        end
        subgraph IDENTITY["Identity"]
            MI["Managed Identity\nauto-credentials\nno secrets in code"]
        end
    end

    CODE["train.py / serve.py"] -->|"DefaultAzureCredential"| MI
    MI --> BLOB & ADLS & KV & AML
    RAY -->|"runs on AML compute"| CODE
```

### 19.2 `keyvault_client.py` — Secret Resolution

```python
from azure.identity import DefaultAzureCredential
from azure.keyvault.secrets import SecretClient

class KeyVaultClient:
    def __init__(self, vault_url: str):
        self._client = SecretClient(
            vault_url=vault_url,
            credential=DefaultAzureCredential(),
        )

    def get_secret(self, name: str) -> str:
        """Retrieve secret value by name. Raises if not found."""
        return self._client.get_secret(name).value
```

**Hydra custom resolver registration** (in `hydra_config.py`):

```python
from omegaconf import OmegaConf
from src.utils.keyvault_client import KeyVaultClient

_kv_client: KeyVaultClient | None = None

def _keyvault_resolver(secret_name: str) -> str:
    global _kv_client
    if _kv_client is None:
        vault_url = os.environ["KEYVAULT_URL"]
        _kv_client = KeyVaultClient(vault_url)
    return _kv_client.get_secret(secret_name)

OmegaConf.register_new_resolver("keyvault", _keyvault_resolver)
```

This allows YAML like:

```yaml
data_ingestion:
  azure:
    account_url: ${keyvault:storage_account_url}
```

The resolver is called lazily when the config value is first accessed — if you never touch `data_ingestion` (e.g., `source: local`), the Key Vault is never contacted.

### 19.3 `ray_cluster.py` — Init & Shutdown

```python
def init_ray(cfg: DictConfig) -> None:
    mode = cfg.ray_cluster.mode  # local | remote | azure_ml | kuberay

    if mode == "local":
        ray.init(ignore_reinit_error=True)

    elif mode == "azure_ml":
        # Azure ML injects RAY_ADDRESS into the environment
        ray_address = os.environ["RAY_ADDRESS"]
        ray.init(address=ray_address, ignore_reinit_error=True)

    elif mode == "remote":
        ray.init(address=cfg.ray_cluster.address, ignore_reinit_error=True)

    elif mode == "kuberay":
        ray.init(address="ray://kuberay-head-svc:10001", ignore_reinit_error=True)

def shutdown_ray() -> None:
    """Safely shut down Ray after the pipeline completes."""
    if ray.is_initialized():
        ray.shutdown()
```

**`shutdown_ray` is called in `train.py`'s `finally` block:**

```python
try:
    init_ray(cfg)
    # ... run pipeline stages ...
finally:
    shutdown_ray()   # always runs, even on error
```

This prevents Ray from holding ports and memory after the script exits — especially important in Docker containers and Azure ML jobs where resource leaks accumulate.

### 19.4 Azure ML Job Submission

**File:** `infra/azure/aml_ray_job.yaml`

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json
type: command

experiment_name: biometric_fusion_gpu_run
description: "Distributed training with Ray on AML GPU cluster"

compute: azureml:gpu-cluster-4

environment:
  image: ghcr.io/your-org/biometric:latest

command: >
  python scripts/train.py
  common.device=cuda
  training.use_amp=true
  training.use_ray_train=true
  training.num_ray_workers=4
  ray_cluster=azure
  training.model_registry=azure_ml

inputs:
  data_path:
    type: uri_folder
    path: azureml:biometric_data:1

environment_variables:
  KEYVAULT_URL: "https://biometric-kv.vault.azure.net/"
  MLFLOW_TRACKING_URI: "azureml://..."
```

Submit:

```bash
az ml job create --file infra/azure/aml_ray_job.yaml --workspace-name my-workspace
```

### 19.5 Key Azure Security Patterns

| Pattern                          | Implementation                                          |
| -------------------------------- | ------------------------------------------------------- |
| **No secrets in code**           | All secrets in Key Vault or environment                 |
| **No hardcoded credentials**     | `DefaultAzureCredential` auto-selects auth method       |
| **Principle of least privilege** | Managed Identity has only the roles it needs            |
| **Secret rotation**              | Key Vault rotation + code picks up new value on restart |
| **Audit trail**                  | Key Vault logs every secret access                      |

---

## 20. Testing Strategy

### 20.1 Test Layout

```
tests/
├── conftest.py               # Shared fixtures (used by all test files)
├── test_model.py             # Shape contracts for all model components
├── test_data_ingestion.py    # Local ingestion unit tests
└── test_preprocessing.py     # Per-record processing unit tests
```

### 20.2 `conftest.py` — Shared Fixtures

```python
import pytest
import torch
from omegaconf import OmegaConf

@pytest.fixture(scope="session")
def sample_batch():
    """A valid biometric mini-batch for testing."""
    return {
        "iris_left":   torch.randn(2, 3, 64, 64),
        "iris_right":  torch.randn(2, 3, 64, 64),
        "fingerprint": torch.randn(2, 3, 224, 224),
        "label":       torch.tensor([0, 1], dtype=torch.long),
    }

@pytest.fixture(scope="session")
def default_cfg():
    """Minimal valid Hydra config for unit tests."""
    return OmegaConf.create({
        "common": {"device": "cpu", "seed": 42, "num_workers": 0, "dry_run": False},
        "training": {"epochs": 2, "lr": 0.001, "batch_size": 2, "num_classes": 45,
                     "optimizer": "adamw", "use_amp": False, "gradient_clip_val": 1.0,
                     "lr_scheduler": None, "use_ray_train": False, "num_ray_workers": 2,
                     "model_registry": "local", "resume_from_checkpoint": None},
        "feature_eng": {"dropout": 0.5, "streaming": False},
    })
```

**`scope="session"`:** The fixture is created once per pytest session (not per test) — important for expensive setup like model weight loading.

### 20.3 `test_model.py` — Shape Contracts

```python
def test_iris_cnn_output_shape(sample_batch):
    model = IrisCNN()
    out = model(sample_batch["iris_left"])
    assert out.shape == (2, 128), f"Expected [2,128], got {out.shape}"

def test_fingerprint_net_output_shape(sample_batch):
    model = FingerprintNet()
    out = model(sample_batch["fingerprint"])
    assert out.shape == (2, 256), f"Expected [2,256], got {out.shape}"

def test_fusion_model_output_shape(sample_batch):
    model = BiometricFusionModel(num_classes=45)
    out = model(
        sample_batch["iris_left"],
        sample_batch["iris_right"],
        sample_batch["fingerprint"],
    )
    assert out.shape == (2, 45), f"Expected [2,45], got {out.shape}"

def test_fusion_model_no_nan(sample_batch):
    model = BiometricFusionModel(num_classes=45)
    out = model(
        sample_batch["iris_left"],
        sample_batch["iris_right"],
        sample_batch["fingerprint"],
    )
    assert not torch.isnan(out).any(), "NaN in model output"

@pytest.mark.parametrize("batch_size", [1, 4, 16])
def test_fusion_model_variable_batch(batch_size):
    model = BiometricFusionModel(num_classes=45)
    il = torch.randn(batch_size, 3, 64, 64)
    ir = torch.randn(batch_size, 3, 64, 64)
    fp = torch.randn(batch_size, 3, 224, 224)
    out = model(il, ir, fp)
    assert out.shape == (batch_size, 45)
```

**Why `@pytest.mark.parametrize`?** Tests the same assertion with multiple inputs in one declaration — avoids copy-paste tests for different batch sizes.

### 20.4 Running Tests

```bash
# All tests with verbose output
pytest tests/ -v

# Specific test file
pytest tests/test_model.py -v

# Specific test by name
pytest tests/ -k "test_fusion_model"

# With coverage report
pytest tests/ --cov=src --cov-report=term-missing

# Stop after first failure (useful in debugging)
pytest tests/ -x

# Parallel execution (faster)
pip install pytest-xdist
pytest tests/ -n auto    # uses all CPU cores
```

### 20.5 Command-Line Dry-Run Test

```bash
# CI uses this to validate config composition without running the full pipeline
python scripts/train.py common.dry_run=true
```

Output confirms Hydra resolves the config correctly and all imports succeed.

---

## 21. Utilities Deep-Dive

### 21.1 `logger.py` — Rich + File Logger

```python
from rich.console import Console
from rich.logging import RichHandler
import logging

console = Console()

def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    handlers = [RichHandler(console=console, markup=True)]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=handlers,
    )
    return logging.getLogger(name)
```

**Rich console features used in `train.py`:**

```python
from rich.console import Console
from rich.table import Table

console = Console()

# Stage banners
console.rule("[bold blue]Stage 1 — Data Ingestion")

# Summary table
table = Table(title="Stage Timings")
table.add_column("Stage", style="cyan")
table.add_column("Duration (s)", justify="right")
for name, secs in stage_timings.items():
    table.add_row(name, f"{secs:.2f}")
console.print(table)
```

**Why Rich?** Plain `print()` produces unreadable wall-of-text for long pipeline runs. Rich's coloured stage rules and formatted tables immediately show which stage is running.

### 21.2 The Logging Hierarchy

```
root logger
└── src.data_ingestion.blob_reader   (INFO+)
└── src.pre_processing.ray_preprocessor  (INFO+)
└── src.feature_eng.fusion           (INFO+)
└── src.training.trainer             (INFO+)
└── src.post_processing.exporter     (INFO+)
```

All module loggers inherit from the root logger config set in `get_logger()`. One call configures all.

---

## 22. Running the Pipeline — Annotated Examples

### 22.1 Mode 1: Pure Local (Laptop / Dev)

```bash
# Ensure sample data exists
python scripts/download_data.py

# Run pipeline on CPU with default settings
python scripts/train.py

# What happens:
# 1. Ray initialised (local mode — uses CPU cores)
# 2. data/raw/ scanned → ingested_manifest.parquet
# 3. Ray parallel PNG conversion → data/processed/ + processed_manifest.parquet
# 4. BiometricDataset loaded → train/val DataLoaders
# 5. 50 epochs: BiometricFusionModel trained on CPU
# 6. MLflow logs → mlruns/ (local)
# 7. TorchScript exported → outputs/exports/model.torchscript.pt
```

### 22.2 Mode 2: GPU with AMP (Single Machine)

```bash
python scripts/train.py \
  common.device=cuda \
  training.use_amp=true \
  training.lr_scheduler=cosine \
  training.epochs=100 \
  training.optimizer=adamw \
  training.lr=0.0005

# AMP approximately doubles training speed on modern GPUs
# Cosine schedule decays LR smoothly from 0.0005 to 1e-6
```

### 22.3 Mode 3: Resume from Checkpoint

```bash
# If training crashed at epoch 30, resume:
python scripts/train.py \
  training.resume_from_checkpoint=outputs/checkpoints/best_model.pth \
  training.epochs=100   # will resume from epoch 31 → 100
```

### 22.4 Mode 4: Azure Blob Source + Streaming + Ray Data

```bash
python scripts/train.py \
  data_ingestion.source=azure_blob \
  data_ingestion.max_samples=10000 \
  pre_processing.use_ray_data=true \
  pre_processing.map_batch_size=512 \
  feature_eng.streaming=true \
  common.num_workers=0    # streaming DataLoader best with 0 workers initially
```

### 22.5 Mode 5: Full Distributed (Azure ML + Ray Train DDP)

```bash
# Submit Azure ML job
az ml job create --file infra/azure/aml_ray_job.yaml

# Or locally simulate with 2 workers (requires 2 GPUs)
python scripts/train.py \
  ray_cluster=azure \
  training.use_ray_train=true \
  training.num_ray_workers=2 \
  common.device=cuda
```

### 22.6 Mode 6: ONNX Export + MLflow Registry

```bash
python scripts/train.py \
  post_processing.export_format=onnx \
  training.model_registry=mlflow \
  mlflow.experiment_name=biometric_onnx_run
```

### 22.7 Start the Inference Server

```bash
# After training completes:
export BIOMETRIC_MODEL_PATH=outputs/exports/model.torchscript.pt
uvicorn scripts.serve:app --host 0.0.0.0 --port 8080

# Test it:
curl http://localhost:8080/health
# → {"status":"ok","model_loaded":true}

curl -X POST http://localhost:8080/predict \
  -F "iris_left=@data/raw/iris_left/001.bmp" \
  -F "iris_right=@data/raw/iris_right/001.bmp" \
  -F "fingerprint=@data/raw/fingerprint/001.bmp"
# → {"class_id":0,"confidence":0.9843,"inference_ms":38.2}
```

---

## 23. Troubleshooting Guide

### 23.1 Common Errors

| Error                                              | Module       | Likely Cause                          | Fix                                            |
| -------------------------------------------------- | ------------ | ------------------------------------- | ---------------------------------------------- |
| `ModuleNotFoundError: src.models`                  | Any          | `PYTHONPATH` not set                  | `export PYTHONPATH=.`                          |
| `Ray not initialized`                              | Preprocessor | `init_ray` not called                 | Run via `train.py`, not directly               |
| `ItemNotFoundException`                            | Blob reader  | Azure container or blob doesn't exist | Verify `data_ingestion.azure.container`        |
| `RuntimeError: preprocessing error rate > 50%`     | Preprocessor | Most images corrupt/missing           | Check `data/raw/` path and permissions         |
| `CUDA out of memory`                               | Trainer      | Batch too large for GPU               | Reduce `training.batch_size`                   |
| `NaN loss`                                         | Trainer      | LR too high, gradient explosion       | Lower `lr`; enable `gradient_clip_val`         |
| `DataLoader worker process crashed`                | Feature eng  | Missing processed images              | Re-run preprocessing stage                     |
| `mlflow.exceptions.MlflowException: Run not found` | Trainer      | MLflow tracking URI mismatch          | Check `MLFLOW_TRACKING_URI` env var            |
| `torch.jit.save: Cannot serialize`                 | Exporter     | Non-scriptable model component        | Avoid `**kwargs` in forward; use explicit args |
| `HTTP 413: Request body too large`                 | Serve        | Image > 10 MB                         | Compress image or check file selection         |
| `HTTP 503: model not loaded`                       | Serve        | Startup loading failed                | Check `BIOMETRIC_MODEL_PATH` env var           |

### 23.2 Performance Troubleshooting

```bash
# Training is slow on GPU? Check these:

# 1. Confirm GPU is being used
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# 2. Check DataLoader is not bottlenecking
# Watch GPU utilisation — if it's < 80%, DataLoader is slow
# Fix: increase num_workers
python scripts/train.py common.num_workers=8

# 3. Check pin_memory is enabled (it is, when device=cuda)
# Fix: ensure device=cuda, not cpu

# 4. Enable AMP
python scripts/train.py common.device=cuda training.use_amp=true

# 5. Profile a few batches
python -c "
import torch.profiler as profiler
with profiler.profile(activities=[profiler.ProfilerActivity.CUDA], record_shapes=True) as prof:
    # ... run a few batches ...
print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=15))
"
```

### 23.3 Azure Connectivity

```bash
# Test Azure authentication
az account show

# Test Key Vault access
az keyvault secret show --vault-name my-vault --name storage_account_url

# Test Blob access
az storage blob list --container-name multimodal-data --account-name myaccount

# Force tenacity retry test (reduce retry wait for faster feedback)
python scripts/train.py retry.attempts=3 retry.wait_seconds=1
```

---

## 24. Architecture Best Practices Explained

### 24.1 Separation of Concerns

Each stage has a single responsibility:

| Stage               | Does                       | Does NOT                |
| ------------------- | -------------------------- | ----------------------- |
| Data Ingestion      | Read and validate raw data | Transform images        |
| Preprocessing       | Transform images           | Train models            |
| Feature Engineering | Create DataLoaders         | Know about Azure        |
| Training            | Train model                | Know about file formats |
| Post-processing     | Export and register        | Know about training     |

**Why?** Each stage can be tested, replaced, or scaled independently. If you want to swap the preprocessing library from Pillow to OpenCV, you change only `ray_preprocessor.py`.

### 24.2 Config-Driven Development

All parameters live in YAML; code has no hardcoded hyperparameters. Consequence: the codebase never "knows" what learning rate or batch size is being used — that's entirely configuration-time knowledge. This enables:

- Grid search (loop over many configs)
- Experiment reproducibility (log config with MLflow)
- Environment-specific behaviour without if-else ladders in code

### 24.3 Error Isolation Pattern

In `_process_record()`, each sample is guarded in try/except. Failures set `status=error` in the manifest; they never propagate. Downstream code filters `status != error`.

```
Without isolation: 1 bad image → whole batch fails → no output
With isolation:    1 bad image → marked as error → 99 good images saved
```

This pattern is standard in production data pipelines ("poison pill" protection).

### 24.4 Retry Pattern

Network calls (Azure Blob, Key Vault) are **unreliable** — requests time out, rate limits produce 429s, transient DNS failures happen. Production code must retry:

```
Without retry: 1 transient Azure throttle → pipeline fails → operator woken up
With retry:    1 transient Azure throttle → wait 2 s → succeed → no one notices
```

`tenacity` provides: configurable attempts, exponential backoff, jitter, logging, per-exception filtering.

### 24.5 Manifest Pattern

Each stage writes an output manifest (Parquet) and reads an input manifest. No stage couples directly to another:

```
Stage 1 writes: ingested_manifest.parquet
Stage 2 reads:  ingested_manifest.parquet
Stage 2 writes: processed_manifest.parquet
Stage 3 reads:  processed_manifest.parquet
```

Benefits:

- Restart any single stage without re-running earlier stages
- Inspect intermediate outputs without running downstream code
- Easy to parallelize stage development

### 24.6 Immutable Artifacts

Processed images and manifests are **never overwritten** during a run — each run outputs to a timestamped directory. This prevents accidental corruption of previous results.

---

## 25. Interview Q&A

This section covers the questions most commonly asked about this codebase.

---

### System Architecture

**Q: Walk me through the end-to-end pipeline.**

> The pipeline has five stages orchestrated by `scripts/train.py`. Each stage is wrapped in `_run_stage()` which provides retry logic with exponential backoff. Stage 1 (`blob_reader.py`) ingests raw BMP images — either from local disk or Azure Blob/ADLS — and pairs them by subject ID into a Parquet manifest. Stage 2 (`ray_preprocessor.py`) uses Ray to parallelise image resize and conversion, with either per-task `@ray.remote` dispatch or `ray.data.map_batches` for large datasets. Stage 3 (`fusion.py`) wraps the manifest in a PyTorch Dataset — standard `BiometricDataset` or streaming `StreamingBiometricDataset` — and creates DataLoaders. Stage 4 (`trainer.py`) trains `BiometricFusionModel` with configurable AMP, gradient clipping, LR scheduling, and optional Ray Train DDP. Stage 5 (`exporter.py`) exports to TorchScript or ONNX and registers with a model registry. After training, `scripts/serve.py` loads the TorchScript model and serves it via FastAPI.

---

**Q: Why use three biometric modalities instead of one?**

> Each modality captures different identity information. Fingerprints encode ridge patterns unique to each individual finger; irises encode stochastic textural patterns formed during eye development. Combining them (multimodal fusion) reduces false-match rates — an attacker would need to spoof all three modalities simultaneously. The fusion is done at the feature level (concatenation of embeddings) which gives the classifier full access to all 512 dimensions of combined evidence.

---

**Q: Why concatenation fusion instead of attention or product-of-experts?**

> Concatenation is the simplest approach that works reliably. Attention-based fusion would weight modalities dynamically per sample (e.g., give less weight to a blurry fingerprint), which is more expressive but adds parameters and training complexity. For an academic dataset of 45 samples, concatenation is sufficient and avoids overfitting complexity. The `fusion` config key is reserved for future `attention` implementation.

---

### Model Architecture

**Q: Why MobileNetV2 for fingerprints?**

> Two reasons. First, transfer learning — MobileNetV2 pre-trained on ImageNet has learned to detect edges, textures, and patterns that generalise to fingerprint ridge analysis. Second, efficiency — MobileNetV2 uses depthwise-separable convolutions, dramatically reducing parameters compared to VGG or ResNet with comparable accuracy. This matters for the serve endpoint which runs on CPU. The backbone is frozen (only the 1280→256 head is trained) because we have only 45 training samples, and training 2.2M parameters on 45 images would catastrophically overfit.

---

**Q: What is the embedding dimension and why?**

> IrisCNN produces 128-d embeddings; FingerprintNet produces 256-d. Iris images are 64×64 (smaller, simpler texture), so 128 dimensions suffice. Fingerprints are 224×224 with more detail, so 256 dimensions. Together 128+128+256=512 dimensions enter the fusion classifier. These are design choices balancing expressiveness against overfitting risk — the 512→128→45 classifier has ~66K parameters, appropriate for 45 training samples.

---

### Training Features

**Q: What is AMP and when should you use it?**

> Automatic Mixed Precision runs forward pass and matrix multiplications in float16 (halving memory, 2-3× faster on Tensor Core GPUs), while keeping loss computation and weight updates in float32 for numerical stability. A `GradScaler` prevents float16 gradient underflow by scaling up the loss before backward pass. You should enable it with `training.use_amp=true` only when `common.device=cuda` — on CPU it provides no benefit. The typical workflow is: prototype with AMP off, switch on for real training runs.

---

**Q: Explain gradient clipping.**

> During training, occasionally a mini-batch's gradient can have a very large L2 norm — especially with recurrent networks or early training when weights are poorly conditioned. Without clipping, a single large update can move weights by an extreme amount, causing the loss to spike ("gradient explosion"). `clip_grad_norm_(parameters, max_norm=1.0)` rescales the gradient vector so its L2 norm is at most 1.0. This acts as a safety net without significantly slowing convergence. In AMP mode, gradients must be unscaled before clipping (handled by `scaler.unscale_()` call).

---

**Q: What does resuming from checkpoint involve?**

> A checkpoint saves three things: `model_state_dict` (all layer weights), `optimizer_state_dict` (Adam's running means and second moments for each parameter), and the epoch number. Resuming loads all three with `torch.load` and sets `start_epoch = saved_epoch + 1`. The optimizer state is critical — without it, Adam's adaptive learning rates are reset to their initial values, and training will behave as if starting fresh for the first ~10 epochs. The checkpoint saves to `best_model.pth` only when validation accuracy improves.

---

**Q: Explain Ray Train DDP.**

> Data Parallelism is the most common distributed training strategy. Each worker gets a full model replica and a different subset of the mini-batch. After backward pass, all workers synchronize their gradients using AllReduce (each gets the average gradient). Since all workers apply the same averaged gradient, all model replicas stay identical. The effective batch size equals `batch_size_per_worker × num_workers`. Ray Train's TorchTrainer manages worker creation, data sharding, and gradient communication. You enable it with `training.use_ray_train=true, training.num_ray_workers=2`.

---

### Data & Infrastructure

**Q: Why Parquet instead of CSV for manifests?**

> Parquet is a binary columnar format with embedded schema. Advantages over CSV: (1) types are preserved — integer IDs don't accidentally become strings; (2) columnar layout means you can read only the columns you need (e.g., just `fingerprint_path`) without reading all others; (3) built-in Snappy compression makes it ~3-5× smaller; (4) `pyarrow` reads Parquet 10-100× faster than pandas CSV parsing.

---

**Q: What is `DefaultAzureCredential` and why use it?**

> `DefaultAzureCredential` is an Azure SDK class that chains multiple authentication methods and uses the first one that succeeds: environment variables → Workload Identity → Managed Identity → Azure CLI → VS Code extension → Azure PowerShell. The benefit is that the same code works locally (using developer's `az login`) and in production (using VM Managed Identity) with **zero credential management** — no rotating personal tokens, no credentials in environment variables, no accidentally committed secrets. Microsoft best practice for all Azure SDK authentication.

---

**Q: How does Key Vault integration work?**

> A custom Hydra OmegaConf resolver is registered at startup. When a config value starts with `${keyvault:secret_name}`, Hydra calls the resolver instead of using the literal string. The resolver connects to Key Vault using `DefaultAzureCredential` and returns the secret's current value. This means secrets are resolved at runtime (not commit time), rotate transparently (restart app = fresh secret), and never appear in config files or logs.

---

### FastAPI Serving

**Q: Why TorchScript for serving?**

> The FastAPI serve endpoint loads the model with `torch.jit.load()` which requires a TorchScript model. TorchScript benefits: (1) no Python runtime dependency — could be served from C++; (2) `torch.jit.load` is safe and doesn't execute arbitrary code; (3) the model is a serialised computation graph, not a Python object — prevents pickle-based deserialization attacks; (4) portable across platforms.

---

**Q: How does the serve endpoint handle errors?**

> Three layers of protection: (1) file size validation — rejects uploads > 10 MB with HTTP 413 to prevent memory exhaustion; (2) PIL image loading wrapped in try/except — malformed images get HTTP 422 with descriptive message; (3) model loading retry at startup — up to 3 attempts with exponential backoff, fails app startup cleanly if model is unavailable.

---

**Q: What is train-serving skew and how is it avoided?**

> Train-serving skew occurs when the preprocessing applied to images during training differs from what's applied at serving time. For example, if training resizes to 64×64 but serving resizes to 128×128, the model sees an out-of-distribution input. In this project, `scripts/serve.py` imports the transform objects directly from `BiometricDataset` (`_ds.transform_iris`, `_ds.transform_fp`) — both training and serving use identically the same transform chain, eliminating skew.

---

### CI/CD & DevOps

**Q: Explain the CI/CD flow.**

> Every push to main or PR branch triggers `ci.yml`: install dependencies (using cached pip layers), run `ruff check` (lint), run `pytest` with coverage. If any step fails, GitHub blocks the PR merge. When a developer creates a version tag (`git tag v1.2.3 && git push origin v1.2.3`), `cd.yml` triggers: it builds the multi-stage Docker image and pushes it to GitHub Container Registry as `ghcr.io/org/biometric:1.2.3`. The `GITHUB_TOKEN` is auto-generated per-job and scoped only to this repository — no long-lived secrets needed.

---

**Q: Why multi-stage Docker build?**

> Stage 1 (builder) has `build-essential`, `git`, and other compile-time tools needed to build native Python extensions. Stage 2 (runtime) only copies the compiled virtual environment — no build tools included. This reduces image size by ~50% and shrinks the attack surface: there's no `gcc` or `git` in production that an attacker could misuse.

---

### Problem Solving

**Q: How would you handle 1 million training images?**

> Three changes: (1) `data_ingestion.max_samples: null` and ensure ADLS source is configured; (2) `pre_processing.use_ray_data: true` with `map_batch_size: 512` — Ray Data handles streaming and pipelining without loading the full dataset into memory; (3) `feature_eng.streaming: true` — `StreamingBiometricDataset` reads Parquet row-groups progressively, so peak memory is O(row_group_size) not O(N); (4) `training.use_ray_train: true` with multiple GPU workers to keep GPUs fed.

---

**Q: Training loss is NaN. What do you check?**

> In order: (1) learning rate — reduce by 10×; (2) gradient explosion — enable `gradient_clip_val: 1.0`; (3) bad batch — add `assert not torch.isnan(batch["label"]).any()` in training loop; (4) AMP underflow — check GradScaler `_scale` value isn't 0; (5) loss function mismatch — CrossEntropyLoss expects raw logits, not softmax output; (6) ID encoding — label range must be [0, num_classes-1], not [1, num_classes].

---

> **End of Guide**

**Navigation:** [Index](GUIDE_INDEX.md) | [Part 1](GUIDE_PART1_Foundations.md) | [Part 2](GUIDE_PART2_DataPipeline.md) | [Part 3](GUIDE_PART3_ModelsTrainingServing.md)
