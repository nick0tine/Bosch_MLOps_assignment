# Comprehensive Guide - Part 3 (Final)

## 13. Stage 6: Post-Processing and Model Registry

### 13.1 Model Export

**Why Export Models?**

After training, we need to convert PyTorch models for deployment:

1. **TorchScript**: Optimized PyTorch format
   - Language-agnostic (C++, Java, etc.)
   - Faster inference
   - No Python dependency

2. **ONNX (Open Neural Network Exchange)**:
   - Universal format (works with TensorFlow, PyTorch, etc.)
   - Deploy on different frameworks
   - Hardware optimization (NVIDIA TensorRT, Intel OpenVINO)

### 13.2 Code Walkthrough

**File**: `src/post_processing/exporter.py`

#### 13.2.1 TorchScript Export

```python
def _export_model(model: BiometricFusionModel, export_dir: Path, export_format: str) -> Path:
    """
    Export model to TorchScript or ONNX.
    """
    model.eval()  # Set to evaluation mode

    # Create dummy inputs (for tracing)
    dummy_il = torch.randn(1, 1, 64, 64)     # Iris left
    dummy_ir = torch.randn(1, 1, 64, 64)     # Iris right
    dummy_fp = torch.randn(1, 3, 224, 224)   # Fingerprint

    if export_format == "torchscript":
        with torch.no_grad():
            # Trace model execution
            scripted = torch.jit.trace(model, (dummy_il, dummy_ir, dummy_fp))

        path = export_dir / "model.torchscript.pt"
        torch.jit.save(scripted, path)
        log.info(f"TorchScript model saved: {path}")
        return path

    elif export_format == "onnx":
        path = export_dir / "model.onnx"
        torch.onnx.export(
            model,
            (dummy_il, dummy_ir, dummy_fp),
            str(path),
            input_names=["iris_left_img", "iris_right_img", "fingerprint_img"],
            output_names=["logits"],
            dynamic_axes={
                "iris_left_img": {0: "batch"},
                "iris_right_img": {0: "batch"},
                "fingerprint_img": {0: "batch"},
            },
            opset_version=17,
        )
        log.info(f"ONNX model saved: {path}")
        return path
```

**TorchScript Concepts:**

1. **`torch.jit.trace`**: Records operations

   ```python
   # Run model with dummy input
   scripted = torch.jit.trace(model, dummy_input)
   # Captures actual operations executed
   # Freezes control flow (if/else, loops)
   ```

2. **Alternative: `torch.jit.script`**:

   ```python
   scripted = torch.jit.script(model)
   # Analyzes Python code directly
   # Preserves control flow
   # Requires type annotations
   ```

3. **Loading TorchScript:**
   ```python
   model = torch.jit.load("model.torchscript.pt")
   output = model(input1, input2, input3)
   ```

**ONNX Concepts:**

1. **Dynamic Axes**: Variable batch size

   ```python
   dynamic_axes={
       "iris_left_img": {0: "batch"},  # Dimension 0 is dynamic
   }
   # Supports batch sizes 1, 8, 32, etc.
   ```

2. **Opset Version**: ONNX operator set
   - Higher version = more operators
   - Version 17 is recent and widely supported

3. **Loading ONNX:**

   ```python
   import onnxruntime as ort

   session = ort.InferenceSession("model.onnx")
   outputs = session.run(None, {
       "iris_left_img": il_array,
       "iris_right_img": ir_array,
       "fingerprint_img": fp_array,
   })
   ```

### 13.3 Model Registry Strategies

**Three Options:**

```mermaid
graph TD
    A[Trained Model] --> B{Registry Type?}

    B -->|local| C[Local Filesystem<br/>outputs/exports/]
    B -->|mlflow| D[MLflow Registry<br/>Versioned + Staged]
    B -->|azure_ml| E[Azure ML Registry<br/>Cloud-native]

    C --> F[Use Cases:<br/>- Local development<br/>- Quick testing]

    D --> G[Use Cases:<br/>- Team collaboration<br/>- Experiment tracking<br/>- Model staging]

    E --> H[Use Cases:<br/>- Production deployment<br/>- Enterprise MLOps<br/>- Integrated with Azure]

    style C fill:#e3f2fd
    style D fill:#fff9c4
    style E fill:#f3e5f5
```

#### 13.3.1 Local Registry

```python
# Simply save to filesystem
path = Path("outputs/exports/model.pt")
torch.save(model.state_dict(), path)

return {
    "registry": "local",
    "artifact_path": str(path),
}
```

**Pros:**

- ✅ Simple
- ✅ No external dependencies
- ✅ Fast

**Cons:**

- ❌ No versioning
- ❌ No collaboration
- ❌ Manual tracking

#### 13.3.2 MLflow Registry

```python
def _register_mlflow(run_id: str, model_name: str) -> str:
    """
    Register model in MLflow Model Registry.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    # Register model from MLflow run
    model_uri = f"runs:/{run_id}/best_model"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)

    log.info(f"Registered {model_name} version {mv.version}")

    # Transition to Staging
    client = MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=mv.version,
        stage="Staging",
        archive_existing_versions=False,
    )

    log.info(f"Model {model_name} v{mv.version} → Staging")

    return mv.version
```

**Model Stages:**

```mermaid
stateDiagram-v2
    [*] --> None: Register Model
    None --> Staging: Promote to Staging
    Staging --> Production: Promote to Production
    Staging --> Archived: Reject/Supersede
    Production --> Archived: Deprecate
    Production --> [*]: Active Deployment
```

**Stage Meanings:**

- **None**: Just registered, not reviewed
- **Staging**: Under test/validation
- **Production**: Serving real traffic
- **Archived**: No longer used

**Loading from Registry:**

```python
import mlflow.pyfunc

# Load latest production model
model = mlflow.pyfunc.load_model(
    model_uri=f"models:/{model_name}/Production"
)

# Use for inference
prediction = model.predict(data)
```

**Pros:**

- ✅ Version tracking
- ✅ Model lineage (which experiment?)
- ✅ Stage management
- ✅ Team collaboration

**Cons:**

- ❌ Requires MLflow server
- ❌ Additional infrastructure

#### 13.3.3 Azure ML Registry

```python
def _register_azure_ml(artifact_path: Path, model_name: str, export_format: str) -> Dict:
    """
    Register model in Azure ML Model Registry.
    """
    from azure.ai.ml import MLClient
    from azure.ai.ml.entities import Model
    from azure.identity import DefaultAzureCredential

    # Get Azure credentials from env
    subscription_id = os.getenv("AZURE_SUBSCRIPTION_ID")
    resource_group = os.getenv("AZURE_RESOURCE_GROUP")
    workspace_name = os.getenv("AZURE_ML_WORKSPACE")

    # Create ML client
    ml_client = MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace_name,
    )

    # Register model
    model = Model(
        path=str(artifact_path),
        name=model_name,
        description="Multimodal biometric fusion model",
        type=AssetTypes.CUSTOM_MODEL,
    )

    registered = ml_client.models.create_or_update(model)

    log.info(f"Registered in Azure ML: {registered.name} v{registered.version}")

    return {
        "registry": "azure_ml",
        "model_name": registered.name,
        "version": registered.version,
    }
```

**Azure ML Registry Benefits:**

- ✅ Integrated with Azure ecosystem
- ✅ Automated deployment to endpoints
- ✅ Model monitoring and drift detection
- ✅ Compliance and governance features
- ✅ Role-based access control (RBAC)

**Deploying from Azure ML:**

```bash
# Deploy to managed online endpoint
az ml online-endpoint create --name biometric-endpoint
az ml online-deployment create --endpoint biometric-endpoint \
    --model biometric-model:1 \
    --instance-type Standard_DS2_v2
```

---

## 14. MLflow Experiment Tracking

### 14.1 MLflow Architecture

```mermaid
graph TD
    A[Training Script] -->|Log params/metrics| B[MLflow Tracking Server]
    B -->|Store| C[(Backend Store<br/>SQLite/PostgreSQL)]
    B -->|Store| D[(Artifact Store<br/>Local/S3/Azure Blob)]

    E[Data Scientist] -->|View| F[MLflow UI<br/>localhost:5000]
    F -->|Query| B

    style B fill:#ffd700
    style F fill:#87ceeb
```

**Components:**

1. **Tracking API**: Log from Python code
2. **Backend Store**: Metadata (params, metrics) → Database
3. **Artifact Store**: Large files (models, plots) → Object storage
4. **UI**: Web interface for visualization

### 14.2 Tracking API Usage

#### 14.2.1 Basic Logging

```python
import mlflow

# Start a run
mlflow.start_run()

# Log parameters
mlflow.log_param("learning_rate", 0.001)
mlflow.log_param("batch_size", 32)
mlflow.log_param("optimizer", "Adam")

# Log metrics
for epoch in range(10):
    loss = train_one_epoch()
    accuracy = evaluate()

    mlflow.log_metric("loss", loss, step=epoch)
    mlflow.log_metric("accuracy", accuracy, step=epoch)

# Log artifacts
mlflow.log_artifact("confusion_matrix.png")
mlflow.log_artifact("model.pkl")

# End run
mlflow.end_run()
```

#### 14.2.2 Context Manager (Recommended)

```python
with mlflow.start_run():
    # Log params
    mlflow.log_params({
        "lr": 0.001,
        "batch_size": 32,
    })

    # Training...

    # Automatic end when exiting context
```

#### 14.2.3 Auto-logging (PyTorch)

```python
import mlflow.pytorch

# Enable auto-logging
mlflow.pytorch.autolog()

# Automatically logs:
# - Model architecture
# - Parameters
# - Metrics (if using Lightning)
# - Model artifacts

# Just train normally
training_loop()
```

### 14.3 MLflow UI

**Start UI:**

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

**Access**: `http://localhost:5000`

**Features:**

1. **Experiments List**: All experiments

2. **Runs Table**: All runs in experiment
   - Columns: Parameters, Metrics, Created Date
   - Filter/Search: Find specific runs
   - Sort: By metric value

3. **Run Detail Page**:
   - Parameters
   - Metrics (plots over time)
   - Artifacts (models, files)
   - Tags
   - Code version (Git commit)

4. **Compare Runs**:
   - Select multiple runs
   - Side-by-side comparison
   - Metric plots overlaid
   - Parameter differences highlighted

### 14.4 Querying Experiments

```python
from mlflow.tracking import MlflowClient

client = MlflowClient()

# Search runs
runs = client.search_runs(
    experiment_ids=["1"],
    filter_string="metrics.accuracy > 0.9",
    order_by=["metrics.accuracy DESC"],
    max_results=10,
)

for run in runs:
    print(f"Run ID: {run.info.run_id}")
    print(f"Accuracy: {run.data.metrics['accuracy']}")
    print(f"Params: {run.data.params}")
```

**Filter Syntax:**

```python
# Metrics
"metrics.accuracy > 0.9"
"metrics.loss < 0.5"

# Parameters
"params.lr = '0.001'"
"params.optimizer = 'Adam'"

# Multiple conditions
"metrics.accuracy > 0.9 AND params.lr = '0.001'"

# Artifacts
"attributes.run_name = 'my-run'"
```

---

## 15. Containerization with Docker

### 15.1 Dockerfile Breakdown

**File**: `Dockerfile`

```dockerfile
# ─── Build stage ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python packages
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ─── Runtime stage ────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy project source
COPY . .

ENV PYTHONPATH=/app

# Entrypoint script
COPY entrypoint.sh .
RUN chmod +x entrypoint.sh
ENTRYPOINT ["./entrypoint.sh"]
```

**Key Concepts:**

#### 15.1.1 Multi-Stage Builds

**Why?** Smaller final image!

```
Build Stage:       Runtime Stage:
- source code      - compiled code only
- compilers        - minimal runtime
- build tools
Total: 2GB         Total: 500MB
```

**How it works:**

```dockerfile
# Stage 1: Build
FROM python:3.11 AS builder
RUN pip install heavy-build-deps
RUN compile-stuff

# Stage 2: Runtime
FROM python:3.11-slim  # Smaller base
COPY --from=builder /compiled /app/  # Copy only compiled artifacts
```

#### 15.1.2 Layer Caching

Docker caches each instruction (layer):

```dockerfile
FROM python:3.11-slim      # Layer 1 (cached if no change)
COPY requirements.txt .    # Layer 2 (cached if file unchanged)
RUN pip install -r ...     # Layer 3 (cached if layer 2 cached)
COPY . .                   # Layer 4 (invalidated on any code change)
```

**Best Practice**: Copy dependencies first (rarely change), code last (changes often).

#### 15.1.3 `--no-cache-dir`

```dockerfile
RUN pip install --no-cache-dir -r requirements.txt
```

- Doesn't save pip cache in image
- Smaller image size
- Important for production images

#### 15.1.4 Cleanup

```dockerfile
RUN apt-get update && apt-get install -y pkg \
    && rm -rf /var/lib/apt/lists/*
```

- Install and cleanup in same layer
- Reduces image size
- Remove package lists (caches)

### 15.2 Docker Compose

**File**: `docker-compose.yml`

```yaml
version: "3.8"

services:
  train:
    build: .
    environment:
      - MLFLOW_TRACKING_URI=${MLFLOW_TRACKING_URI}
      - AZURE_STORAGE_CONNECTION_STRING=${AZURE_STORAGE_CONNECTION_STRING}
    command: train training.epochs=1 common.device=cpu
    volumes:
      - data:/app/data
      - outputs:/app/outputs

  serve:
    build: .
    ports:
      - "8000:8000"
    command: serve
    volumes:
      - outputs:/app/outputs
    depends_on:
      - train

  mlflow:
    image: ghcr.io/mlflow/mlflow:v2.9.2
    command: mlflow server --host 0.0.0.0 --backend-store-uri ./mlflow.db --default-artifact-root ./mlflow-artifacts --port 5000
    ports:
      - "5000:5000"
    volumes:
      - mlflow-artifacts:/mlflow-artifacts
      - mlflow-db:/mlflow.db

volumes:
  data:
  outputs:
  mlflow-db:
  mlflow-artifacts:
```

**Key Concepts:**

1. **Services**: Containers to run
   - `train`: Training pipeline
   - `serve`: FastAPI inference server
   - `mlflow`: MLflow tracking UI

2. **Volumes**: Persistent storage

   ```yaml
   volumes:
     - data:/app/data # Named volume
     - ./local:/app/local # Bind mount (local folder)
   ```

   - Persist data across container restarts
   - Share data between containers

3. **Ports**: Expose container ports

   ```yaml
   ports:
     - "8000:8000" # host:container
   ```

   - Access service from host machine
   - `localhost:8000` → Container port 8000

4. **Environment Variables**:

   ```yaml
   environment:
     - VAR=${VAR} # From .env file or shell
   ```

5. **Depends On**: Service dependencies
   ```yaml
   depends_on:
     - train
   ```

   - Start `train` before `serve`
   - Doesn't wait for readiness (just starts)

**Commands:**

```bash
# Build images
docker-compose build

# Start all services
docker-compose up

# Start specific service
docker-compose up train

# Run in background
docker-compose up -d

# View logs
docker-compose logs -f train

# Stop all services
docker-compose down

# Stop and remove volumes
docker-compose down -v
```

### 15.3 Entrypoint Script

**File**: `entrypoint.sh`

```bash
#!/bin/bash
set -e  # Exit on error

command=$1
shift  # Remove first argument

case "$command" in
    train)
        echo "Starting training pipeline..."
        python scripts/train.py "$@"
        ;;
    serve)
        echo "Starting inference server..."
        uvicorn scripts.serve:app --host 0.0.0.0 --port 8000
        ;;
    shell)
        exec /bin/bash
        ;;
    *)
        exec "$command" "$@"
        ;;
esac
```

**Usage:**

```bash
# Training
docker run myimage train training.epochs=10

# Serving
docker run myimage serve

# Interactive shell
docker run -it myimage shell
```

---

## 16. CI/CD Pipeline

### 16.1 Continuous Integration (CI)

**File**: `.github/workflows/ci.yml`

**Purpose**: Automatically test code on every push/PR.

```yaml
name: CI

on:
  push:
    branches: [main, development]
  pull_request:
    branches: [main, development]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.11"]

    steps:
      - uses: actions/checkout@v4

      - name: Set up Python ${{ matrix.python-version }}
        uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt
          pip install pytest pytest-cov ruff

      - name: Lint
        run: ruff check .

      - name: Test with pytest
        run: pytest tests/ -v --cov=src --cov-report=xml --cov-report=term-missing

      - name: Upload coverage
        uses: codecov/codecov-action@v4
```

**Breakdown:**

1. **Triggers** (`on:`):
   - `push`: When code is pushed
   - `pull_request`: When PR is opened/updated
   - Branches: Only on `main` and `development`

2. **Jobs**: Units of work
   - `test`: Run tests

3. **Runner**: Environment
   - `ubuntu-latest`: GitHub-hosted Linux VM

4. **Steps**: Sequential actions
   - Checkout code
   - Setup Python
   - Install dependencies
   - Run linter
   - Run tests
   - Upload coverage report

**What CI Checks:**

✅ Code quality (linting)
✅ Test pass
✅ Code coverage
✅ No breaking changes

**Benefits:**

- Catch bugs early
- Enforce code standards
- Prevent bad code from merging

### 16.2 Continuous Deployment (CD)

**File**: `.github/workflows/cd.yml`

**Purpose**: Automatically build and publish Docker images on release.

```yaml
name: CD

on:
  push:
    tags: ["v*.*.*"] # Trigger on version tags (v1.0.0)
  workflow_dispatch: # Manual trigger

permissions:
  contents: write
  packages: write

jobs:
  docker:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Docker meta
        id: meta
        uses: docker/metadata-action@v5
        with:
          images: ghcr.io/${{ github.repository }}
          tags: |
            type=ref,event=branch
            type=ref,event=pr
            type=semver,pattern={{version}}
            type=semver,pattern={{major}}.{{minor}}

      - name: Login to GHCR
        uses: docker/login-action@v3
        with:
          registry: ghcr.io
          username: ${{ github.repository_owner }}
          password: ${{ secrets.GITHUB_TOKEN }}

      - name: Build and push
        uses: docker/build-push-action@v6
        with:
          context: .
          push: true
          tags: ${{ steps.meta.outputs.tags }}
          labels: ${{ steps.meta.outputs.labels }}
          cache-from: type=gha
          cache-to: type=gha,mode=max
```

**Deployment Flow:**

```mermaid
sequenceDiagram
    participant Dev as Developer
    participant Git as GitHub
    participant CI as CI Pipeline
    participant GHCR as GitHub Container Registry
    participant Prod as Production

    Dev->>Git: Push tag v1.0.0
    Git->>CI: Trigger CD workflow
    CI->>CI: Build Docker image
    CI->>GHCR: Push image
    GHCR->>Prod: Deploy (manual or auto)
```

**Semantic Versioning:**

Tags follow `v{major}.{minor}.{patch}`:

- `v1.0.0`: Initial release
- `v1.0.1`: Bug fix (patch)
- `v1.1.0`: New feature (minor)
- `v2.0.0`: Breaking change (major)

**Creating Release:**

```bash
# Tag commit
git tag -a v1.0.0 -m "Release version 1.0.0"

# Push tag
git push origin v1.0.0

# GitHub Actions automatically:
# 1. Builds Docker image
# 2. Pushes to ghcr.io/user/repo:v1.0.0
# 3. Also pushes :1.0, :1, :latest tags
```

### 16.3 GitHub Container Registry

**Pull Image:**

```bash
# Public image
docker pull ghcr.io/username/repo:v1.0.0

# Private image (requires auth)
echo $GITHUB_TOKEN | docker login ghcr.io -u username --password-stdin
docker pull ghcr.io/username/private-repo:latest
```

**Use in Production:**

```yaml
# docker-compose.yml or Kubernetes
services:
  app:
    image: ghcr.io/username/bosch-mlops:v1.0.0
```

---

## 17. Azure Cloud Integration

### 17.1 Azure Services Overview

```mermaid
graph TD
    subgraph Azure Cloud
        A[Azure Blob Storage<br/>Raw Data]
        B[Azure Key Vault<br/>Secrets]
        C[Azure Container Registry<br/>Docker Images]
        D[Azure ML Workspace<br/>Training & Registry]
        E[Azure ML Compute<br/>GPU Clusters]
        F[Azure ML Endpoints<br/>Model Serving]
    end

    G[Local Development] -->|Upload data| A
    G -->|Store secrets| B
    G -->|Push image| C
    D -->|Read data| A
    D -->|Read secrets| B
    D -->|Pull image| C
    D -->|Submit job| E
    E -->|Train model| D
    D -->|Deploy| F

    style D fill:#ffd700
```

### 17.2 Azure ML Job Submission

**File**: `infra/azure/aml_ray_job.yaml`

```yaml
$schema: https://azuremlschemas.azureedge.net/latest/commandJob.schema.json

type: command
code: ../.. # Root directory
command: >
  python scripts/train.py
  ray_cluster=azure
  data_ingestion.source=azure_blob
  training.epochs=50

environment:
  image: mcr.microsoft.com/azureml/openmpi4.1.0-cuda11.8-cudnn8-ubuntu22.04
  conda_file: environment.yml

compute: azureml:gpu-cluster

distribution:
  type: ray
  worker_count: 4

resources:
  instance_type: Standard_NC6s_v3
```

**Key Fields:**

1. **`type: command`**: Run a command
2. **`code`**: Source code directory
3. **`command`**: What to execute
4. **`environment`**: Docker image + conda env
5. **`compute`**: Which cluster to use
6. **`distribution`**: Ray configuration
7. **`resources`**: VM type (GPU: NC6s_v3)

**Submitting:**

```bash
az ml job create --file infra/azure/aml_ray_job.yaml
```

**What Happens:**

1. Azure ML creates VMs (1 head + 4 workers = 5 total)
2. Downloads code from GitHub/Azure Repos
3. Sets up Ray cluster
4. Runs training script
5. Logs metrics to MLflow (built-in)
6. Saves model to Azure ML Model Registry
7. Deallocates VMs when done

### 17.3 Authentication

**DefaultAzureCredential** tries these methods in order:

1. **Environment variables**:

   ```bash
   AZURE_CLIENT_ID=...
   AZURE_TENANT_ID=...
   AZURE_CLIENT_SECRET=...
   ```

2. **Azure CLI** (local development):

   ```bash
   az login
   # Now DefaultAzureCredential() works
   ```

3. **Managed Identity** (Azure VM/Container):
   - Automatically configured
   - No credentials needed in code!

4. **Visual Studio Code Azure Plugin**

**Best Practices:**

- ✅ Local: Use `az login`
- ✅ CI/CD: Use Service Principal (env vars)
- ✅ Azure: Use Managed Identity
- ❌ Never hardcode credentials in code!

---

## 18. Testing Strategy

### 18.1 Test Pyramid

```mermaid
graph TD
    A[Unit Tests<br/>Fast, Many<br/>Test Individual Functions]
    B[Integration Tests<br/>Medium Speed<br/>Test Component Interactions]
    C[End-to-End Tests<br/>Slow, Few<br/>Test Full Pipeline]

    A --> B --> C

    style A fill:#d4edda
    style B fill:#fff9c4
    style C fill:#f8d7da
```

**This Project:**

- ✅ Unit Tests: Model shapes, data loading
- ⚠️ Integration Tests: Could add
- ✅ E2E Test: Dry-run validation

### 18.2 Test Structure

```
tests/
├── __init__.py
├── conftest.py             # Shared fixtures
├── test_model.py           # Model architecture tests
├── test_data_ingestion.py  # Data ingestion tests
└── test_preprocessing.py   # Preprocessing tests
```

### 18.3 Example Tests

**File**: `tests/test_model.py`

```python
import pytest
import torch
from src.models.biometric_model import BiometricFusionModel

@pytest.fixture
def dummy_inputs():
    """Create dummy inputs for testing"""
    il = torch.randn(2, 1, 64, 64)
    ir = torch.randn(2, 1, 64, 64)
    fp = torch.randn(2, 3, 128, 128)
    return il, ir, fp

def test_model_forward_pass(dummy_inputs):
    """Test that model forward pass works"""
    il, ir, fp = dummy_inputs
    model = BiometricFusionModel(num_classes=45)
    model.eval()

    with torch.no_grad():
        logits = model(il, ir, fp)

    # Check output shape
    assert logits.shape == (2, 45)

    # Check outputs are reasonable
    assert not torch.isnan(logits).any()
    assert not torch.isinf(logits).any()

def test_model_training_mode():
    """Test that dropout works in training mode"""
    il = torch.randn(4, 1, 64, 64)
    ir = torch.randn(4, 1, 64, 64)
    fp = torch.randn(4, 3, 128, 128)

    model = BiometricFusionModel(num_classes=45)

    # Training mode
    model.train()
    out1 = model(il, ir, fp)
    out2 = model(il, ir, fp)

    # Outputs should differ (due to dropout randomness)
    assert not torch.allclose(out1, out2)

    # Eval mode
    model.eval()
    out1 = model(il, ir, fp)
    out2 = model(il, ir, fp)

    # Outputs should be identical
    assert torch.allclose(out1, out2)
```

**Key Testing Concepts:**

1. **Fixtures** (`@pytest.fixture`):
   - Reusable test data
   - Setup/teardown logic
   - Dependency injection

2. **Assertions**:
   - `assert condition`: Test passes if True
   - Descriptive messages: `assert x == y, f"Expected {y}, got {x}"`

3. **Parametrize** (testing multiple cases):
   ```python
   @pytest.mark.parametrize("num_classes", [2, 5, 45, 100])
   def test_different_class_counts(num_classes):
       model = BiometricFusionModel(num_classes=num_classes)
       # Test...
   ```

### 18.4 Running Tests

```bash
# All tests
pytest tests/

# Specific file
pytest tests/test_model.py

# Specific test
pytest tests/test_model.py::test_model_forward_pass

# Verbose output
pytest tests/ -v

# Show print statements
pytest tests/ -s

# Coverage report
pytest tests/ --cov=src --cov-report=html

# Fast fail (stop on first failure)
pytest tests/ -x

# Parallel execution (faster)
pytest tests/ -n 4  # 4 workers
```

### 18.5 Coverage

**What is Coverage?**

Percentage of code executed by tests.

```python
def add(a, b):
    if a < 0:              # Line 2
        return 0           # Line 3 (not covered)
    return a + b           # Line 4

# Test
def test_add():
    assert add(1, 2) == 3  # Covers lines 2, 4
    # Line 3 never executed! 66% coverage
```

**Goal**: 80%+ coverage for production code.

**View Report:**

```bash
pytest --cov=src --cov-report=html
# Open htmlcov/index.html in browser
```

Shows:

- Which lines executed
- Which branches taken
- Missing coverage (red)

---

## 19. Utility Modules

### 19.1 Logger (`src/utils/logger.py`)

**Purpose**: Structured, pretty logging.

```python
from src.utils.logger import log

log.info("Training started")
log.warning("Low memory")
log.error("Failed to load data")
log.debug("Batch shape: (32, 3, 224, 224)")
```

**Features:**

- Rich formatting (colors, formatting)
- File logging (`outputs/logs/pipeline.log`)
- Timestamps
- Different log levels

**Log Levels:**

```python
DEBUG: Detailed info (usually off)
INFO: General info ← Default
WARNING: Something unusual
ERROR: Failure, but continuing
CRITICAL: Severe failure, stopping
```

### 19.2 Hydra Config (`src/utils/hydra_config.py`)

**Purpose**: Helper functions for Hydra configs.

```python
from src.utils.hydra_config import load_config

# Load config without Hydra decorator
cfg = load_config(config_path="configs", config_name="defaults")
```

### 19.3 Ray Cluster (`src/utils/ray_cluster.py`)

**Purpose**: Initialize Ray based on environment.

```python
from src.utils.ray_cluster import init_ray

# Automatically detect and initialize Ray
init_ray(cfg.ray_cluster)

# Works for:
# - Local (laptop)
# - Remote cluster
# - Azure ML
# - Kubernetes (KubeRay)
```

**Why Abstraction?**

Same code works everywhere:

- Development: Local laptop
- Testing: Small cluster
- Production: Azure ML GPU cluster

---

## 20. Running the Pipeline

### 20.1 Quick Start (Local)

```bash
# 1. Setup environment
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Set PYTHONPATH
export PYTHONPATH=.

# 3. Download data (if needed)
python scripts/download_data.py

# 4. Run training (quick test)
python scripts/train.py training.epochs=2 training.batch_size=4

# 5. View MLflow results
mlflow ui
# Open http://localhost:5000
```

### 20.2 Docker Run

```bash
# Build image
docker build -t biometric-mlops .

# Run training
docker run biometric-mlops train training.epochs=5

# Run with GPU
docker run --gpus all biometric-mlops train training.epochs=50
```

### 20.3 Docker Compose

```bash
# Start all services
docker-compose up

# Specific service
docker-compose up train

# Background mode
docker-compose up -d mlflow
```

### 20.4 Azure ML

```bash
# Login
az login

# Set subscription
az account set --subscription "My Subscription"

# Submit job
az ml job create --file infra/azure/aml_ray_job.yaml

# View job
az ml job show --name <job-name>

# Stream logs
az ml job stream --name <job-name>
```

---

## 21. Common Issues and Troubleshooting

### 21.1 Installation Issues

**Problem**: `pip install` fails with compilation errors

**Solutions:**

```bash
# Use pre-built wheels
pip install torch --index-url https://download.pytorch.org/whl/cpu

# Or use conda (better for ML packages)
conda install pytorch torchvision -c pytorch
```

---

**Problem**: Ray fails to initialize

**Solution:**

```python
# Check Ray status
import ray
ray.init()  # Should show cluster info

# If fails, try:
ray.init(ignore_reinit_error=True, include_dashboard=False)
```

### 21.2 Training Issues

**Problem**: CUDA out of memory

**Solutions:**

```bash
# Reduce batch size
python train.py training.batch_size=8  # Instead of 32

# Use gradient accumulation
# TODO: Add to trainer

# Use mixed precision
# TODO: Add to trainer
```

---

**Problem**: Loss is NaN

**Causes:**

- Learning rate too high
- Gradient explosion
- Bad data (NaN/Inf values)

**Solutions:**

```bash
# Reduce learning rate
python train.py training.lr=0.0001

# Gradient clipping (add to trainer):
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### 21.3 Data Issues

**Problem**: "No such file or directory"

**Solution:**

```bash
# Check paths relative to project root
cd /path/to/Bosch_MLOps_assignment
ls data/raw/fingerprint/  # Should show files

# Make sure PYTHONPATH is set
export PYTHONPATH=.
```

---

**Problem**: Azure Blob authentication fails

**Solution:**

```bash
# Login with Azure CLI
az login

# Or set environment variables
export AZURE_STORAGE_CONNECTION_STRING="..."

# Or use Managed Identity (in Azure)
```

### 21.4 Docker Issues

**Problem**: "Permission denied" on Docker socket

**Solution:**

```bash
# Linux: Add user to docker group
sudo usermod -aG docker $USER
# Log out and log back in

# Or use sudo
sudo docker build -t myimage .
```

---

**Problem**: Docker build is slow

**Solutions:**

```bash
# Use BuildKit (faster)
DOCKER_BUILDKIT=1 docker build -t myimage .

# Use cache
docker build --cache-from myimage:latest -t myimage .
```

---

## 22. Best Practices and Design Decisions

### 22.1 Code Organization

**✅ Do:**

- One class/function per file (mostly)
- Clear naming (`BiometricDataset`, not `Dataset1`)
- Docstrings for public APIs
- Type hints where helpful

**❌ Don't:**

- Giant files with everything
- Cryptic names (`x1`, `tmp`, `data2`)
- No documentation

### 22.2 Configuration Management

**✅ Do:**

- Use Hydra for all config
- CLI overrides for experiments
- Version control config files

**❌ Don't:**

- Hardcode parameters
- Magic numbers in code
- Environment variables for everything

### 22.3 Experiment Tracking

**✅ Do:**

- Log all hyperparameters
- Log metrics every epoch
- Save best model checkpoint
- Tag experiments meaningfully

**❌ Don't:**

- Train without logging
- Overwrite checkpoints
- Forget what you tried

### 22.4 Testing

**✅ Do:**

- Test critical paths
- Test error handling
- Use fixtures for setup
- Fast, focused tests

**❌ Don't:**

- Test framework code (PyTorch, Ray)
- Slow tests (no actual training)
- Flaky tests (random failures)

### 22.5 Docker

**✅ Do:**

- Multi-stage builds
- .dockerignore file
- Minimal base images
- Layer caching optimization

**❌ Don't:**

- `FROM ubuntu:latest` (too big)
- Copy unnecessary files
- Run as root user
- Install everything in one layer

### 22.6 Git

**✅ Do:**

- Meaningful commit messages
- Small, focused commits
- Branch for features
- .gitignore for generated files

**❌ Don't:**

- Commit secrets/credentials
- Commit large files (data, models)
- Commit outputs/logs

---

## 23. Learning Resources

### 23.1 Foundational Concepts

**Machine Learning:**

- [Fast.ai Practical Deep Learning](https://course.fast.ai/)
- [Andrew Ng's ML Course](https://www.coursera.org/learn/machine-learning)
- [StatQuest YouTube](https://www.youtube.com/c/joshstarmer)

**Deep Learning:**

- [Deep Learning Book (Goodfellow)](https://www.deeplearningbook.org/)
- [CS231n: CNNs](http://cs231n.stanford.edu/)
- [3Blue1Brown Neural Networks](https://www.youtube.com/watch?v=aircAruvnKk)

### 23.2 Frameworks & Tools

**PyTorch:**

- [Official Tutorials](https://pytorch.org/tutorials/)
- [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/)

**MLOps:**

- [MLOps Guide by Google](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning)
- [Made With ML](https://madewithml.com/)
- [Full Stack Deep Learning](https://fullstackdeeplearning.com/)

**Hydra:**

- [Official Docs](https://hydra.cc/docs/intro/)
- [Tutorial Videos](https://www.youtube.com/watch?v=tEsPyYnzt8s)

**Ray:**

- [Official Tutorials](https://docs.ray.io/en/latest/index.html)
- [Ray Summit Videos](https://www.anyscale.com/ray-summit-2023)

**Docker:**

- [Docker Get Started](https://docs.docker.com/get-started/)
- [Play with Docker](https://labs.play-with-docker.com/)

**Azure ML:**

- [Microsoft Learn](https://learn.microsoft.com/en-us/training/paths/build-ai-solutions-with-azure-ml-service/)
- [Azure ML Examples](https://github.com/Azure/azureml-examples)

### 23.3 Books

1. **"Deep Learning for Coders" (Jeremy Howard, Sylvain Gugger)**
   - Practical, code-first approach
   - PyTorch-based

2. **"Designing Machine Learning Systems" (Chip Huyen)**
   - Production ML systems
   - Real-world considerations

3. **"Machine Learning Engineering" (Andriy Burkov)**
   - End-to-end ML pipelines
   - Best practices

---

## 24. Interview Preparation Guide

### 24.1 System Design Questions

**Q: Design an MLOps pipeline for this biometric system.**

**Answer Structure:**

1. **Requirements**:
   - Data sources (local, cloud, streaming?)
   - Model update frequency
   - Latency requirements
   - Scale (users, queries/sec)

2. **Architecture**:

   ```
   Data → Ingestion → Preprocessing → Training → Registry → Deployment
   ```

3. **Components**:
   - Data: Azure Blob, versioning
   - Training: Azure ML, scheduled retraining
   - Registry: MLflow or Azure ML
   - Deployment: Azure ML endpoints, auto-scaling
   - Monitoring: Azure Monitor, data drift detection

4. **Trade-offs**:
   - Accuracy vs Latency
   - Cost vs Performance
   - Simplicity vs Flexibility

---

**Q: How would you scale this to millions of users?**

**Answer:**

1. **Data Pipeline**:
   - Distributed storage (ADLS Gen2)
   - Parallel ingestion (Spark, Ray)
   - Data partitioning by user/date

2. **Training**:
   - Distributed training (DDP, Ray Train)
   - GPU clusters (Azure ML, Kubernetes)
   - Incremental learning (don't retrain from scratch)

3. **Inference**:
   - Model serving (FastAPI, TensorFlow Serving)
   - Load balancing
   - Caching frequent predictions
   - Batch predictions for non-real-time

4. **Monitoring**:
   - Latency tracking
   - Data drift detection
   - Model performance metrics
   - Cost monitoring

### 24.2 Technical Deep Dives

**Q: Explain the multimodal fusion architecture.**

**Answer:**

1. **Input**: 3 modalities (fingerprint, 2 irises)

2. **Feature Extractors**:
   - Iris: Lightweight CNN (custom, 64×64 grayscale)
   - Fingerprint: MobileNetV2 (pretrained, 128×128 RGB)
   - Output: Fixed-length embeddings (128-d, 256-d)

3. **Fusion Strategy**:
   - Late fusion: Concatenate embeddings
   - Alternatives: Early fusion (concat inputs), Attention fusion

4. **Classifier**:
   - MLP: 512 → 128 → 45 classes
   - Dropout for regularization

5. **Why This Design?**:
   - Separate extractors: Different modalities need adapted different architectures
   - Weight sharing for irises: They're similar, reduces parameters
   - Pretrained backbone: Transfer learning, faster convergence
   - Late fusion: Flexible, interpretable

---

**Q: How does Ray speed up preprocessing?**

**Answer:**

1. **Problem**: Sequential preprocessing is slow
   - 100 images × 1 sec = 100 seconds

2. **Ray Solution**:
   - Parallelize across CPUs
   - 100 images / 4 CPUs = 25 seconds

3. **Implementation**:

   ```python
   @ray.remote
   def process_one(image):
       # Process single image
       return processed

   # Launch all tasks
   futures = [process_one.remote(img) for img in images]
   results = ray.get(futures)  # Collect results
   ```

4. **Key Features**:
   - Object store: Efficient data sharing
   - Task scheduling: Automatic load balancing
   - Fault tolerance: Retry failed tasks
   - Scales to clusters: Same code, more machines

---

**Q: Explain the training loop.**

**Answer:**

1. **Outer Loop**: Iterate over epochs
2. **Inner Loop**: Iterate over batches
3. **Steps Per Batch**:

   ```python
   # Forward pass
   outputs = model(inputs)
   loss = criterion(outputs, labels)

   # Backward pass
   optimizer.zero_grad()
   loss.backward()

   # Update weights
   optimizer.step()
   ```

4. **Validation**:
   - After each epoch
   - No gradient computation (`torch.no_grad()`)
   - Calculate metrics (accuracy)

5. **Checkpointing**:
   - Save when validation improves
   - Resume training if interrupted

---

### 24.3 MLOps Concepts

**Q: What is model drift? How would you detect it?**

**Answer:**

**Model Drift Types:**

1. **Data Drift**: Input distribution changes
   - Example: New fingerprint scanner (different resolution)

2. **Concept Drift**: Input-output relationship changes
   - Example: Users age, their biometrics change

**Detection:**

1. **Statistical Tests**:
   - Compare production data distribution to training data
   - KS test, PSI (Population Stability Index)

2. **Model Performance**:
   - Track accuracy over time
   - Segment by user groups, time periods

3. **Data Quality**:
   - Missing values increase
   - Out-of-range values
   - Schema changes

**Mitigation:**

1. **Retraining**:
   - Scheduled (weekly/monthly)
   - Triggered (accuracy drops below threshold)

2. **Online Learning**:
   - Incremental updates with new data

3. **A/B Testing**:
   - Test new model on subset of traffic

---

**Q: How do you ensure reproducibility?**

**Answer:**

1. **Code Versioning**:
   - Git (track all code changes)
   - Tag releases

2. **Data Versioning**:
   - DVC (Data Version Control)
   - Azure Blob with versioning enabled

3. **Environment**:
   - Docker (exact dependencies)
   - requirements.txt with pinned versions

4. **Random Seeds**:

   ```python
   torch.manual_seed(42)
   np.random.seed(42)
   ```

5. **Configuration**:
   - Hydra (track all hyperparameters)
   - Log config with each experiment

6. **Experiment Tracking**:
   - MLflow (log params, metrics, artifacts)
   - Link Git commit to experiment

**Reproducibility Checklist:**
✅ Code version (Git SHA)
✅ Data version (Blob version ID)
✅ Dependencies (requirements.txt)
✅ Random seed
✅ Hyperparameters (logged in MLflow)
✅ Hardware (CPU/GPU specs)

---

## 25. Conclusion

### 25.1 What You've Learned

You now understand:

1. **MLOps Principles**:
   - Automated pipelines
   - Experiment tracking
   - Model versioning
   - CI/CD for ML

2. **Technical Stack**:
   - PyTorch (deep learning)
   - Ray (distributed computing)
   - Hydra (configuration)
   - MLflow (experiment tracking)
   - Docker (containerization)
   - Azure (cloud deployment)

3. **Software Engineering**:
   - Modular architecture
   - Testing strategies
   - Git workflows
   - Design patterns

4. **Production ML**:
   - Data pipelines
   - Model serving
   - Monitoring
   - Scaling

### 25.2 Next Steps

**To Deepen Knowledge:**

1. **Hands-On Practice**:
   - Modify this project
   - Add new features (data augmentation, new models)
   - Deploy to cloud

2. **Study Advanced Topics**:
   - Distributed training (DDP, FSDP)
   - Model optimization (quantization, pruning)
   - Advanced monitoring (Prometheus, Grafana)
   - Feature stores

3. **Build Projects**:
   - Different domain (NLP, computer vision)
   - End-to-end system
   - Production deployment

4. **Certifications**:
   - Azure AI Engineer Associate
   - MLOps Specialization (Coursera)

### 25.3 Key Takeaways

**For Beginners:**

- MLOps is DevOps for ML
- Reproducibility is critical
- Start simple, add complexity gradually
- Test, test, test!

**For Interviews:**

- Understand system design trade-offs
- Explain architectural decisions
- Know scaling strategies
- Practice coding problems

**For Production:**

- Monitoring is essential
- Automate everything
- Plan for failure
- Document decisions

---

## Appendix: Quick Reference

### A. Common Commands

```bash
# Setup
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=.

# Training
python scripts/train.py                          # Default
python scripts/train.py training.epochs=10       # Override
python scripts/train.py --cfg job                # View config

# Testing
pytest tests/ -v                                 # All tests
pytest tests/test_model.py -v                    # Specific file
pytest tests/ --cov=src --cov-report=html        # With coverage

# MLflow
mlflow ui                                        # Start UI
mlflow ui --port 5000                            # Custom port
mlflow server --backend-store-uri postgresql://...  # Production

# Docker
docker build -t myimage .                        # Build
docker run myimage train epochs=5                # Run
docker-compose up                                # Compose

# Azure
az login                                         # Login
az ml job create --file job.yaml                 # Submit job
az ml model list                                 # List models
az ml endpoint create --name my-endpoint         # Create endpoint

# Git
git add .                                        # Stage changes
git commit -m "message"                          # Commit
git push origin main                             # Push
git tag -a v1.0.0 -m "Release"                   # Tag
```

### B. File Paths

```
├── configs/defaults.yaml          # Root config
├── src/
│   ├── data_ingestion/blob_reader.py
│   ├── pre_processing/ray_preprocessor.py
│   ├── feature_eng/fusion.py
│   ├── models/biometric_model.py
│   ├── training/trainer.py
│   └── post_processing/exporter.py
├── scripts/train.py               # Main entry point
├── tests/test_*.py                # Tests
├── Dockerfile                     # Docker image
├── docker-compose.yml             # Multi-container
└── .github/workflows/ci.yml       # CI/CD
```

### C. Model Shapes

```python
# Inputs
iris_left:  [B, 1, 64, 64]    # Grayscale
iris_right: [B, 1, 64, 64]
fingerprint: [B, 3, 128, 128]  # RGB

# Embeddings
iris_emb:   [B, 128]
fp_emb:     [B, 256]
fused:      [B, 512]

# Output
logits:     [B, 45]  # 45 classes
```

---

**End of Comprehensive Guide**

---

This guide has covered everything from absolute basics to production deployment. You should now be able to:

- ✅ Explain every component of the project
- ✅ Modify and extend the codebase
- ✅ Deploy to production
- ✅ Answer interview questions confidently
- ✅ Teach others about MLOps

Good luck! 🚀
