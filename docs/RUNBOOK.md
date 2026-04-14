# Runbook — Multimodal Biometric Recognition MLOps

> A line-by-line technical reference for every module, config, and workflow in
> this repository. Use this as the first stop for on-call diagnosis, onboarding,
> interview prep, and code review.

---

## Table of Contents

1. [Repository Map](#1-repository-map)
2. [Environment Setup](#2-environment-setup)
3. [Hydra Configuration System](#3-hydra-configuration-system)
4. [Stage 1 — Data Ingestion](#4-stage-1--data-ingestion)
5. [Stage 2 — Pre-processing (Ray)](#5-stage-2--pre-processing-ray)
6. [Stage 3 — Feature Engineering](#6-stage-3--feature-engineering)
7. [Stage 4 — Training](#7-stage-4--training)
8. [Stage 5 — Post-processing & Model Registry](#8-stage-5--post-processing--model-registry)
9. [Model Architecture](#9-model-architecture)
10. [Ray Cluster Management](#10-ray-cluster-management)
11. [MLflow Tracking & Staging](#11-mlflow-tracking--staging)
12. [Azure Key Vault Integration](#12-azure-key-vault-integration)
13. [Infrastructure (infra/azure/)](#13-infrastructure-infraazure)
14. [CI Pipeline (.github/workflows/ci.yml)](#14-ci-pipeline-githubworkflowsciyml)
15. [CD Pipeline (.github/workflows/cd.yml)](#15-cd-pipeline-githubworkflowscdyml)
16. [Tests](#16-tests)
17. [Secrets & Environment Variables Reference](#17-secrets--environment-variables-reference)
18. [Common Runbook Scenarios](#18-common-runbook-scenarios)
19. [Performance & Scalability Notes](#19-performance--scalability-notes)
20. [Learning Resources](#20-learning-resources)

---

## 1. Repository Map

```
Bosch_MLOps_assignment/
│
├── scripts/
│   ├── train.py              # Pipeline orchestrator — runs all 5 stages
│   └── download_data.py      # Kaggle dataset download helper
│
├── src/
│   ├── __init__.py
│   ├── data_ingestion/
│   │   └── blob_reader.py    # Stage 1: local/Azure discovery + pairing
│   ├── pre_processing/
│   │   └── ray_preprocessor.py  # Stage 2: Ray-parallel transforms
│   ├── feature_eng/
│   │   └── fusion.py         # Stage 3: BiometricDataset + DataLoader factory
│   ├── models/
│   │   └── biometric_model.py   # IrisNet, FingerprintNet, BiometricFusionModel
│   ├── training/
│   │   └── trainer.py        # Stage 4: training loop + MLflow
│   ├── post_processing/
│   │   └── exporter.py       # Stage 5: export (TorchScript/ONNX) + registry
│   └── utils/
│       ├── logger.py          # Rich + file logging setup
│       ├── hydra_config.py    # Hydra/KeyVault helpers
│       ├── keyvault_client.py # Azure Key Vault secret resolver
│       └── ray_cluster.py     # Ray init (local / remote / azure_ml / kuberay)
│
├── configs/
│   ├── defaults.yaml          # Hydra composition root
│   ├── data_ingestion/default.yaml
│   ├── pre_processing/default.yaml
│   ├── feature_eng/default.yaml
│   ├── training/default.yaml
│   ├── post_processing/default.yaml
│   └── ray_cluster/
│       ├── local.yaml         # Ray on current machine
│       └── azure.yaml         # Ray inside Azure ML job
│
├── tests/
│   ├── test_model.py          # Shape contracts for all model components
│   ├── test_data_ingestion.py # Local ingestion logic unit tests
│   └── test_preprocessing.py  # Preprocessing pipeline unit tests
│
├── infra/
│   └── azure/
│       └── aml_ray_job.yaml   # Azure ML job submission spec (IaC)
│
├── docs/
│   ├── architecture.md        # Mermaid architecture diagrams
│   └── RUNBOOK.md             # ← this file
│
├── Dockerfile                 # Multi-stage build (builder + runtime)
├── requirements.txt
├── .gitignore
└── .github/
    └── workflows/
        ├── ci.yml             # Lint + test + dry-run on every push/PR
        └── cd.yml             # Docker build + publish + GitHub Release on tag
```

---

## 2. Environment Setup

### 2.1 Python version

Python **3.10 or 3.11** required. 3.11 is the CI target.

### 2.2 Create a virtual environment

```bash
# recommended — uv is significantly faster than pip for large ML dependencies
uv venv .venv --python 3.11
source .venv/bin/activate     # Linux / macOS
# .venv\Scripts\activate      # Windows PowerShell

# or with standard venv
python -m venv .venv
```

### 2.3 Install dependencies

```bash
uv pip install -r requirements.txt
# or
pip install -r requirements.txt
```

### 2.4 PYTHONPATH

Scripts import from `src/` directly. Set PYTHONPATH before running:

```bash
export PYTHONPATH=.          # Linux / macOS
$env:PYTHONPATH = '.'        # Windows PowerShell
```

### 2.5 Key dependencies explained

| Package                  | Purpose                                   | Why chosen                                               |
| ------------------------ | ----------------------------------------- | -------------------------------------------------------- |
| `torch>=2.0`             | Training, model definition                | Best ecosystem for custom architectures                  |
| `torchvision>=0.15`      | ResNet18 pretrained weights               | ImageNet backbone for iris/fp                            |
| `hydra-core>=1.3`        | Config composition + CLI overrides        | Avoids argparse boilerplate, supports structured configs |
| `ray[data]>=2.10`        | Parallel preprocessing                    | Scales to multi-node without code change                 |
| `pyarrow>=14`            | Parquet manifest I/O                      | Columnar, fast random access, language-agnostic          |
| `mlflow>=2.9`            | Experiment tracking + model registry      | Open-source, Azure ML native integration                 |
| `azure-storage-blob`     | Azure Blob/ADLS read                      | Official Microsoft SDK                                   |
| `azure-identity`         | Managed Identity / Service Principal auth | No hardcoded credentials                                 |
| `azure-keyvault-secrets` | Secret resolution at runtime              | OWASP Vault pattern                                      |
| `azure-ai-ml>=1.14`      | Azure ML SDK v2 (model registry)          | Required for `model_registry: azure_ml`                  |
| `omegaconf>=2.3`         | Structured config type-checking           | Ships with Hydra                                         |
| `rich>=13.7`             | Pretty console output                     | Used by `logger.py` and `train.py` console               |
| `scikit-learn>=1.3`      | `accuracy_score` in trainer               | Avoids re-implementing metric                            |
| `pillow>=10`             | PIL image open in Dataset                 | Image I/O                                                |
| `accelerate>=0.24`       | Multi-GPU / mixed precision helpers       | Optional future DDP path                                 |
| `wandb>=0.16`            | Optional W&B tracking (not wired yet)     | Listed for extension                                     |

---

## 3. Hydra Configuration System

**Entry point:** `configs/defaults.yaml`

Hydra is a framework that assembles configuration from multiple YAML files and
injects it into the decorated `main(cfg: DictConfig)` function.

### 3.1 How the defaults list works

```yaml
# configs/defaults.yaml
defaults:
  - data_ingestion: default # loads configs/data_ingestion/default.yaml
  - pre_processing: default # loads configs/pre_processing/default.yaml
  - feature_eng: default
  - training: default
  - post_processing: default
  - ray_cluster: local # <- switch to 'azure' for cloud GPU
  - _self_ # merges the keys below AFTER config groups
```

`_self_` at the end means anything defined directly in `defaults.yaml` (e.g.
`common:`, `mlflow:`) overrides what the config groups set — important for
cross-cutting concerns like `seed` and `device`.

### 3.2 CLI overrides

Any config key can be overridden without changing files:

```bash
# Override single values
python scripts/train.py training.epochs=10 training.lr=0.0001

# Switch the entire ray_cluster group to azure profile
python scripts/train.py ray_cluster=azure data_ingestion.source=azure_blob

# Dry-run (validates config and exits — no pipeline execution)
python scripts/train.py common.dry_run=true

# Inspect resolved config
python scripts/train.py --cfg job
```

### 3.3 Config key reference

| Config path                        | Default                           | Effect                                         |
| ---------------------------------- | --------------------------------- | ---------------------------------------------- |
| `common.seed`                      | `42`                              | `torch.manual_seed` + CUDA seed                |
| `common.device`                    | `cuda`                            | `model.to(device)` in trainer                  |
| `common.dry_run`                   | `false`                           | Exit after config print if `true`              |
| `common.num_workers`               | `8`                               | DataLoader worker count                        |
| `mlflow.tracking_uri`              | `""`                              | MLflow server; empty = local `mlruns/`         |
| `data_ingestion.source`            | `local`                           | `local` \| `azure_blob`                        |
| `data_ingestion.local_path`        | `data/raw`                        | Base dir for local discovery                   |
| `data_ingestion.azure.account_url` | `${keyvault:storage_account_url}` | Resolved at runtime from Key Vault             |
| `data_ingestion.azure.container`   | `multimodal-data`                 | Blob container name                            |
| `pre_processing.output_dir`        | `data/processed`                  | Parquet manifest destination                   |
| `pre_processing.image_size`        | `[224, 224]`                      | Resize target for transforms                   |
| `training.epochs`                  | `50`                              | Full training epochs                           |
| `training.lr`                      | `0.001`                           | AdamW learning rate                            |
| `training.batch_size`              | `32`                              | DataLoader batch size                          |
| `training.num_classes`             | `2`                               | Number of identity classes                     |
| `training.model_name`              | `BiometricFusionModel`            | MLflow/Azure ML registry name                  |
| `training.model_registry`          | `local`                           | `local` \| `mlflow` \| `azure_ml`              |
| `post_processing.export_format`    | `torchscript`                     | `torchscript` \| `onnx`                        |
| `ray_cluster.mode`                 | `local`                           | `local` \| `remote` \| `azure_ml` \| `kuberay` |
| `ray_cluster.num_cpus`             | `4`                               | CPU reservation for local mode                 |
| `ray_cluster.object_store_memory`  | `2 GB`                            | Ray plasma store size                          |

### 3.4 `${keyvault:secret_name}` interpolation

Hydra's OmegaConf supports custom resolvers via `OmegaConf.register_new_resolver`.
The `${keyvault:...}` pattern in the configs is a **placeholder** resolved at
runtime by `src/utils/keyvault_client.py` (see §12). If Key Vault is not
configured, a fallback chain applies:

1. `keyvault_resolver` resolves `cfg.azure.account_url` by calling `get_secret()`
2. If `keyvault_resolver` is `None` (never initialised), the raw interpolation
   string is passed through — the Azure SDK will fail with a meaningful error.

---

## 4. Stage 1 — Data Ingestion

**File:** `src/data_ingestion/blob_reader.py`  
**Called by:** `scripts/train.py` Stage 1  
**Input:** `cfg.data_ingestion` (OmegaConf node)  
**Output:** `List[Dict[str, str]]` — the canonical **record schema**

### 4.1 Record schema (contract across all stages)

```python
{
    "id":                "<sample_stem>",   # e.g. "001"
    "iris_path":         "<path-or-uri>",   # local path or azure://container/...
    "fingerprint_path":  "<path-or-uri>",
    "split":             "train"            # "train" | "val" | "test"
}
```

### 4.2 `ingest_data(cfg)` — routing logic

```
source=local      →  _ingest_local(cfg.local_path)
source=azure_blob →  resolve account_url from KeyVault → _ingest_blob(url, container)
else              →  raises ValueError
→ _merge_with_metadata(records)   # enriches from metadata.parquet if present
```

### 4.3 `_ingest_local(local_path)`

- Scans `<local_path>/iris/*.jpg` and `<local_path>/fingerprint/*.jpg`
- Pairs by **filename stem** equality (`001.jpg` ↔ `001.jpg`)
- Missing directories return `[]` with a warning — no exception
- All paths stored as plain strings (not `Path` objects) for JSON/parquet compat

**Expected folder structure:**

```
data/raw/
├── iris/
│   ├── 001.jpg
│   └── 002.jpg
└── fingerprint/
    ├── 001.jpg
    └── 002.jpg
```

### 4.4 `_ingest_blob(account_url, container)`

- Uses `DefaultAzureCredential` (Managed Identity > Environment > CLI chain)
- Lists blobs under `iris/` and `fingerprint/` prefixes
- Computes paired set via Python `set.intersection`
- Returns Azure URIs: `azure://<container>/iris/<id>.jpg` — not downloaded here
- Azure SDK import is guarded with `HAS_AZURE` flag; if `azure-storage-blob`
  is not installed, `azure_blob` source raises `ValueError`

### 4.5 `_merge_with_metadata(records)`

- Checks for `data/processed/metadata.parquet` — if absent, returns records unchanged
- Reads parquet → dict keyed by `id`
- Merges `split` field if metadata has a non-null value
- Writes `data/processed/ingested_manifest.parquet` (traceability side-effect)

---

## 5. Stage 2 — Pre-processing (Ray)

**File:** `src/pre_processing/ray_preprocessor.py`  
**Called by:** `scripts/train.py` Stage 2  
**Input:** `List[Dict]` from Stage 1, `output_dir` string  
**Output:** metadata `dict` + `processed_manifest.parquet`

### 5.1 Ray task model

```python
@ray.remote
def _process_one(sample: Dict) -> Dict:
    # placeholder — extend with PIL/OpenCV transforms
    return {**sample, "status": "processed"}
```

`@ray.remote` registers the function as a Ray **task** (stateless, distributed).
Calling `_process_one.remote(r)` returns a **future** (ObjectRef).
`ray.get(futures)` blocks until all tasks complete and returns results.

### 5.2 `preprocess_pipeline(records, output_dir, use_ray)`

```
use_ray=True  AND records non-empty:
    ray.init() if not already running
    launch [_process_one.remote(r) for r in records]
    ray.get(futures)   # collect results

use_ray=False OR records empty:
    [_process_one_local(r) for r in records]   # sequential, no Ray

→ write PyArrow Table to <output_dir>/processed_manifest.parquet
→ return metadata dict
```

**Why PyArrow parquet?**
Parquet is a columnar format — reading one column (e.g., `iris_path`) without
loading all data is O(1). It's faster than CSV for large manifests and is
interoperable with Spark, Pandas, and Ray.

### 5.3 Extending transforms

Replace `_process_one` body with actual PIL/OpenCV operations:

```python
@ray.remote
def _process_one(sample):
    from PIL import Image
    img = Image.open(sample["iris_path"]).resize((224, 224))
    # ... save to output path, update record
    return {**sample, "status": "processed"}
```

---

## 6. Stage 3 — Feature Engineering

**File:** `src/feature_eng/fusion.py`  
**Called by:** `scripts/train.py` Stage 3 and `BiometricTrainer.run()`  
**Input:** `processed_manifest.parquet` path  
**Output:** `{"train": DataLoader, "val": DataLoader}`

### 6.1 `BiometricDataset`

A `torch.utils.data.Dataset` subclass that:

1. Reads the parquet manifest with PyArrow → converts to Pandas DataFrame
2. Filters rows by `split` column
3. Assigns a placeholder label `0` to all rows (extend to load real labels)
4. Applies default transforms derived from ImageNet statistics:
   - `Resize(224, 224)` → `ToTensor()` → `Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])`
5. `__getitem__` opens images with PIL, applies transforms, returns dict:
   ```python
   {"iris_img": Tensor[3,224,224], "fingerprint_img": Tensor[3,224,224], "label": LongTensor}
   ```

**Why ImageNet normalisation for biometric images?**
The ResNet18 backbones are pretrained on ImageNet. Feeding inputs that match
ImageNet statistics (mean/std) ensures the pretrained feature extractors operate
in their trained distribution, which accelerates convergence.

### 6.2 `create_dataloaders(manifest_path, batch_size, num_workers, split_ratios)`

```
default split_ratios = {"train": 0.8, "val": 0.2}

BiometricDataset(manifest_path)        # loads all rows
random_split([train_size, val_size])   # reproducible with torch.manual_seed

DataLoader(train_ds, batch_size, shuffle=True,  num_workers, pin_memory=True)
DataLoader(val_ds,   batch_size, shuffle=False, num_workers, pin_memory=True)
```

**`pin_memory=True`** — allocates batches in pinned (page-locked) host memory so
`tensor.to(device)` is faster (avoids extra copy when DMA-transferring to GPU).

**`num_workers=8`** — spawns 8 worker processes to load data in parallel.
Increasing beyond 8 may cause OOM on machines with < 32 GB RAM.

**Known limitation:** `BiometricDataset` reads from `manifest_path.parent` as its
`root_dir`, so `iris_path` / `fingerprint_path` in the parquet are expected to be
relative to that directory. Local paths from `_ingest_local` are absolute —
this means `root_dir / absolute_path` will silently give wrong paths.
**Fix:** ensure recorder stores relative paths or use absolute path resolution.

---

## 7. Stage 4 — Training

**File:** `src/training/trainer.py`  
**Class:** `BiometricTrainer`

### 7.1 `run()` walkthrough

```
1. Read config: epochs, lr, batch_size, num_workers, device, num_classes
2. create_dataloaders(manifest_path, ...)
3. build_model(num_classes) → BiometricFusionModel.to(device)
   self._last_model = model   # exposed to Stage 5 exporter
4. optimizer = AdamW(model.parameters(), lr=lr)
5. criterion = CrossEntropyLoss()
6. torch.backends.cudnn.deterministic = True   (reproducibility)
7. mlflow.set_tracking_uri(MLFLOW_TRACKING_URI env)  if set
8. mlflow.set_experiment("biometric_training")
9. with mlflow.start_run() as active_run:
       mlflow.log_params(...)
       for epoch in range(epochs):
           model.train()
           for batch in train_loader:
               forward → loss → backward → optimizer.step()
               throughput = batch_size / batch_time   (samples/sec)
           accuracy_score(targets, predictions)   # sklearn
           model.eval()
           for batch in val_loader: no_grad()
           mlflow.log_metric(...) per epoch
           if val_acc > best_val_acc:
               torch.save(model.state_dict(), checkpoint_dir/best_model_epochN.pth)
               mlflow.pytorch.log_model(model, "best_model")
       run_id = active_run.info.run_id
10. return TrainResult(status, epochs, run_id, metrics)
```

### 7.2 `TrainResult` dataclass

```python
@dataclass
class TrainResult:
    status: str               # "success"
    epochs: int               # actual epochs run
    metrics: Dict[str, Any]   # best_val_acc, overall_throughput, avg losses
    run_id: str = ""          # MLflow run_id; consumed by Stage 5
```

### 7.3 `self._last_model`

Set to the `model` instance before the training loop begins. Accessed by
`scripts/train.py` Stage 5:

```python
post_summary = export_and_register(model=trainer._last_model, ...)
```

This is an intentional design shortcut. A production alternative would be to
return the model from `run()` directly.

### 7.4 Reproducibility settings

| Setting             | Code                                        | Why                                                             |
| ------------------- | ------------------------------------------- | --------------------------------------------------------------- |
| Global seed         | `torch.manual_seed(seed)` in `train.py`     | Affects weight init, data shuffle                               |
| CUDA seed           | `torch.cuda.manual_seed_all(seed)`          | Affects cuDNN random ops                                        |
| Deterministic cuDNN | `torch.backends.cudnn.deterministic = True` | Avoids non-deterministic conv algorithms                        |
| Disable benchmark   | `torch.backends.cudnn.benchmark = False`    | `benchmark=True` picks fastest algo per run = non-deterministic |

**Trade-off:** `deterministic=True + benchmark=False` can be 10–30% slower than
the non-deterministic default. Acceptable for research; disable for production
inference.

---

## 8. Stage 5 — Post-processing & Model Registry

**File:** `src/post_processing/exporter.py`  
**Entry point:** `export_and_register(model, cfg, run_id, model_name)`

### 8.1 Export formats

**TorchScript (default)**

```python
torch.jit.trace(model, (dummy_iris, dummy_fp))
torch.jit.save(scripted, "outputs/exports/model.torchscript.pt")
```

`trace` records all tensor operations for the given dummy input.
Requires consistent input shapes at inference time.
Self-contained — no Python interpreter needed to load.

**ONNX**

```python
torch.onnx.export(model, (dummy_iris, dummy_fp), "model.onnx",
    dynamic_axes={"iris_img": {0: "batch"}, ...}, opset_version=17)
```

Cross-framework format (TensorRT, ONNXRuntime, Azure ML deployments).
`dynamic_axes` enables variable batch size at inference.
`opset_version=17` is the newest stable as of PyTorch 2.x.

### 8.2 Registry routing

```
cfg.training.model_registry
    ├── "local"    → log path, return summary dict (no registry call)
    ├── "mlflow"   → mlflow.register_model(f"runs:/{run_id}/best_model", model_name)
    │                MlflowClient.transition_model_version_stage(..., "Staging")
    └── "azure_ml" → MLClient.models.create_or_update(Model(path=artifact_path))
                     Uses AZURE_SUBSCRIPTION_ID, AZURE_RESOURCE_GROUP, AZURE_ML_WORKSPACE env vars
```

### 8.3 MLflow staging details

After `register_model()`:

- Every registration creates a new **version number** (incremental integer)
- `transition_model_version_stage(name, version, stage="Staging")` moves it to
  the **Staging** lane in the Model Registry
- Promotion to **Production** is a manual step (or automated via a CD gate that
  checks metric thresholds against `best_val_acc`)
- `archive_existing_versions=False` keeps prior Staging versions visible

```bash
# Manual promotion to Production via MLflow CLI
mlflow models transition-model-version-stage \
  --model-name BiometricFusionModel \
  --version 3 \
  --stage Production
```

---

## 9. Model Architecture

**File:** `src/models/biometric_model.py`

### 9.1 Component overview

```
IrisNet(nn.Module)
    resnet18(pretrained) → remove last 2 layers (avgpool + fc)
    → AdaptiveAvgPool2d(1) → flatten → Linear(512, 256)
    output: Tensor[B, 256]

FingerprintNet(nn.Module)
    same architecture as IrisNet
    output: Tensor[B, 256]

BiometricFusionModel(nn.Module)
    iris_img → IrisNet  → iris_emb   [B, 256]
    fp_img   → FpNet    → fp_emb     [B, 256]
    fused = torch.cat([iris_emb, fp_emb], dim=1)  →  [B, 512]
    classifier: Linear(512, 256) → ReLU → Dropout(0.3) → Linear(256, num_classes)
    output: logits [B, num_classes]
```

### 9.2 `build_model(num_classes, checkpoint_path)`

Factory function:

- Creates `BiometricFusionModel(num_classes=num_classes)`
- If `checkpoint_path` is given:
  - Loads state dict with `torch.load(path, map_location="cpu")`
  - Handles checkpoints wrapped in `{"state_dict": ...}` dicts (MLflow format)
  - Uses `strict=False` so partial checkpoints (fine-tuning) load without error

### 9.3 `return_embeddings` mode

```python
logits, fused = model(iris, fp, return_embeddings=True)
```

Returns the 512-d fused embedding alongside logits — useful for retrieval,
clustering, or downstream embedding analysis without re-running the backbone.

### 9.4 Why ResNet18?

- Lightweight enough for rapid iteration (11M parameters vs 25M for ResNet50)
- Pretrained on ImageNet — strong generic visual features
- `ResNet18_Weights.DEFAULT` is the torchvision v2 API (avoids deprecation warning)
- The backbone is truncated at the second-to-last block (`children()[:-2]`)
  preserving spatial feature maps before global pooling, then custom pooling
  and projection produce the 256-d embedding

---

## 10. Ray Cluster Management

**File:** `src/utils/ray_cluster.py`  
**Called by:** `scripts/train.py` after dry_run check

### 10.1 Mode routing

| Mode       | When to use                             | How it connects                                      |
| ---------- | --------------------------------------- | ---------------------------------------------------- |
| `local`    | Dev / CI / single machine               | `ray.init(num_cpus=N, ...)`                          |
| `remote`   | Self-hosted Ray cluster (any cloud)     | `ray.init(address="ray://host:10001")`               |
| `azure_ml` | Inside an AML job with ray_distribution | `ray.init(address=os.getenv("RAY_ADDRESS", "auto"))` |
| `kuberay`  | KubeRay on AKS                          | `ray.init(address="ray://ray-head-svc:10001")`       |

### 10.2 `init_ray(cfg)` is idempotent

`ray.is_initialized()` is checked first — safe to call multiple times without
re-initialising. This matters because `ray_preprocessor.py` also calls
`ray.init(ignore_reinit_error=True)` internally.

### 10.3 Switching to Azure GPU

1. Change `ray_cluster=azure` in the CLI or `defaults.yaml`
2. Set `data_ingestion.source=azure_blob`
3. Submit via Azure ML:
   ```bash
   az ml job create -f infra/azure/aml_ray_job.yaml \
     --workspace-name <ws> --resource-group <rg>
   ```
4. Azure ML provisions the GPU compute cluster (scales from 0), installs the
   Docker image from ACR, injects `RAY_ADDRESS`, and runs the job command.

---

## 11. MLflow Tracking & Staging

### 11.1 Experiment structure

Experiment name: **`biometric_training`** (set in `trainer.py`)

Each `python scripts/train.py` invocation creates one MLflow **run** containing:

| Logged item                                    | What                                                      | When                  |
| ---------------------------------------------- | --------------------------------------------------------- | --------------------- |
| `log_params`                                   | epochs, lr, batch_size, num_workers, device, dataset_size | Run start             |
| `log_metric("train_loss_epoch_N")`             | Training loss per epoch                                   | Per epoch             |
| `log_metric("val_loss_epoch_N")`               | Validation loss per epoch                                 | Per epoch             |
| `log_metric("train_acc_epoch_N")`              | Training accuracy per epoch                               | Per epoch             |
| `log_metric("val_acc_epoch_N")`                | Validation accuracy per epoch                             | Per epoch             |
| `log_metric("overall_throughput_samples_sec")` | Global training throughput                                | Run end               |
| `log_model(model, "best_model")`               | PyTorch model artifact                                    | When val_acc improves |

### 11.2 Tracking URI configuration

Priority order:

1. `MLFLOW_TRACKING_URI` environment variable (set before running)
2. Falls back to local `mlruns/` directory in the working directory

```bash
# Remote tracking server
export MLFLOW_TRACKING_URI=http://mlflow-server:5000

# Azure ML built-in tracking (inside an AML job)
export MLFLOW_TRACKING_URI=azureml

# Launch local UI
mlflow ui --port 5000
```

### 11.3 Model Registry stages

```
Logged artifact → Registered (version N) → Staging → Production → Archived
```

- Registration happens in `exporter.py` `_register_mlflow()`
- Auto-transition to **Staging** occurs immediately after registration
- **Production** requires manual promotion or an automated gate
- Each version is immutable — promoting does not change the artifact

### 11.4 Load a registered model for inference

```python
import mlflow.pytorch

# Load from Staging
model = mlflow.pytorch.load_model("models:/BiometricFusionModel/Staging")

# Load specific version
model = mlflow.pytorch.load_model("models:/BiometricFusionModel/3")

# Load from run artifact directly
model = mlflow.pytorch.load_model("runs:/abc123/best_model")
```

---

## 12. Azure Key Vault Integration

**File:** `src/utils/keyvault_client.py`

### 12.1 `KeyVaultResolver` class

```python
class KeyVaultResolver:
    def __init__(self, vault_url=None):
        self.vault_url = vault_url or os.getenv("KEYVAULT_URL")
        self.credential = DefaultAzureCredential()  # auth chain below
        self.client = SecretClient(vault_url, credential) if vault_url else None
```

### 12.2 `DefaultAzureCredential` authentication chain

Tries each in order — first success wins:

1. **Environment** (`AZURE_CLIENT_ID`, `AZURE_CLIENT_SECRET`, `AZURE_TENANT_ID`)
2. **Workload Identity** (Kubernetes with federated credentials)
3. **Managed Identity** (Azure VM / Azure ML compute)
4. **Azure CLI** (`az login`)
5. **Visual Studio Code** credentials
6. **Azure PowerShell** credentials

For local development, `az login` is the simplest approach.
For production (AML jobs, AKS), Managed Identity requires no credentials at all.

### 12.3 `resolve_interpolation(value, cfg)`

Called by `blob_reader.py` when `cfg.azure.account_url` starts with `${keyvault:`:

```python
# Input:  "${keyvault:storage_account_url}"
# Output: "https://myaccount.blob.core.windows.net"
secret_name = value.split(":")[1].rstrip("}")  # → "storage_account_url"
return client.get_secret(secret_name).value
```

### 12.4 Setting up Key Vault locally

```bash
# Create Key Vault
az keyvault create --name <kv-name> --resource-group <rg> --location eastus

# Store the storage account URL
az keyvault secret set --vault-name <kv-name> \
  --name storage-account-url \
  --value "https://<account>.blob.core.windows.net"

# Grant yourself access
az keyvault set-policy --name <kv-name> \
  --upn $(az account show --query user.name -o tsv) \
  --secret-permissions get list

# Set env var for local resolution
export KEYVAULT_URL=https://<kv-name>.vault.azure.net/
```

---

## 13. Infrastructure (`infra/azure/`)

### 13.1 `infra/azure/aml_ray_job.yaml`

An **Azure ML Command Job** specification in the SDK v2 YAML format.
This file is the IaC definition for submitting a distributed GPU training job.
It is **not** documentation — it is an operational artifact that lives alongside
other deployment configs.

**Key sections:**

| Section                                                         | Key                   | Meaning                                      |
| --------------------------------------------------------------- | --------------------- | -------------------------------------------- |
| `compute`                                                       | `azureml:gpu-cluster` | Name of the AmlCompute cluster resource      |
| `environment.build.path`                                        | `..`                  | Dockerfile is in the repo root               |
| `distribution.type`                                             | `ray`                 | Enables AML Ray runtime integration          |
| `distribution.port`                                             | `6379`                | Ray head gRPC port                           |
| `distribution.head_node_additional_ray_start_params.num-gpus`   | `"1"`                 | GPUs for head node                           |
| `distribution.worker_node_additional_ray_start_params.num-gpus` | `"1"`                 | GPUs per worker                              |
| `resources.instance_count`                                      | `2`                   | Minimum head + workers (autoscale adds more) |
| `inputs.epochs`                                                 | `50`                  | Overridable at submission                    |
| `inputs.model_registry`                                         | `azure_ml`            | Registry target                              |
| `outputs.checkpoints`                                           | ADLS path             | Mounted writable Azure storage               |
| `environment_variables.MLFLOW_TRACKING_URI`                     | `azureml`             | Uses AML's built-in experiment tracking      |

**Submission:**

```bash
az ml job create -f infra/azure/aml_ray_job.yaml \
  --workspace-name <workspace> \
  --resource-group <resource-group> \
  --set inputs.epochs=100 inputs.model_registry=azure_ml
```

**GPU compute cluster creation (one-time):**

```bash
az ml compute create \
  --name gpu-cluster \
  --type AmlCompute \
  --size Standard_NC6s_v3 \
  --min-instances 0 \
  --max-instances 4 \
  --workspace-name <ws> \
  --resource-group <rg>
```

`min-instances 0` means the cluster scales to zero when idle — no cost at rest.

---

## 14. CI Pipeline (`.github/workflows/ci.yml`)

Triggers on every push to `main` / `develop` and on every PR targeting those branches.

### 14.1 Job setup

Runs a single `lint-test` job on **Python 3.11** and `ubuntu-latest`.
The previous multi-version matrix (`3.10` + `3.11`) was consolidated to reduce CI runtime.

### 14.2 Steps

| Step         | Command                                                         | Purpose                                                  |
| ------------ | --------------------------------------------------------------- | -------------------------------------------------------- |
| Cache pip    | `actions/cache@v4`                                              | Restores `~/.cache/pip` from prior run                   |
| Install deps | `pip install -r requirements.txt && pip install ruff pytest`    | Full env including dev tools                             |
| Lint         | `ruff check .`                                                  | Fast Rust-based linter (replaces flake8+isort+pyupgrade) |
| Unit tests   | `pytest tests/ -v --tb=short`                                   | All tests in `tests/`                                    |
| Dry-run      | `python scripts/train.py training.epochs=1 common.dry_run=true` | Validates Hydra config wiring end-to-end                 |

### 14.3 Cache key

```yaml
key: ${{ runner.os }}-pip-3.11-${{ hashFiles('requirements.txt') }}
```

`hashFiles('requirements.txt')` ensures the cache is invalidated whenever
dependencies change.

### 14.4 How to enable CI (one-time repo setup)

CI runs automatically once the workflow file exists in `.github/workflows/ci.yml`
and the repository is hosted on GitHub. No additional configuration is needed
for public repos. For **private repos**:

1. Go to **Settings → Actions → General** in the GitHub repository.
2. Under _Actions permissions_, select **Allow all actions and reusable workflows**
   (or restrict to specific actions if your organisation requires it).
3. Under _Workflow permissions_, enable **Read and write permissions** if the
   workflow needs to push (not required for CI-only).
4. Click **Save**.

The workflow file is already committed — CI activates on the next push.

### 14.5 Trigger conditions

| Event          | Branches          | What runs                             |
| -------------- | ----------------- | ------------------------------------- |
| `push`         | `main`, `develop` | Full lint + test + dry-run            |
| `pull_request` | `main`, `develop` | Same — blocks merge if any step fails |

To add a branch to CI coverage, add it to the `branches` list in `ci.yml`:

```yaml
on:
  push:
    branches: [main, develop, feature/*]
```

### 14.6 Run CI locally before pushing

Replicating CI locally catches failures before they reach GitHub:

```bash
# 1. Install the same tools CI uses
pip install ruff pytest

# 2. Run the linter (same command as CI)
ruff check .

# Fix auto-fixable issues
ruff check . --fix

# 3. Run all tests (same command as CI)
PYTHONPATH=. pytest tests/ -v --tb=short

# 4. Run the dry-run validation (same command as CI)
PYTHONPATH=. python scripts/train.py \
  training.epochs=1 \
  data_ingestion.source=local \
  common.dry_run=true
```

### 14.7 Manually trigger CI

CI cannot be manually dispatched (it has no `workflow_dispatch` trigger by
design — it is event-driven). To force a run:

```bash
# Empty commit to trigger push event
git commit --allow-empty -m "ci: trigger lint and test"
git push
```

Alternatively, re-run a failed job from the GitHub Actions UI:
**Actions tab → select the run → Re-run jobs → Re-run failed jobs**.

### 14.8 Monitoring and debugging CI failures

1. **Actions tab** in the GitHub repo shows all runs with pass/fail badges.
2. Click a failed run → expand the failing step to see full stdout/stderr.
3. Common failure patterns:

| Failure message                              | Likely cause                    | Fix                                                                                         |
| -------------------------------------------- | ------------------------------- | ------------------------------------------------------------------------------------------- | ---------------------------- |
| `ModuleNotFoundError: No module named 'src'` | `PYTHONPATH` not set            | The `env: PYTHONPATH: .` block is present in `ci.yml` — check indentation                   |
| `ruff: error: ...`                           | Lint violation                  | Run `ruff check . --fix` locally, commit the result                                         |
| `FAILED tests/test_model.py::test_...`       | Test assertion fails            | Run test locally with `-s` flag to see print output: `pytest tests/test_model.py -s -v`     |
| `hydra.errors.MissingMandatoryValue`         | Config key missing              | A required config key was added without a default — add it to the relevant `configs/*.yaml` |
| `pip install` timeout / network error        | Transient GitHub infrastructure | Re-run the job from the UI                                                                  | (`.github/workflows/cd.yml`) |

Triggers on **semver tags** (`v*.*.*`) or manual `workflow_dispatch`.

---

## 15. CD Pipeline (`.github/workflows/cd.yml`)

The CD workflow builds a Docker image, pushes it to the GitHub Container Registry (`ghcr.io`), and optionally deploys it to Azure ML.  
It is triggered by semver tags (`v*.*.*`) or a manual `workflow_dispatch`.

### 15.1 Jobs

**1. `build-and-push`**

- Logs into `ghcr.io` with `GITHUB_TOKEN` (no additional secret needed)
- Uses `docker/metadata-action` to generate image tags:
  - `v1.2.3` (semver)
  - `1.2` (major.minor)
  - `sha-abc1234` (commit SHA)
  - `latest` (only when pushing to `main`)
- Multi-layer Docker build cache via `type=gha` (GitHub Actions cache)
- Outputs: `image_digest`, `image_tags`

**2. `validate`**

- Installs dependencies on a clean runner
- Runs a Python snippet verifying `build_model()` instantiates correctly
- Runs the Hydra dry-run to confirm the packaged config is valid

**3. `release`** (tag-triggered only)

- Uses `softprops/action-gh-release@v2` with `generate_release_notes: true`
- Auto-extracts release notes from merged PR descriptions / commit messages
- Attaches Docker pull instructions to the release body

### 15.2 Tagging to trigger a release

```bash
git tag v1.0.0
git push origin v1.0.0
```

### 15.3 Docker image layout

```dockerfile
FROM python:3.11-slim AS builder
# install build deps, compile C extensions

FROM python:3.11-slim AS runtime
# copy only compiled site-packages from builder
# ENTRYPOINT ["python", "scripts/train.py"]
```

Multi-stage build reduces final image size by excluding compilers and build tools.
`ENTRYPOINT` allows Hydra overrides as Docker `CMD`:

```bash
docker run ghcr.io/<org>/<repo>:v1.0.0 training.epochs=5
```

### 15.4 How to enable CD (one-time repo setup)

**GitHub Container Registry (ghcr.io) permissions:**

1. Go to **Settings → Actions → General → Workflow permissions**.
2. Select **Read and write permissions** — this lets the `GITHUB_TOKEN` push
   to ghcr.io without any additional secrets.
3. Click **Save**.

**Package visibility (first push creates the package as private by default):**

4. After the first successful CD run, go to your GitHub profile/org →
   **Packages** → find `biometric-mlops` → **Package settings**.
5. Under _Danger Zone_, change visibility to **Public** if you want the image
   pull-able without authentication.

No other secrets are needed for CD — `GITHUB_TOKEN` is injected automatically
by GitHub Actions for every workflow run.

### 15.5 Manually trigger CD

**Via `workflow_dispatch` (UI or CLI):**

The CD workflow has `workflow_dispatch` enabled. Trigger it without a tag:

```bash
# GitHub CLI
gh workflow run cd.yml --field environment=staging

# Or from the UI:
# Actions tab → "CD Pipeline" → "Run workflow" → select environment → Run
```

**Via semver tag (standard release flow):**

```bash
# Ensure you are on the commit to release
git checkout main
git pull

# Create and push the tag
git tag v1.2.0 -m "Release v1.2.0"
git push origin v1.2.0

# CD starts automatically — monitor at:
# https://github.com/<org>/<repo>/actions
```

**Delete a tag if you need to re-run (e.g. a bad push):**

```bash
git tag -d v1.2.0                    # delete locally
git push origin --delete v1.2.0      # delete from remote
# Fix the issue, then re-tag
git tag v1.2.0 -m "Release v1.2.0 (fixed)"
git push origin v1.2.0
```

### 15.6 Monitoring and debugging CD failures

**Viewing Docker image builds:**

```bash
# List images in ghcr.io after a successful push
gh api /user/packages/container/biometric-mlops/versions --jq '.[].metadata.container.tags'

# Pull and inspect the image locally
docker pull ghcr.io/<org>/<repo>:v1.2.0
docker run --rm --entrypoint python ghcr.io/<org>/<repo>:v1.2.0 \
  -c "from src.models.biometric_model import build_model; print('OK')"
```

**Common CD failure patterns:**

| Failure                                                          | Likely cause                                                  | Fix                                                                                                   |
| ---------------------------------------------------------------- | ------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------- |
| `denied: permission_denied` on `docker push`                     | Workflow permissions not set to read/write                    | See §15.4 step 1–2                                                                                    |
| `Error: buildx failed with: ERROR [builder ...] RUN pip install` | Package in `requirements.txt` not resolvable or network issue | Check the exact package version; retry or pin to a known-good version                                 |
| `validate` job fails — model assertion error                     | Code change broke model instantiation                         | Check `src/models/biometric_model.py` — run `build_model()` locally                                   |
| `release` job fails — `Resource not accessible by integration`   | `contents: write` permission missing                          | The `release` job already declares `permissions: contents: write` — check the indentation in `cd.yml` |
| Tag push triggers CD but `build-and-push` skips                  | Tag doesn't match `v*.*.*` pattern                            | Use semver: `v1.0.0`, not `1.0.0` or `release-1.0`                                                    |

---

## 16. Tests

Unit tests live in `tests/` and are run automatically in CI (`pytest tests/ -v --tb=short`).

### 16.1 `tests/test_model.py`

| Test                                    | Validates                                                |
| --------------------------------------- | -------------------------------------------------------- |
| `test_iris_net_output_shape`            | IrisNet outputs `[B, 256]`                               |
| `test_fingerprint_net_output_shape`     | FingerprintNet outputs `[B, 256]`                        |
| `test_fusion_model_logits_shape`        | BiometricFusionModel outputs `[B, 2]`                    |
| `test_fusion_model_num_classes`         | Factory creates correct output dim for 2, 5, 100 classes |
| `test_return_embeddings`                | `return_embeddings=True` returns `(logits, [B, 512])`    |
| `test_build_model_factory`              | `build_model()` creates a model with >0 parameters       |
| `test_build_model_checkpoint_not_found` | Missing checkpoint path raises an exception              |

### 16.2 `tests/test_data_ingestion.py`

| Test                                  | Validates                                  |
| ------------------------------------- | ------------------------------------------ |
| `test_ingest_local_empty_dirs`        | Empty dirs → empty list, no exception      |
| `test_ingest_local_paired`            | 3 pairs → 3 records with correct IDs       |
| `test_ingest_local_record_schema`     | All required keys present, `split="train"` |
| `test_ingest_local_no_match`          | Unmatched stems → no records               |
| `test_ingest_local_partial_match`     | Only matched pairs returned                |
| `test_ingest_local_missing_dirs`      | No iris/fp dirs → empty list               |
| `test_ingest_local_paths_are_strings` | Paths stored as `str`, not `Path`          |

### 16.3 `tests/test_preprocessing.py`

| Test                                       | Validates                                    |
| ------------------------------------------ | -------------------------------------------- |
| `test_process_one_local_output_keys`       | All required keys in output                  |
| `test_process_one_local_values_preserved`  | Input values pass through unchanged          |
| `test_process_one_local_default_split`     | Missing `split` key defaults to `"train"`    |
| `test_preprocess_pipeline_local_empty`     | 0 records → empty parquet written            |
| `test_preprocess_pipeline_local_multiple`  | 5 records → 5-row parquet + correct metadata |
| `test_preprocess_pipeline_manifest_schema` | Parquet has `id`, `status`, `split` columns  |

### 16.4 Running tests

```bash
# All tests
PYTHONPATH=. pytest tests/ -v --tb=short

# Single module
PYTHONPATH=. pytest tests/test_model.py -v

# With coverage
PYTHONPATH=. pytest tests/ --cov=src --cov-report=term-missing
```

---

## 17. Secrets & Environment Variables Reference

| Variable                | Required for                | Where set                       | Notes                                  |
| ----------------------- | --------------------------- | ------------------------------- | -------------------------------------- |
| `MLFLOW_TRACKING_URI`   | Remote MLflow tracking      | Shell / AML job env             | Empty = local `mlruns/`                |
| `KEYVAULT_URL`          | Key Vault secret resolution | Shell / AML job env             | e.g. `https://<name>.vault.azure.net/` |
| `KAGGLE_USERNAME`       | `download_data.py`          | `~/.kaggle/kaggle.json`         | Kaggle CLI credential                  |
| `KAGGLE_KEY`            | `download_data.py`          | `~/.kaggle/kaggle.json`         | Kaggle API key                         |
| `KAGGLE_DATASET_SLUG`   | `download_data.py`          | Shell (optional)                | Overrides default slug                 |
| `DATA_RAW_DIR`          | `download_data.py`          | Shell (optional)                | Overrides `data/raw`                   |
| `RAY_ADDRESS`           | Ray remote / azure_ml mode  | AML runtime (auto-injected)     | e.g. `ray://host:10001`                |
| `AZURE_SUBSCRIPTION_ID` | Azure ML model registry     | Shell / AML managed identity    |                                        |
| `AZURE_RESOURCE_GROUP`  | Azure ML model registry     | Shell / AML managed identity    |                                        |
| `AZURE_ML_WORKSPACE`    | Azure ML model registry     | Shell / AML managed identity    |                                        |
| `AZURE_CLIENT_ID`       | Service Principal auth      | Shell / AML job env             | Required if not using Managed Identity |
| `AZURE_CLIENT_SECRET`   | Service Principal auth      | Shell / Key Vault ref           | **Never commit**                       |
| `AZURE_TENANT_ID`       | Service Principal auth      | Shell / AML job env             |                                        |
| `GITHUB_TOKEN`          | CD pipeline ghcr.io push    | Auto-injected by GitHub Actions | No manual setup needed                 |

---

## 18. Common Runbook Scenarios

### "I want to run everything locally on CPU"

```bash
export PYTHONPATH=.
python scripts/train.py common.device=cpu training.epochs=2 ray_cluster.num_cpus=2
```

### "Config validation only — don't run the pipeline"

```bash
PYTHONPATH=. python scripts/train.py common.dry_run=true
```

### "I added a new config key and Hydra crashes with 'Key not in struct'"

OmegaConf uses structural validation when `@dataclass`-based configs are used.
Since configs here are plain YAML (not structured), this is a Hydra version issue.
Add `# @package _global_` at the top of the YAML if needed, or check for typos.

### "Download the Kaggle dataset"

```bash
pip install kaggle
# Place your API token at ~/.kaggle/kaggle.json  (get from kaggle.com/settings)
PYTHONPATH=. python scripts/download_data.py
# or custom target:
KAGGLE_DATASET_SLUG=owner/another-dataset DATA_RAW_DIR=data/custom python scripts/download_data.py
```

### "Run the Azure ML GPU job"

```bash
# 1. Ensure Azure CLI is logged in
az login
az account set --subscription <subscription-id>

# 2. Build and push the Docker image (or let CD do it)
docker build -t <acr>.azurecr.io/biometric-mlops:latest .
az acr login --name <acr>
docker push <acr>.azurecr.io/biometric-mlops:latest

# 3. Edit infra/azure/aml_ray_job.yaml to reference your ACR image
# 4. Submit the job
az ml job create -f infra/azure/aml_ray_job.yaml \
  --workspace-name <ws> --resource-group <rg>

# 5. Stream logs
az ml job stream -n <job-name> --workspace-name <ws> --resource-group <rg>
```

### "MLflow UI shows no runs"

```bash
# Confirm tracking URI
echo $MLFLOW_TRACKING_URI
# If empty, runs go to ./mlruns/
ls mlruns/

# Launch local UI (from project root)
mlflow ui --backend-store-uri ./mlruns --port 5000
# Open http://localhost:5000
```

### "Promote a model from Staging to Production"

```python
from mlflow.tracking import MlflowClient
client = MlflowClient()
client.transition_model_version_stage(
    name="BiometricFusionModel",
    version="2",       # version to promote
    stage="Production",
    archive_existing_versions=True,  # archive previous Production
)
```

### "Run only the unit tests without installing heavy GPU dependencies"

Pytest will fail to import `torch` if it's not installed. For lightweight CI:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
PYTHONPATH=. pytest tests/ -v
```

### "Check if Ray is running and how many resources it sees"

```python
import ray
ray.init()
print(ray.cluster_resources())
# {'CPU': 8.0, 'memory': 16000000000.0, 'GPU': 1.0, ...}
```

---

## 19. Performance & Scalability Notes

### Preprocessing throughput

| Backend                          | Approx. throughput | When to use                     |
| -------------------------------- | ------------------ | ------------------------------- |
| Local (sequential)               | ~100–200 samples/s | < 5k samples, CI                |
| Ray local (4 CPU)                | ~400–800 samples/s | 5k–100k samples, single machine |
| Ray Azure ML (4 workers × 6 CPU) | ~2k–5k samples/s   | Production batch                |

Ray overhead dominates for very small datasets (< 500 samples) — the
`use_ray=False` fallback exists for this reason.

### DataLoader throughput

- `num_workers=8` optimal for 8-core machines; reduce if OOM
- `pin_memory=True` adds ~15% GPU transfer speed on PCIe systems
- For NFS / ADLS datasets, `num_workers` should match the network bandwidth
  (too many workers creates head-of-line blocking on network I/O)

### Training throughput

| Setup                          | Target                         |
| ------------------------------ | ------------------------------ |
| CPU only (ResNet18 fusion)     | ~10–20 samples/s               |
| Single V100 (Standard_NC6s_v3) | ~200–500 samples/s at batch=32 |
| Multi-GPU (DDP, not yet wired) | Near-linear scaling            |

**`throughput = batch_size / batch_time`** is logged per batch — inspect MLflow
to identify slow batches (usually the first few batches due to cuDNN warmup).

### Parquet vs CSV for manifests

Parquet:

- 10–100x smaller file size (columnar + snappy compression)
- Column projection (read only `iris_path`) is O(1)
- Schema enforcement prevents type bugs

CSV:

- Human-readable
- No schema
- Row-oriented; full file scan for each read

---

## 20. Learning Resources

### Python & Engineering

| Topic                                | Resource                                           |
| ------------------------------------ | -------------------------------------------------- |
| `dataclasses` module                 | https://docs.python.org/3/library/dataclasses.html |
| Type hints (PEP 526, 585)            | https://peps.python.org/pep-0526/                  |
| `pathlib.Path`                       | https://docs.python.org/3/library/pathlib.html     |
| `logging` best practices             | https://docs.python.org/3/howto/logging.html       |
| `from __future__ import annotations` | https://peps.python.org/pep-0563/                  |

### PyTorch

| Topic                                   | Resource                                                                          |
| --------------------------------------- | --------------------------------------------------------------------------------- |
| `nn.Module` + `forward()`               | https://pytorch.org/docs/stable/generated/torch.nn.Module.html                    |
| Custom `Dataset` + `DataLoader`         | https://pytorch.org/tutorials/beginner/data_loading_tutorial.html                 |
| `pin_memory`, `num_workers` tuning      | https://pytorch.org/docs/stable/data.html#memory-pinning                          |
| TorchScript (`torch.jit.trace`)         | https://pytorch.org/tutorials/beginner/Intro_to_TorchScript_tutorial.html         |
| ONNX export                             | https://pytorch.org/tutorials/advanced/super_resolution_with_onnxruntime.html     |
| `AdaptiveAvgPool2d`                     | https://pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool2d.html         |
| ResNet18 pretrained weights             | https://pytorch.org/vision/main/models/generated/torchvision.models.resnet18.html |
| Reproducibility guide                   | https://pytorch.org/docs/stable/notes/randomness.html                             |
| `torch.jit.trace` vs `torch.jit.script` | https://pytorch.org/docs/stable/jit.html                                          |

### Hydra + OmegaConf

| Topic                                | Resource                                                         |
| ------------------------------------ | ---------------------------------------------------------------- |
| Hydra quickstart                     | https://hydra.cc/docs/intro/                                     |
| Config groups                        | https://hydra.cc/docs/tutorials/structured_config/config_groups/ |
| CLI overrides syntax                 | https://hydra.cc/docs/advanced/override_grammar/basic/           |
| Custom resolvers (`${keyvault:...}`) | https://omegaconf.readthedocs.io/en/latest/custom_resolvers.html |
| `_self_` in defaults list            | https://hydra.cc/docs/advanced/defaults_list/                    |

### Ray

| Topic                       | Resource                                                                |
| --------------------------- | ----------------------------------------------------------------------- |
| Ray Core (tasks + actors)   | https://docs.ray.io/en/latest/ray-core/walkthrough.html                 |
| `@ray.remote` tasks         | https://docs.ray.io/en/latest/ray-core/tasks.html                       |
| `ray.init()` parameters     | https://docs.ray.io/en/latest/ray-core/api/doc/ray.init.html            |
| Ray on Kubernetes (KubeRay) | https://docs.ray.io/en/latest/cluster/kubernetes/index.html             |
| Ray on Azure ML             | https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-ray |

### MLflow

| Topic                       | Resource                                                                                                               |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------- |
| Quickstart                  | https://mlflow.org/docs/latest/getting-started/index.html                                                              |
| `log_params` / `log_metric` | https://mlflow.org/docs/latest/python_api/mlflow.html                                                                  |
| `mlflow.pytorch`            | https://mlflow.org/docs/latest/python_api/mlflow.pytorch.html                                                          |
| Model Registry concepts     | https://mlflow.org/docs/latest/model-registry.html                                                                     |
| Stage transitions           | https://mlflow.org/docs/latest/python_api/mlflow.client.html#mlflow.client.MlflowClient.transition_model_version_stage |
| Tracking server setup       | https://mlflow.org/docs/latest/tracking/server.html                                                                    |
| Azure ML MLflow integration | https://learn.microsoft.com/en-us/azure/machine-learning/how-to-use-mlflow                                             |

### PyArrow

| Topic                    | Resource                                                                                    |
| ------------------------ | ------------------------------------------------------------------------------------------- |
| Overview                 | https://arrow.apache.org/docs/python/index.html                                             |
| Reading/writing parquet  | https://arrow.apache.org/docs/python/parquet.html                                           |
| `Table.from_pylist`      | https://arrow.apache.org/docs/python/generated/pyarrow.Table.html#pyarrow.Table.from_pylist |
| Columnar I/O performance | https://arrow.apache.org/docs/python/ipc.html                                               |

### Azure

| Topic                               | Resource                                                                                          |
| ----------------------------------- | ------------------------------------------------------------------------------------------------- |
| `DefaultAzureCredential` auth chain | https://learn.microsoft.com/en-us/python/api/azure-identity/azure.identity.defaultazurecredential |
| Azure Key Vault secrets SDK         | https://learn.microsoft.com/en-us/azure/key-vault/secrets/quick-create-python                     |
| Azure Blob Storage SDK              | https://learn.microsoft.com/en-us/azure/storage/blobs/storage-quickstart-blobs-python             |
| Azure ML SDK v2 (MLClient)          | https://learn.microsoft.com/en-us/python/api/azure-ai-ml/azure.ai.ml.mlclient                     |
| Azure ML Model Registry             | https://learn.microsoft.com/en-us/azure/machine-learning/concept-model-management-and-deployment  |
| AML Command Job YAML spec           | https://learn.microsoft.com/en-us/azure/machine-learning/reference-yaml-job-command               |
| AML compute clusters                | https://learn.microsoft.com/en-us/azure/machine-learning/how-to-create-attach-compute-cluster     |
| ADLS Gen2 with Azure ML             | https://learn.microsoft.com/en-us/azure/machine-learning/how-to-access-data                       |

### CI/CD

| Topic                      | Resource                                                                                                        |
| -------------------------- | --------------------------------------------------------------------------------------------------------------- |
| GitHub Actions syntax      | https://docs.github.com/en/actions/writing-workflows/workflow-syntax-for-github-actions                         |
| `actions/cache@v4`         | https://github.com/actions/cache                                                                                |
| `docker/build-push-action` | https://github.com/docker/build-push-action                                                                     |
| GitHub Container Registry  | https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry |
| Semantic versioning        | https://semver.org                                                                                              |
| Multi-stage Dockerfiles    | https://docs.docker.com/build/building/multi-stage/                                                             |

### Ruff (linter)

| Topic                   | Resource                                   |
| ----------------------- | ------------------------------------------ |
| Ruff quickstart         | https://docs.astral.sh/ruff/               |
| Rule selection          | https://docs.astral.sh/ruff/rules/         |
| `pyproject.toml` config | https://docs.astral.sh/ruff/configuration/ |
