# Multimodal Biometric MLOps — Complete Guide

## Part 2: Data Pipeline Deep-Dive (Stages 1, 2 & 3)

> **Dependencies:** Read [Part 1](GUIDE_PART1_Foundations.md) first — especially Sections 1–3 and 8 (Hydra).

---

## Table of Contents — Part 2

- [9. Stage 1 — Data Ingestion](#9-stage-1--data-ingestion)
- [10. Stage 2 — Preprocessing with Ray](#10-stage-2--preprocessing-with-ray)
- [11. Stage 3 — Feature Engineering & DataLoaders](#11-stage-3--feature-engineering--dataloaders)

---

## 9. Stage 1 — Data Ingestion

**File:** `src/data_ingestion/blob_reader.py`  
**Called from:** `scripts/train.py` → `ingest_data(cfg, retry_cfg)`

### 9.1 Responsibility

Turn raw BMP images (on local disk or Azure cloud storage) into a typed, validated **Parquet manifest** (`ingested_manifest.parquet`) that every downstream stage can read without knowing where the data came from.

```mermaid
graph LR
    A["Local disk\ndata/raw/"] --> C
    B["Azure Blob Storage\n OR ADLS Gen2"] --> C
    C["ingest_data()"] --> D("ingested_manifest.parquet\ncolumns: id · iris_left_path\niris_right_path · fingerprint_path")
```

### 9.2 Supported Data Sources

| `source` config value | Authentication           | Notes                                               |
| --------------------- | ------------------------ | --------------------------------------------------- |
| `local`               | None                     | Scans `cfg.local_path` recursively for BMPs         |
| `azure_blob`          | `DefaultAzureCredential` | Uses Blob SDK + optional KeyVault secret resolution |
| `adls`                | `DefaultAzureCredential` | ADLS Gen2 hierarchical namespace endpoint           |

**`DefaultAzureCredential` cascade** (tries each in order, uses first that works):

1. Environment variables (`AZURE_CLIENT_ID` etc.)
2. Managed Identity (inside Azure VM / AKS / Azure ML)
3. Azure CLI (`az login`)
4. Visual Studio Code Azure extension
5. Azure PowerShell

This means the same code runs on a developer laptop (`az login`) and a production Azure ML compute (`Managed Identity`) without any code change.

### 9.3 Key Functions

#### `ingest_data(cfg, retry_cfg=None) → pd.DataFrame`

```python
def ingest_data(cfg: DictConfig, retry_cfg: DictConfig | None = None) -> pd.DataFrame:
```

**Parameters:**

- `cfg` — the `data_ingestion` config node (has `.source`, `.local_path`, `.max_samples`, `.azure.*`)
- `retry_cfg` — the root-level `retry` config node (forwarded from `train.py`); if `None`, uses hardcoded defaults

**Returns:** DataFrame with columns `[id, iris_left_path, iris_right_path, fingerprint_path]`

**Control flow:**

```mermaid
flowchart TD
    ST[ingest_data called] --> CHK{cfg.source?}
    CHK -->|local| LOC[_ingest_local]
    CHK -->|azure_blob| BLOB[_ingest_azure with BlobServiceClient]
    CHK -->|adls| ADLS[_ingest_azure with DataLakeServiceClient]
    LOC & BLOB & ADLS --> VAL["Validate: no None paths\nno negative IDs"]
    VAL --> CAP{"max_samples set?"}
    CAP -->|yes| TRUNC["df.head(max_samples)"]
    CAP -->|no| FULL["use all rows"]
    TRUNC & FULL --> OUT["save ingested_manifest.parquet\nreturn df"]
```

#### `_ingest_local(cfg) → list[dict]`

```python
def _ingest_local(cfg: DictConfig) -> list[dict]:
```

Walks `cfg.local_path` looking for the three modality sub-directories:

```
data/raw/
├── fingerprint/    001.bmp, 002.bmp … 045.bmp
├── iris_left/      001.bmp, 002.bmp … 045.bmp
└── iris_right/     001.bmp, 002.bmp … 045.bmp
```

Extracts the numeric ID from the filename stem (e.g. `"042"` → `42`), then pairs rows only where all three modalities exist for the same ID. Unmatched files are logged as warnings.

#### `_ingest_azure(cfg, retry_cfg) → list[dict]`

```python
def _ingest_azure(cfg: DictConfig, retry_cfg) -> list[dict]:
```

Uses `tenacity` retry wrapper (`_make_retry(retry_cfg)`) to protect against transient network errors:

```python
@_make_retry(retry_cfg)          # ← tenacity decorator: retry on any Exception
def _list_blobs_with_retry(client, prefix: str) -> list[str]:
    return [b.name for b in client.list_blobs(name_starts_with=prefix)]
```

**`_make_retry(retry_cfg)` explained:**

```python
def _make_retry(retry_cfg):
    return retry(
        stop=stop_after_attempt(retry_cfg.attempts),          # max 3 tries
        wait=wait_exponential(
            multiplier=retry_cfg.wait_seconds,                # 2 s, 4 s, 8 s …
            max=retry_cfg.max_wait_seconds,                   # capped at 30 s
        ),
        reraise=True,                                         # re-raise the last exception
    )
```

### 9.4 The `max_samples` Feature

```yaml
data_ingestion:
  max_samples: null # null means "all samples"
```

Override to cap during development:

```bash
python scripts/train.py data_ingestion.max_samples=50
```

The cap is applied **after** pairing (so 50 = 50 complete triplets, not 50 individual files).

### 9.5 Output: Parquet Manifest

Why Parquet instead of CSV?

| CSV                       | Parquet                             |
| ------------------------- | ----------------------------------- |
| All strings               | Typed (int ID stays int)            |
| No compression by default | Snappy-compressed (smaller)         |
| Slow for wide tables      | Columnar — read only needed columns |
| Not schema-enforced       | Schema embedded in file             |

```python
import pyarrow as pa
import pyarrow.parquet as pq

# Write
table = pa.Table.from_pandas(df)
pq.write_table(table, "data/interim/ingested_manifest.parquet")

# Read (next stage)
df = pq.read_table("data/interim/ingested_manifest.parquet").to_pandas()
```

### 9.6 Security Notes

- **No secrets in code or YAML.** Connection strings come from `AZURE_STORAGE_CONNECTION_STRING` env var or KeyVault.
- `DefaultAzureCredential` never logs credentials.
- Manifest paths are local-only; no credentials flow into Parquet files.

---

## 10. Stage 2 — Preprocessing with Ray

**File:** `src/pre_processing/ray_preprocessor.py`  
**Called from:** `scripts/train.py` → `preprocess_pipeline(cfg=cfg_node)`

### 10.1 Responsibility

Take raw BMP images, resize and convert them to PNG, and store the results alongside a new **processed manifest** that replaces raw paths with processed paths.

```mermaid
graph LR
    IN("ingested_manifest.parquet\nraw BMP paths") --> PP["preprocess_pipeline()"]
    PP --> OUT("processed_manifest.parquet\n224×224 PNG paths + status column")
    PP --> PNGS["data/processed/\n*.png files"]
```

### 10.2 Why Ray?

Ray transforms N independent image-processing tasks into parallel work:

```
Without Ray:   001.bmp → process → 002.bmp → process → … (sequential, slow)
With Ray:      001.bmp ─┐
               002.bmp ─┤ Ray workers (all at once) → N × faster
               003.bmp ─┘
```

Ray abstracts this across cores (on one machine) or across nodes (on a Ray cluster) without code changes.

### 10.3 Two Execution Modes

The `use_ray_data` config flag selects the mode:

```mermaid
graph TD
    CFG{"pre_processing.\nuse_ray_data?"}
    CFG -->|false default| M1["Mode 1: Per-Task\n@ray.remote + ray.get(futures)"]
    CFG -->|true| M2["Mode 2: ray.data.map_batches\n_make_batch_processor()"]
    M1 -->|"good for small-medium datasets\n(hundreds to thousands)"| NOTES1
    M2 -->|"good for large datasets\n(tens of thousands)\nautomatic data pipelining"| NOTES2
```

#### Mode 1: Per-Task `@ray.remote` (default)

```python
@ray.remote
def _process_one_remote(sample: dict, output_dir: str, img_size: list) -> dict:
    return _process_record(sample, output_dir, img_size)

futures = [_process_one_remote.remote(row, out_dir, img_size) for row in rows]
results = ray.get(futures)
```

**How `@ray.remote` works:**

```mermaid
sequenceDiagram
    participant Driver as Main process (driver)
    participant Ray as Ray Scheduler
    participant W1 as Ray Worker 1
    participant W2 as Ray Worker 2

    Driver->>Ray: _process_one_remote.remote(row1)
    Driver->>Ray: _process_one_remote.remote(row2)
    Ray->>W1: execute row1 task
    Ray->>W2: execute row2 task
    activate W1
    activate W2
    W1-->>Ray: ObjectRef result1
    W2-->>Ray: ObjectRef result2
    deactivate W1
    deactivate W2
    Driver->>Ray: ray.get([ref1, ref2])
    Ray-->>Driver: [result1, result2]
```

#### Mode 2: `ray.data.map_batches`

```python
ds = ray.data.from_items(rows)
processor = _make_batch_processor(output_dir, img_size)
ds_out = ds.map_batches(processor, batch_size=cfg.map_batch_size, batch_format="pandas")
results = ds_out.to_pandas().to_dict("records")
```

Ray Data handles **data parallelism**, **pipeline overlap** (I/O while compute runs), and **memory-efficient streaming** — the whole dataset never needs to fit in RAM at once.

### 10.4 Core Processing: `_process_record()`

This shared function does the actual work for **one sample** (triplet of images):

```python
def _process_record(sample: dict, output_dir: str, img_size: list) -> dict:
    """Process a single biometric sample — safe to call in any execution mode."""
    result = dict(sample)            # copy metadata (id, original paths …)
    result["status"] = "ok"

    for modality in ["iris_left", "iris_right", "fingerprint"]:
        src_path = sample[f"{modality}_path"]
        try:
            img = Image.open(src_path).convert("RGB")
            img = img.resize(img_size, Image.LANCZOS)   # high-quality resampling
            dst = Path(output_dir) / f"{sample['id']}_{modality}.png"
            img.save(dst, format="PNG")
            result[f"{modality}_path"] = str(dst)
        except Exception as exc:
            logger.warning(f"Error on {src_path}: {exc}")
            result["status"] = "error"   # ← mark, do NOT raise

    return result
```

**Critical design: error isolation.** Each sample is independent. One corrupted BMP file does not kill the whole batch — it gets `status=error` and the downstream stage filters it out. This pattern is called "fault isolation."

### 10.5 Error Threshold Check

After processing, if more than 50% of samples failed:

```python
error_rate = sum(1 for r in results if r.get("status") == "error") / len(results)
if error_rate > 0.5:
    raise RuntimeError(
        f"Preprocessing error rate {error_rate:.1%} exceeds 50% threshold. "
        "Check image paths and storage connectivity."
    )
```

This prevents silent data loss — a 90% error rate is almost certainly a configuration mistake (wrong path, wrong Azure container) that needs fixing, not ignoring.

### 10.6 Image Processing Details

| Step    | Code                                | Why                                                                    |
| ------- | ----------------------------------- | ---------------------------------------------------------------------- |
| Open    | `Image.open(path)`                  | Handles BMP/PNG/JPEG transparently                                     |
| Convert | `.convert("RGB")`                   | BMP can be grayscale or paletted; normalise to 3-channel RGB           |
| Resize  | `.resize([224,224], Image.LANCZOS)` | MobileNetV2 expects 224×224; LANCZOS gives best quality (anti-aliased) |
| Save    | `.save(dst, format="PNG")`          | PNG is lossless; BMP is uncompressed (much larger)                     |

**Why 224×224?** MobileNetV2 was pre-trained on ImageNet at 224×224. Using the same size means the pre-trained features are meaningful without fine-tuning the stem layers.

### 10.7 `output_storage` Config

```yaml
pre_processing:
  output_storage: local # or: azure_blob
```

When `output_storage: azure_blob`, the manifest is also written to an Azure container — useful in distributed runs where multiple workers need shared access to processed files.

### 10.8 Full `preprocess_pipeline` Signature

```python
def preprocess_pipeline(
    manifest_df: pd.DataFrame | None = None,
    output_dir: str = "data/processed",
    img_size: list[int] = [224, 224],
    cfg: DictConfig | None = None,          # takes precedence over other args
) -> pd.DataFrame:
```

When `cfg` is provided (as it is from `train.py`), all individual defaults are overridden by config values. This allows both programmatic use and config-driven use from the pipeline.

---

## 11. Stage 3 — Feature Engineering & DataLoaders

**File:** `src/feature_eng/fusion.py`  
**Called from:** `scripts/train.py` → `create_dataloaders(cfg, manifest_df, streaming=…)`

### 11.1 Responsibility

Wrap the processed Parquet manifest in a PyTorch Dataset and split into train/validation DataLoaders for the training stage.

```mermaid
graph LR
    MP("processed_manifest.parquet") --> DS
    subgraph DATASETS["Two Dataset implementations"]
        DS{"streaming flag?"}
        DS -->|false| BD["BiometricDataset\nall rows in RAM"]
        DS -->|true| SD["StreamingBiometricDataset\none row-group at a time"]
    end
    BD & SD --> DL["create_dataloaders()\ntrain_loader · val_loader"]
```

### 11.2 `BiometricDataset` (Standard)

```python
class BiometricDataset(Dataset):
    def __init__(
        self,
        manifest_df: pd.DataFrame,
        split: str = "train",       # "train" | "val"
        val_split: float = 0.2,     # 20% reserved for validation
    ):
```

**Key methods:**

#### `__len__`

```python
def __len__(self) -> int:
    return len(self.df)
```

Tells PyTorch how many samples are in this dataset. Used to compute batch counts.

#### `__getitem__(idx)`

```python
def __getitem__(self, idx: int) -> dict:
    row = self.df.iloc[idx]
    return {
        "iris_left":    self.transform_iris(Image.open(row.iris_left_path).convert("RGB")),
        "iris_right":   self.transform_iris(Image.open(row.iris_right_path).convert("RGB")),
        "fingerprint":  self.transform_fp(Image.open(row.fingerprint_path).convert("RGB")),
        "label":        torch.tensor(row.id - 1, dtype=torch.long),   # 0-indexed
    }
```

Called by PyTorch DataLoader for every sample in a batch.

**Label encoding:** Subject IDs are 1-based (1–45); loss functions expect 0-based (0–44). Subtract 1 to convert.

#### Transforms

```python
self.transform_iris = transforms.Compose([
    transforms.Resize((64, 64)),       # Much smaller than fingerprint
    transforms.ToTensor(),             # [H,W,C] uint8 → [C,H,W] float32 in [0,1]
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],    # ImageNet statistics (standard practice)
        std=[0.229, 0.224, 0.225],
    ),
])

self.transform_fp = transforms.Compose([
    transforms.Resize((224, 224)),     # MobileNetV2 native resolution
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
```

**Why ImageNet mean/std?** Normalisation makes all pixel values near zero, which stabilises gradient updates. The ImageNet statistics are used even for biometric data because the backbone was pre-trained on ImageNet.

#### Error-Row Filtering

```python
# In __init__, after reading manifest:
if "status" in manifest_df.columns:
    before = len(manifest_df)
    manifest_df = manifest_df[manifest_df["status"] != "error"]
    dropped = before - len(manifest_df)
    if dropped:
        logger.warning(f"Dropped {dropped} error rows from manifest.")
```

Rows marked `status=error` by the preprocessing stage are silently removed.

#### ID Validation

```python
invalid = manifest_df[
    ~manifest_df["id"].apply(lambda x: isinstance(x, (int, float)) and x > 0)
]
if len(invalid):
    logger.warning(f"Dropping {len(invalid)} rows with invalid IDs.")
    manifest_df = manifest_df[~manifest_df.index.isin(invalid.index)]
```

Catches mismatched BMP filenames (e.g., `subfolder.bmp` that parseed to a non-numeric ID).

#### Train/Val Split

```python
if "split" in manifest_df.columns:
    self.df = manifest_df[manifest_df["split"] == split]
else:
    # Fallback: deterministic random split from seed
    n_val = max(1, int(len(manifest_df) * val_split))
    indices = list(range(len(manifest_df)))
    random.Random(42).shuffle(indices)
    val_idx = set(indices[:n_val])
    self.df = manifest_df.iloc[
        [i for i in indices if (i in val_idx) == (split == "val")]
    ]
```

Using a fixed seed (`42`) ensures the same split every run — crucial for reproducibility.

### 11.3 `StreamingBiometricDataset` (Large Data Mode)

```python
class StreamingBiometricDataset(IterableDataset):
    def __init__(
        self,
        manifest_path: str,
        split: str = "train",
        val_split: float = 0.2,
        row_group_size: int = 512,     # rows read per Parquet row-group
    ):
```

**Why IterableDataset instead of Dataset?**

| `Dataset`                                | `IterableDataset`                            |
| ---------------------------------------- | -------------------------------------------- |
| All data loaded into RAM at construction | Data read in chunks during iteration         |
| Perfect for datasets that fit in RAM     | Necessary when dataset is larger than RAM    |
| Index-based: `__getitem__(idx)`          | Iterator-based: `__iter__()`                 |
| DataLoader shuffle works natively        | Shuffle must be done at source or per-buffer |

**Row-group iteration:**

```python
def __iter__(self):
    parquet_file = pq.ParquetFile(self.manifest_path)
    for batch in parquet_file.iter_batches(batch_size=self.row_group_size):
        df = batch.to_pandas()
        df = df[df["status"] != "error"]   # Filter errors
        for _, row in df.iterrows():
            yield self._process_row(row)
```

`ParquetFile.iter_batches()` reads from disk progressively — only `row_group_size` rows in RAM at a time. Peak memory is O(row_group_size) instead of O(N).

**Limitation:** Worker-aware sharding. When `num_workers > 0` in DataLoader with IterableDataset, each worker iterates the full dataset, causing N-duplication of samples. Fix:

```python
# In __iter__, check worker info
worker_info = torch.utils.data.get_worker_info()
if worker_info is not None:
    # Partition row groups across workers
    total_groups = parquet_file.num_row_groups
    per_worker = total_groups // worker_info.num_workers
    start = worker_info.id * per_worker
    end = start + per_worker
```

> This partition logic is included in the current implementation — use `num_workers=0` if unexpected duplication is observed with custom manifests.

### 11.4 `create_dataloaders()` Function

```python
def create_dataloaders(
    cfg: DictConfig,
    manifest_df: pd.DataFrame | None = None,
    manifest_path: str | None = None,
    streaming: bool = False,
) -> tuple[DataLoader, DataLoader]:
```

**Returns:** `(train_loader, val_loader)`

```python
if streaming:
    train_ds = StreamingBiometricDataset(manifest_path, split="train")
    val_ds   = StreamingBiometricDataset(manifest_path, split="val")
else:
    train_ds = BiometricDataset(manifest_df, split="train")
    val_ds   = BiometricDataset(manifest_df, split="val")

train_loader = DataLoader(
    train_ds,
    batch_size=cfg.training.batch_size,
    shuffle=(not streaming),   # Can't shuffle IterableDataset
    num_workers=cfg.common.num_workers,
    pin_memory=(cfg.common.device != "cpu"),  # Faster GPU transfers
    drop_last=True,            # Prevents single-sample last batch (BatchNorm issue)
)
val_loader = DataLoader(
    val_ds,
    batch_size=cfg.training.batch_size,
    shuffle=False,             # Never shuffle validation
    num_workers=cfg.common.num_workers,
    pin_memory=(cfg.common.device != "cpu"),
)
return train_loader, val_loader
```

**`pin_memory=True`:** Allocates DataLoader output in CPU "pinned" (page-locked) memory, which the GPU DMA engine can copy from without CPU involvement — measurably faster for GPU training.

**`drop_last=True`:** If the last batch has only 1 sample, BatchNorm (which computes running stats per batch) fails. Dropping avoids this edge case.

### 11.5 How a Batch Flows Through the System

```mermaid
sequenceDiagram
    participant DL as DataLoader
    participant DS as BiometricDataset
    participant FS as Filesystem
    participant TR as Trainer

    DL->>DS: __getitem__(42)
    DS->>FS: Image.open(iris_left_42.png)
    FS-->>DS: raw PIL image
    DS->>DS: transform_iris(image) → tensor [3,64,64]
    DS->>FS: Image.open(iris_right_42.png)
    FS-->>DS: raw PIL image
    DS->>DS: transform_iris(image) → tensor [3,64,64]
    DS->>FS: Image.open(fingerprint_42.png)
    FS-->>DS: raw PIL image
    DS->>DS: transform_fp(image) → tensor [3,224,224]
    DS-->>DL: dict(iris_left, iris_right, fingerprint, label)
    DL->>DL: collate batch of 32 dicts\n→ dict of tensors
    DL-->>TR: batch dict with shapes\n[32,3,64,64] iris × 2\n[32,3,224,224] fingerprint\n[32] label
```

### 11.6 Common Issues & Fixes

| Symptom                                         | Likely cause                                 | Fix                                          |
| ----------------------------------------------- | -------------------------------------------- | -------------------------------------------- |
| `RuntimeError: DataLoader worker crashed`       | Image file missing                           | Check preprocessing completed without errors |
| `ValueError: Expected input batch_size … got 1` | BatchNorm with single-sample batch           | Set `drop_last=True` (already done)          |
| Training is slow on GPU                         | `pin_memory` or `num_workers`                | Ensure `pin_memory=True` and `num_workers≥2` |
| OOM with large dataset                          | Loaded all rows into RAM                     | Switch to `feature_eng.streaming=true`       |
| Streaming dataset doubles samples               | Multiple DataLoader workers sharing iterator | Use `num_workers=0` with streaming mode      |

---

> **Next:** [Part 3 — Models, Training & Serving](GUIDE_PART3_ModelsTrainingServing.md)
