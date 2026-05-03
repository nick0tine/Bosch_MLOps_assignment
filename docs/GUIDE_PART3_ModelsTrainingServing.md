# Multimodal Biometric MLOps — Complete Guide

## Part 3: Model Architecture, Training & Serving

> **Dependencies:** Read [Part 1](GUIDE_PART1_Foundations.md) (Sections 1–3) and [Part 2](GUIDE_PART2_DataPipeline.md) (Section 11) before this part.

---

## Table of Contents — Part 3

- [12. Model Architecture](#12-model-architecture)
- [13. Stage 4 — Training Pipeline](#13-stage-4--training-pipeline)
- [14. Stage 5 — Model Export & Registry](#14-stage-5--model-export--registry)
- [15. FastAPI Inference Server](#15-fastapi-inference-server)
- [16. MLflow Experiment Tracking](#16-mlflow-experiment-tracking)

---

## 12. Model Architecture

**File:** `src/models/biometric_model.py`

> **Full deep-dive:** See [GUIDE_MODEL_ARCHITECTURE.md](GUIDE_MODEL_ARCHITECTURE.md) for a from-scratch explanation of every layer, convolution mathematics, MobileNetV2 internals, loss function theory, transform pipeline, parameter counts, and debugging recipes. This section is a correct summary.

### 12.1 The Three-Branch Fusion Model

The core insight: combining three biometric modalities produces better identity predictions than any single modality alone. Each modality gets its own dedicated network, then all embeddings are concatenated and passed to a shared classifier.

```mermaid
graph TB
    IL["iris_left_img\n[B, 1, 64, 64]\n1-channel grayscale"] --> ILN["iris_left_net: IrisCNN()\n(independent weights)"]
    IR["iris_right_img\n[B, 1, 64, 64]\n1-channel grayscale"] --> IRN["iris_right_net: IrisCNN()\n(independent weights)"]
    FP["fp_img\n[B, 3, 128, 128]\n3-channel RGB"] --> FPN["fp_net: FingerprintNet()\nMobileNetV2 (frozen) + FC"]

    ILN --> EL["il_emb [B, 128]"]
    IRN --> ER["ir_emb [B, 128]"]
    FPN --> EF["fp_emb [B, 256]"]

    EL & ER & EF --> CAT["torch.cat([il_emb, ir_emb, fp_emb], dim=1)\n[B, 512]"]
    CAT --> FC1["Linear(512→128) + ReLU + Dropout(0.5)"]
    FC1 --> FC2["Linear(128→45)"]
    FC2 --> OUT["Logits [B, 45]"]
```

### 12.2 `IrisCNN` — Actual Architecture

Iris images are processed as **1-channel grayscale** (the preprocessing converts them with `.convert("L")` and a `Grayscale(1)` transform). The network has **two conv blocks** followed by Global Average Pooling and a projection FC:

| Step      | Layer                        | Input Shape  | Output Shape | Params    |
| --------- | ---------------------------- | ------------ | ------------ | --------- |
| Block 1   | Conv2d(**1**→16, 3×3, pad=1) | [B,1,64,64]  | [B,16,64,64] | 160       |
|           | ReLU                         | [B,16,64,64] | [B,16,64,64] | —         |
|           | MaxPool2d(2)                 | [B,16,64,64] | [B,16,32,32] | —         |
| Block 2   | Conv2d(16→32, 3×3, pad=1)    | [B,16,32,32] | [B,32,32,32] | 4,640     |
|           | ReLU                         | [B,32,32,32] | [B,32,32,32] | —         |
|           | MaxPool2d(2)                 | [B,32,32,32] | [B,32,16,16] | —         |
| Head      | AdaptiveAvgPool2d(1)         | [B,32,16,16] | [B,32,1,1]   | —         |
|           | flatten(1)                   | [B,32,1,1]   | [B,32]       | —         |
|           | Linear(32→128)               | [B,32]       | [B,128]      | 4,224     |
| **Total** |                              |              |              | **9,024** |

Key facts:

- **No BatchNorm** in IrisCNN — only Conv → ReLU → Pool
- **Two conv blocks**, not three
- Input is **1-channel** (grayscale), not 3-channel RGB
- In `BiometricFusionModel`, there are **two separate `IrisCNN` instances** (`iris_left_net` and `iris_right_net`) with independent weight sets — they are not shared

### 12.3 `FingerprintNet` — Actual Architecture

Fingerprint images are **3-channel RGB**, resized to **128×128** (not 224×224). MobileNetV2's `backbone.features` (convolutional layers only, no original classifier head) is used frozen, then a single `Linear(1280, 256)` head is trained:

```python
class FingerprintNet(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        for param in backbone.parameters():
            param.requires_grad = False          # freeze ALL backbone params
        self.backbone = backbone.features        # convolutional layers only
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1280, 256)           # only this is trainable

    def forward(self, x):
        x = self.backbone(x)                    # [B, 1280, ~4, ~4]
        x = self.global_pool(x).flatten(1)      # [B, 1280]
        x = self.fc(x)                          # [B, 256]
        return x
```

**Why freeze the backbone?** Only 45 training samples — fine-tuning 2.2M parameters would overfit catastrophically. The pretrained backbone provides rich texture features for free.

**Why MobileNetV2?** Depthwise-separable convolutions make it 8× more parameter-efficient than standard convolutions while matching accuracy. Good for CPU inference in the serve endpoint.

### 12.4 `BiometricFusionModel` — Actual Code

```python
class BiometricFusionModel(nn.Module):
    def __init__(self, num_classes: int = 45, dropout: float = 0.5):
        super().__init__()
        self.iris_left_net  = IrisCNN()          # independent instance
        self.iris_right_net = IrisCNN()          # independent instance
        self.fp_net = FingerprintNet()
        self.classifier = nn.Sequential(
            nn.Linear(256 + 128 + 128, 128),     # 512 → 128
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, iris_left_img, iris_right_img, fp_img,
                return_embeddings: bool = False):
        il_emb = self.iris_left_net(iris_left_img)    # [B, 128]
        ir_emb = self.iris_right_net(iris_right_img)  # [B, 128]
        fp_emb = self.fp_net(fp_img)                  # [B, 256]
        fused  = torch.cat([il_emb, ir_emb, fp_emb], dim=1)  # [B, 512]
        logits = self.classifier(fused)               # [B, 45]
        if return_embeddings:
            return logits, fused    # fused is useful for embedding visualisation
        return logits
```

**`return_embeddings=True`:** Returns the raw `[B, 512]` concatenated vector alongside logits — useful for t-SNE embedding visualisation or nearest-neighbour analysis.

**Why raw logits?** `nn.CrossEntropyLoss` expects raw logits and applies log-softmax internally using the numerically stable log-sum-exp trick. Applying softmax before the loss would cause incorrect training.

### 12.5 Parameter Count Summary (Corrected)

| Component                                | Params         | Trainable? |
| ---------------------------------------- | -------------- | ---------- |
| `iris_left_net` (IrisCNN)                | 9,024          | ✅ Yes     |
| `iris_right_net` (IrisCNN)               | 9,024          | ✅ Yes     |
| `fp_net.backbone` (MobileNetV2 features) | ~2,223,872     | ❌ Frozen  |
| `fp_net.fc` (Linear 1280→256)            | 327,936        | ✅ Yes     |
| `classifier` (two FC layers)             | 71,469         | ✅ Yes     |
| **Total trainable**                      | **~417,453**   |            |
| **Total (incl. frozen)**                 | **~2,641,325** |            |

---

## 13. Stage 4 — Training Pipeline

**File:** `src/training/trainer.py`  
**Called from:** `scripts/train.py` → `Trainer(cfg).run(train_loader, val_loader)`

### 13.1 The `Trainer` Class

```python
class Trainer:
    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self.device = torch.device(cfg.common.device)
        self.model = BiometricFusionModel(
            num_classes=cfg.training.num_classes,
            dropout=cfg.feature_eng.dropout,
        ).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()
        self.scaler = torch.cuda.amp.GradScaler(enabled=cfg.training.use_amp)
        self._maybe_resume()
```

**`TrainResult` dataclass:**

```python
@dataclass
class TrainResult:
    best_val_acc: float
    train_accs:   list[float]
    val_accs:     list[float]
    checkpoint_path: str      # path to best_model.pth saved during training
```

### 13.2 Building the Optimizer

```python
def _build_optimizer(self) -> Optimizer:
    params = filter(lambda p: p.requires_grad, self.model.parameters())
    opt_name = self.cfg.training.optimizer.lower()

    if opt_name == "adam":
        return optim.Adam(params, lr=self.cfg.training.lr)
    elif opt_name == "adamw":
        return optim.AdamW(params, lr=self.cfg.training.lr, weight_decay=0.01)
    elif opt_name == "sgd":
        return optim.SGD(params, lr=self.cfg.training.lr, momentum=0.9, nesterov=True)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")
```

**Optimizer comparison:**

| Optimizer        | Gradient adaptation         | Weight decay        | Best for                                       |
| ---------------- | --------------------------- | ------------------- | ---------------------------------------------- |
| `SGD + Momentum` | No — same lr for all params | Separate param      | Vision from scratch                            |
| `Adam`           | Yes — per-param adaptive lr | L2 penalty          | General purpose; fast convergence              |
| `AdamW`          | Yes — per-param adaptive lr | Decoupled (correct) | **Recommended default**; better generalisation |

**`filter(lambda p: p.requires_grad, …)`** — Only pass parameters that need gradients (i.e., not the frozen MobileNetV2 backbone) to the optimizer. This means the backbone never gets an Adam state, saving memory.

### 13.3 Learning Rate Schedulers

```python
def _build_scheduler(self) -> LRScheduler | None:
    sched = self.cfg.training.lr_scheduler
    if sched is None:
        return None
    elif sched == "cosine":
        return CosineAnnealingLR(
            self.optimizer,
            T_max=self.cfg.training.epochs,   # full cycle over all epochs
            eta_min=1e-6,                     # minimum LR
        )
    elif sched == "onecycle":
        return OneCycleLR(
            self.optimizer,
            max_lr=self.cfg.training.lr,
            epochs=self.cfg.training.epochs,
            steps_per_epoch=None,             # set after DataLoader is known
        )
```

**Cosine Annealing:** LR follows a cosine curve from `lr` → `eta_min` over `epochs`. Avoids sharp final LR drops that can destabilise training.

```
LR
│  ╲
│   ╲___
│       ╲___
│           ╲___
└────────────────── epochs
```

**OneCycleLR:** LR ramps up (warm-up) then back down using cosine. Forces the model to explore aggressively early, then fine-tune. Works best with SGD.

### 13.4 Automatic Mixed Precision (AMP)

```yaml
training:
  use_amp: false # enable only with device=cuda
```

**What is AMP?** Standard training uses float32 (32-bit). AMP uses float16 for most operations (2× memory, 2–3× faster matrix maths on Tensor Cores) while keeping float32 for numerically sensitive operations.

```python
# Training step with AMP
with torch.cuda.amp.autocast(enabled=self.cfg.training.use_amp):
    logits = self.model(batch["iris_left"], batch["iris_right"], batch["fingerprint"])
    loss = self.criterion(logits, batch["label"])

# GradScaler prevents float16 gradient underflow
self.scaler.scale(loss).backward()      # scale loss up before backward
self.scaler.unscale_(self.optimizer)    # unscale gradients before clipping
self._maybe_clip_gradients()            # clip after unscaling
self.scaler.step(self.optimizer)        # update (checks for inf/nan)
self.scaler.update()                    # adjust scale factor
```

**`GradScaler` behind the scenes:**

```mermaid
graph LR
    L["loss (float16)"] -->|"scaler.scale(loss) = loss × 2^16"| SL["scaled_loss"]
    SL -->|backward| SG["scaled_gradients"]
    SG -->|"scaler.unscale_() ÷ 2^16"| G["true gradients"]
    G --> CLIP["clip_grad_norm_()"]
    CLIP -->|"scaler.step(opt)"| OPT["optimizer.step()"]
    OPT --> UPD["scaler.update():\nadjust scale factor up/down"]
```

### 13.5 Gradient Clipping

```python
def _maybe_clip_gradients(self):
    if self.cfg.training.gradient_clip_val is not None:
        nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=self.cfg.training.gradient_clip_val,   # default: 1.0
        )
```

**Why?** Without clipping, a single large gradient update can move weights by an extreme amount, causing the loss to diverge ("exploding gradients"). Clipping rescales the entire gradient vector to have L2-norm ≤ `max_norm`.

**Visualisation:**

```
Without clip: big batch → huge gradient → weights fly off → training diverges
With clip:    big batch → huge gradient → clip to max_norm → stable update
```

**`set_to_none=True` in `optimizer.zero_grad`:**

```python
self.optimizer.zero_grad(set_to_none=True)
```

Setting grad memory to `None` instead of zeroing it out saves memory allocation; gradients are re-created fresh on the next backward pass.

### 13.6 Checkpoint Resume

```yaml
training:
  resume_from_checkpoint: null # or: "outputs/checkpoints/best_model.pth"
```

```python
def _maybe_resume(self):
    ckpt_path = self.cfg.training.resume_from_checkpoint
    if ckpt_path is None:
        return
    checkpoint = torch.load(ckpt_path, map_location=self.device)
    self.model.load_state_dict(checkpoint["model_state_dict"])
    self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    self.start_epoch = checkpoint["epoch"] + 1       # resume from next epoch
    logger.info(f"Resumed from epoch {checkpoint['epoch']}, val_acc={checkpoint['val_acc']:.4f}")
```

**Checkpoint format saved during training:**

```python
torch.save({
    "epoch":                epoch,
    "model_state_dict":     self.model.state_dict(),
    "optimizer_state_dict": self.optimizer.state_dict(),
    "val_acc":              val_acc,
}, checkpoint_path)
```

Saving optimizer state is essential for correct resume — without it, the adaptive learning rates (`Adam` `m`/`v` estimates) are lost, and the first few resumed epochs behave like fresh training.

### 13.7 Single-Device Training Loop (`_run_single_device`)

```python
def _run_single_device(
    self,
    train_loader: DataLoader,
    val_loader: DataLoader,
) -> TrainResult:
```

```mermaid
flowchart TD
    START["for epoch in range(start_epoch, epochs)"] --> TRAIN

    subgraph TRAIN["Train mode: model.train()"]
        T1["for batch in train_loader"] --> T2
        T2["zero_grad(set_to_none=True)"]
        T2 --> T3["autocast: forward pass → logits"]
        T3 --> T4["criterion(logits, labels) → loss"]
        T4 --> T5["scaler.scale(loss).backward()"]
        T5 --> T6["scaler.unscale_ → clip_grad_norm_"]
        T6 --> T7["scaler.step(optimizer) → scaler.update()"]
        T7 --> T8["accumulate correct predictions"]
        T8 --> T1
    end

    TRAIN --> EVAL

    subgraph EVAL["Eval mode: model.eval() + torch.no_grad()"]
        V1["for batch in val_loader"] --> V2
        V2["forward pass → logits"]
        V2 --> V3["argmax → predicted class"]
        V3 --> V4["accumulate correct"]
        V4 --> V1
    end

    EVAL --> METRICS["compute train_acc, val_acc"]
    METRICS --> LOG["mlflow.log_metrics(step=epoch)"]
    LOG --> SAVE{"val_acc > best?"}
    SAVE -->|yes| CKP["save checkpoint → update best"]
    SAVE -->|no| SCHED
    CKP --> SCHED["scheduler.step()"]
    SCHED --> START
```

**`torch.no_grad()` during validation:** Disables gradient tracking; saves memory and speeds up inference — no gradient graph is built during forward pass.

**`model.eval()`:** Switches BatchNorm from batch-statistics mode to running-mean mode, and disables Dropout. **Always** call before evaluation.

### 13.8 Ray Train Distributed (`_run_distributed`)

```yaml
training:
  use_ray_train: true
  num_ray_workers: 2 # number of GPU workers
```

```python
def _run_distributed(
    self,
    train_loader: DataLoader,
    val_loader: DataLoader,
) -> TrainResult:
    from ray.train.torch import TorchTrainer
    from ray.train import ScalingConfig

    def train_loop_per_worker(config: dict):
        model = ray.train.torch.prepare_model(config["model"])
        optimizer = config["optimizer"]
        # … same loop as _run_single_device …

    trainer = TorchTrainer(
        train_loop_per_worker=train_loop_per_worker,
        train_loop_config={"model": self.model, "optimizer": self.optimizer, …},
        scaling_config=ScalingConfig(
            num_workers=self.cfg.training.num_ray_workers,
            use_gpu=(self.device.type == "cuda"),
        ),
    )
    result = trainer.fit()
    return TrainResult(…)
```

**How Ray Train DDP works:**

```mermaid
graph LR
    subgraph DRIVER["Driver (train.py)"]
        TR["TorchTrainer.fit()"]
    end
    subgraph W1["Worker 1 (GPU 0)"]
        M1["Model replica"] --> G1["Gradient"]
    end
    subgraph W2["Worker 2 (GPU 1)"]
        M2["Model replica"] --> G2["Gradient"]
    end

    TR -->|"spawn"| W1 & W2
    G1 & G2 -->|"AllReduce: average gradients"| M1 & M2
    M1 & M2 -->|"all weights stay identical"| M1
```

Each worker sees **different** mini-batches (data parallelism). After each backward pass all workers all-reduce (average) their gradients, so all models remain identical. Effective batch size = `batch_size × num_workers`.

### 13.9 MLflow Metric Logging

```python
# Step-based logging (correct approach for time-series in MLflow UI)
mlflow.log_metrics({
    "train_acc": train_acc,
    "val_acc":   val_acc,
    "train_loss": train_loss,
}, step=epoch)
```

**Why `step=epoch` instead of key names like `"train_acc_5"`?** MLflow treats `step` as the x-axis in its charts. Using step-based logging means the MLflow UI shows a proper loss curve you can zoom and compare across runs.

### 13.10 cuDNN Optimisation

```python
if self.device.type == "cuda":
    torch.backends.cudnn.benchmark = True    # auto-tune convolution algo per input size
else:
    torch.backends.cudnn.deterministic = True   # reproducible results on CPU
```

`cudnn.benchmark=True` runs a few test algorithms at the start and picks the fastest one for the current input size — helpful when all batches are the same size (as they are here with `drop_last=True`).

---

## 14. Stage 5 — Model Export & Registry

**File:** `src/post_processing/exporter.py`  
**Called from:** `scripts/train.py` → `export_and_register(model, cfg)`

### 14.1 Export Formats

#### TorchScript

```python
scripted = torch.jit.script(model)
torch.jit.save(scripted, "outputs/exports/model.torchscript.pt")
```

**What is TorchScript?** Python is interpreted and tied to the Python runtime. TorchScript compiles the model to a graph IR (Intermediate Representation) that:

- Runs without a Python interpreter (C++ inference)
- Is portable across platforms
- Is required for the FastAPI serve endpoint

#### ONNX

```python
dummy_iris_l = torch.randn(1, 3, 64, 64)
dummy_iris_r = torch.randn(1, 3, 64, 64)
dummy_fp     = torch.randn(1, 3, 224, 224)

torch.onnx.export(
    model,
    (dummy_iris_l, dummy_iris_r, dummy_fp),
    "outputs/exports/model.onnx",
    input_names=["iris_left", "iris_right", "fingerprint"],
    output_names=["class_logits"],
    dynamic_axes={"iris_left": {0: "batch"}, …},  # variable batch size
)
```

**ONNX (Open Neural Network Exchange):** Cross-framework model format. An ONNX model can be run with ONNX Runtime (faster than PyTorch inference in many cases), TensorRT, CoreML, etc.

### 14.2 Model Registry

| Registry   | Config                             | Use case                         |
| ---------- | ---------------------------------- | -------------------------------- |
| `local`    | `training.model_registry=local`    | Dev/testing; saves to `outputs/` |
| `mlflow`   | `training.model_registry=mlflow`   | Team server; version-controlled  |
| `azure_ml` | `training.model_registry=azure_ml` | Production; Azure deployment     |

**MLflow registration flow:**

```python
with mlflow.start_run(run_id=…):
    mlflow.pytorch.log_model(
        model,
        artifact_path="model",
        registered_model_name="biometric_fusion",
    )
# Transition to Staging
client = MlflowClient()
client.transition_model_version_stage(
    name="biometric_fusion",
    version=latest_version,
    stage="Staging",
)
```

**Azure ML registration:**

```python
from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model
from azure.ai.ml.constants import AssetTypes

ml_client = MLClient(DefaultAzureCredential(), subscription_id, rg, workspace)
ml_client.models.create_or_update(
    Model(
        path="outputs/exports/model.torchscript.pt",
        type=AssetTypes.CUSTOM_MODEL,
        name="biometric_fusion",
        description="Multimodal biometric fusion model",
    )
)
```

---

## 15. FastAPI Inference Server

**File:** `scripts/serve.py`  
**Run with:** `docker-compose up serve` or `uvicorn scripts.serve:app --host 0.0.0.0 --port 8080`

### 15.1 Overview

The inference server exposes a REST API that accepts images and returns identity predictions. It uses the TorchScript model exported in Stage 5.

```mermaid
graph LR
    CL["HTTP Client\n(curl / app)"] -->|"POST /predict\nmultipart/form-data"| API["FastAPI\nscripts/serve.py"]
    API -->|"load on startup"| TS["TorchScript model\nmodel.torchscript.pt"]
    TS --> INF["inference\n< 100 ms"]
    INF -->|"JSON response"| CL
```

### 15.2 Application Lifecycle

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # ─── Startup ───────────────────────────────
    global _model
    _model = _load_model_with_retry()
    yield
    # ─── Shutdown ──────────────────────────────
    pass                      # cleanup if needed

app = FastAPI(lifespan=lifespan)
```

**Why `@asynccontextmanager`?** FastAPI's lifespan pattern ensures the model is loaded **once** at startup — not on every request. Shared state, but thread-safe since we only write during startup.

### 15.3 Model Loading with Retry

```python
MAX_IMAGE_BYTES = 10 * 1024 * 1024   # 10 MB per image upload
MAX_BATCH_SIZE  = 32

def _load_model_with_retry(max_attempts: int = 3) -> torch.jit.ScriptModule:
    model_path = os.environ.get(
        "BIOMETRIC_MODEL_PATH",
        "outputs/exports/model.torchscript.pt"
    )
    for attempt in range(1, max_attempts + 1):
        try:
            model = torch.jit.load(model_path, map_location="cpu")
            model.eval()
            logger.info(f"Model loaded from {model_path}")
            return model
        except Exception as exc:
            if attempt == max_attempts:
                raise RuntimeError(f"Could not load model after {max_attempts} attempts") from exc
            time.sleep(2 ** attempt)
```

**`map_location="cpu"`:** Even if the model was trained on GPU, load it on CPU for inference. This allows the serve container to run without a GPU — suitable for most latency requirements at modest throughput.

### 15.4 Pydantic Response Models

```python
class PredictResponse(BaseModel):
    class_id:     int    # 0-44 (0-indexed subject ID)
    confidence:   float  # softmax probability of predicted class (0-1)
    inference_ms: float  # end-to-end inference time in milliseconds

class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    total_ms:    float
```

Pydantic validates the response before serialisation — if the model returns something unexpected (e.g., `class_id` is a float), Pydantic will coerce or raise a validation error.

### 15.5 Endpoints

#### `GET /health`

```python
@app.get("/health")
async def health():
    return {"status": "ok", "model_loaded": _model is not None}
```

Used by Kubernetes liveness probes, load balancers, and docker-compose `healthcheck`. If `_model` is `None`, returns 200 but `model_loaded=false` — the orchestrator can distinguish "server started" from "server ready."

#### `POST /predict` (Single Sample)

```python
@app.post("/predict", response_model=PredictResponse)
async def predict(
    iris_left:   UploadFile = File(...),
    iris_right:  UploadFile = File(...),
    fingerprint: UploadFile = File(...),
):
```

**Request flow:**

```mermaid
sequenceDiagram
    participant C as Client
    participant F as FastAPI
    participant V as Validation
    participant M as TorchScript Model

    C->>F: POST /predict\n(3 image files)
    F->>V: check file sizes ≤ 10 MB each
    V->>V: read bytes → PIL → transform
    V->>M: forward(iris_left, iris_right, fingerprint)
    M-->>V: logits [1, 45]
    V->>V: softmax → class_id, confidence
    V-->>F: PredictResponse
    F-->>C: JSON {"class_id": 7, "confidence": 0.94, "inference_ms": 45.2}
```

**Input validation:**

```python
for name, upload in [("iris_left", iris_left), ("iris_right", iris_right), ("fingerprint", fingerprint)]:
    content = await upload.read()
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"{name}: file too large ({len(content)} bytes > {MAX_IMAGE_BYTES})"
        )
```

**Why 10 MB limit?** Security boundary — prevents memory exhaustion from intentionally large uploads (a form of DoS). The maximum real image size in this dataset is ~1 MB.

**Transforms (reused from training):**

```python
_ds = BiometricDataset(None)       # dummy dataset for transform access
_transform_iris = _ds.transform_iris
_transform_fp   = _ds.transform_fp
```

Using the **exact same transform** as training is critical — if the server resizes to 128×128 but training used 64×64, the model sees a distribution it was never trained on (train-serve skew).

#### `POST /predict_batch`

```python
@app.post("/predict_batch", response_model=BatchPredictResponse)
async def predict_batch(files: list[UploadFile] = File(...)):
    if len(files) > MAX_BATCH_SIZE * 3:    # each sample = 3 images
        raise HTTPException(400, f"Max batch size is {MAX_BATCH_SIZE} samples")
```

Accepts up to 32 samples (96 files) at once. Batch inference is more efficient than 32 sequential `/predict` calls because matrix multiplications scale super-linearly with batch size.

### 15.6 Starting the Server

**Locally:**

```bash
export BIOMETRIC_MODEL_PATH=outputs/exports/model.torchscript.pt
uvicorn scripts.serve:app --host 0.0.0.0 --port 8080 --reload
```

**Via Docker Compose:**

```bash
docker-compose up serve
```

**Test with curl:**

```bash
curl -X POST http://localhost:8080/predict \
  -F "iris_left=@data/raw/iris_left/001.bmp" \
  -F "iris_right=@data/raw/iris_right/001.bmp" \
  -F "fingerprint=@data/raw/fingerprint/001.bmp"
```

**Expected JSON output:**

```json
{
  "class_id": 0,
  "confidence": 0.9823,
  "inference_ms": 42.17
}
```

**Interactive API docs:**  
Navigate to `http://localhost:8080/docs` — FastAPI auto-generates a Swagger UI.

### 15.7 Security Considerations

| Threat                              | Mitigation                                             |
| ----------------------------------- | ------------------------------------------------------ |
| Memory exhaustion via large uploads | `MAX_IMAGE_BYTES = 10 MB` limit per file               |
| Batch size DoS                      | `MAX_BATCH_SIZE = 32` enforced                         |
| Model path traversal                | `BIOMETRIC_MODEL_PATH` env var; no user-supplied paths |
| Malformed images                    | PIL open inside try/except; returns 422 on failure     |

---

## 16. MLflow Experiment Tracking

### 16.1 What MLflow Tracks

Every training run produces an MLflow **Run** with:

| Category       | Examples                                                         |
| -------------- | ---------------------------------------------------------------- |
| **Parameters** | `epochs=50`, `lr=0.001`, `batch_size=32`, `use_amp=false`        |
| **Metrics**    | `train_acc`, `val_acc`, `train_loss` (per step/epoch)            |
| **Artifacts**  | `best_model.pth`, `model.torchscript.pt`, `resolved config YAML` |
| **Tags**       | `mlflow.runName`, `stage`, `git_commit`                          |

### 16.2 Viewing MLflow UI

```bash
# Start tracking server (pointed at your mlruns/ directory)
mlflow ui --port 5000

# Or Docker compose (includes mlflow service)
docker-compose up mlflow
```

Navigate to `http://localhost:5000` — you'll see all experiments, compare runs, download artifacts, and browse metric curves.

### 16.3 Step-Based Logging Deep-Dive

```python
# This correctly builds a time-series
mlflow.log_metrics({"train_acc": 0.43, "val_acc": 0.41}, step=1)
mlflow.log_metrics({"train_acc": 0.67, "val_acc": 0.62}, step=2)
mlflow.log_metrics({"train_acc": 0.81, "val_acc": 0.74}, step=3)

# This was the OLD (wrong) way — creates separate metrics for each epoch
# mlflow.log_metric("train_acc_1", 0.43)   ← can't plot as single curve
# mlflow.log_metric("train_acc_2", 0.67)
```

### 16.4 Comparing Runs

In the MLflow UI, select multiple runs and click **Compare** to see overlaid metric curves. This makes it easy to identify which config (AMP on vs off, AdamW vs SGD, cosine schedule vs none) converges faster or reaches higher accuracy.

---

> **Next:** [Part 4 — Operations, CI/CD & Azure Integration](GUIDE_PART4_Operations.md)
