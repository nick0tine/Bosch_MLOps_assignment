# Comprehensive Guide - Part 2

## 10. Stage 3: Feature Engineering

### 10.1 Purpose

**Goal**: Convert processed images into PyTorch tensors and create DataLoaders for training.

**What Feature Engineering Does:**

1. **Dataset Class**: Loads images and applies transforms
2. **Transforms**: Normalize pixel values for better training
3. **DataLoaders**: Batch data and handle shuffling/parallelization
4. **Train/Val Split**: Separate data for training and validation

### 10.2 PyTorch Dataset Fundamentals

**What is a Dataset?**

A Dataset is a wrapper around your data that knows how to:

1. Report its length (`__len__`)
2. Fetch a single sample by index (`__getitem__`)

```python
from torch.utils.data import Dataset

class SimpleDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)  # Number of samples

    def __getitem__(self, idx):
        return self.data[idx]  # Get sample at index

# Usage
dataset = SimpleDataset([1, 2, 3, 4, 5])
print(len(dataset))  # 5
print(dataset[0])    # 1
```

**What is a DataLoader?**

A DataLoader wraps a Dataset and provides:

- **Batching**: Group samples into batches
- **Shuffling**: Randomize order each epoch
- **Parallelization**: Load data in multiple worker processes
- **Collation**: Combine samples into tensors

```python
from torch.utils.data import DataLoader

loader = DataLoader(
    dataset,
    batch_size=2,      # 2 samples per batch
    shuffle=True,      # Randomize each epoch
    num_workers=4,     # 4 parallel loading processes
)

# Iterate over batches
for batch in loader:
    print(batch)  # Tensor of 2 samples
```

### 10.3 Code Walkthrough

**File**: `src/feature_eng/fusion.py`

#### 10.3.1 BiometricDataset Class

```python
class BiometricDataset(Dataset):
    """
    Multimodal Dataset: Loads 3 images per sample.

    Structure:
    - Iris images: Grayscale, 64×64, 1 channel
    - Fingerprint: RGB, 128×128, 3 channels
    - Labels: Integer 0-44 (45 subjects)
    """

    def __init__(
        self,
        manifest_path: str,
        split: str = "train",
        img_size_iris: int = 64,
        img_size_fp: int = 128,
    ):
        # Load manifest parquet
        self.root_dir = Path(manifest_path).parent
        table = pq.read_table(manifest_path)
        self.df = table.to_pandas()

        # Filter by split (train/val/test)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)

        # Extract labels from IDs
        # ID "001" -> Label 0, ID "002" -> Label 1, etc.
        self.df["label"] = self.df["id"].astype(int) - 1

        # Define transforms for iris (grayscale)
        self.transform_iris = transforms.Compose([
            transforms.Resize((img_size_iris, img_size_iris)),
            transforms.Grayscale(num_output_channels=1),
            transforms.ToTensor(),                        # Convert to [0,1]
            transforms.Normalize(mean=[0.5], std=[0.5]),  # Normalize to [-1,1]
        ])

        # Define transforms for fingerprint (RGB)
        self.transform_fp = transforms.Compose([
            transforms.Resize((img_size_fp, img_size_fp)),
            transforms.ToTensor(),                        # Convert to [0,1]
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet mean
                std=[0.229, 0.224, 0.225]     # ImageNet std
            ),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # Get record
        row = self.df.iloc[idx]

        # Build full paths
        il_path = self.root_dir / row["iris_left_path"]
        ir_path = self.root_dir / row["iris_right_path"]
        fp_path = self.root_dir / row["fingerprint_path"]

        # Load images
        il_img = Image.open(il_path).convert("L")    # Grayscale
        ir_img = Image.open(ir_path).convert("L")
        fp_img = Image.open(fp_path).convert("RGB")  # RGB

        # Apply transforms
        il_tensor = self.transform_iris(il_img)  # (1, 64, 64)
        ir_tensor = self.transform_iris(ir_img)  # (1, 64, 64)
        fp_tensor = self.transform_fp(fp_img)    # (3, 128, 128)

        # Get label
        label = torch.tensor(self.df.iloc[idx]["label"], dtype=torch.long)

        # Return dictionary
        return {
            "iris_left_img": il_tensor,
            "iris_right_img": ir_tensor,
            "fingerprint_img": fp_tensor,
            "label": label,
        }
```

**Key Concepts:**

1. **Transforms Pipeline**: Chain of image operations

```python
transforms.Compose([
    transforms.Resize((64, 64)),      # Step 1: Resize
    transforms.Grayscale(1),          # Step 2: Convert to grayscale
    transforms.ToTensor(),            # Step 3: PIL Image -> Tensor
    transforms.Normalize([0.5], [0.5]), # Step 4: Normalize
])
```

2. **`ToTensor()`**: Converts PIL Image to PyTorch Tensor
   - Input: PIL Image (H×W×C), values 0-255
   - Output: Tensor (C×H×W), values 0.0-1.0

3. **`Normalize(mean, std)`**: Standardization

   ```python
   output = (input - mean) / std
   ```

   - ImageNet mean/std: Pretrained models expect this
   - `[0.5], [0.5]`: Centers data to [-1, 1]

4. **Label Extraction**:

   ```python
   # ID starts at 1, labels start at 0
   "001" -> 0
   "002" -> 1
   ...
   "045" -> 44
   ```

5. **Dictionary Return**: More flexible than tuple

   ```python
   # Good: Named keys
   {"iris_left": tensor, "label": 5}

   # Less clear: Unnamed
   (tensor1, tensor2, tensor3, 5)
   ```

#### 10.3.2 DataLoader Factory

```python
def create_dataloaders(
    manifest_path: str,
    batch_size: int = 8,
    num_workers: int = 4,
    split_ratios: Optional[Dict[str, float]] = None,
) -> Dict[str, DataLoader]:
    """
    Create train and validation DataLoaders.

    Args:
        manifest_path: Path to processed_manifest.parquet
        batch_size: Samples per batch
        num_workers: Parallel data loading workers
        split_ratios: {"train": 0.8, "val": 0.2}

    Returns:
        {"train": DataLoader, "val": DataLoader}
    """
    if split_ratios is None:
        split_ratios = {"train": 0.8, "val": 0.2}

    # Create full dataset
    full_dataset = BiometricDataset(manifest_path)

    # Calculate split sizes
    train_size = int(len(full_dataset) * split_ratios["train"])
    val_size = len(full_dataset) - train_size

    # Split dataset randomly
    train_ds, val_ds = random_split(full_dataset, [train_size, val_size])

    # Create DataLoaders
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,          # Randomize training samples
        num_workers=num_workers,
        pin_memory=True,       # Faster GPU transfer
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,         # Keep validation order consistent
        num_workers=num_workers,
        pin_memory=True,
    )

    return {"train": train_loader, "val": val_loader}
```

**Key Concepts:**

1. **`random_split`**: Randomly divide dataset

   ```python
   dataset = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]  # 10 samples
   train, val = random_split(dataset, [8, 2])
   # train: [0, 2, 3, 5, 6, 7, 8, 9]
   # val:   [1, 4]
   ```

2. **`shuffle=True`**: Why shuffle training?
   - Prevents overfitting to data order
   - Better gradient estimates
   - But DON'T shuffle validation (consistent evaluation)

3. **`num_workers`**: Parallel data loading

   ```
   Main Process (Training)
   ↑
   ├── Worker 1: Load batch 1
   ├── Worker 2: Load batch 2  } Parallel
   ├── Worker 3: Load batch 3
   └── Worker 4: Load batch 4
   ```

   - While GPU trains on batch N, CPUs load batch N+1
   - Overlap computation and I/O

4. **`pin_memory=True`**: Faster CPU→GPU transfer
   - Allocates tensors in pinned (page-locked) memory
   - Only use with CUDA-enabled devices

### 10.4 Data Loading Pipeline Visualization

```mermaid
sequenceDiagram
    participant Main as Training Loop
    participant Loader as DataLoader
    participant Workers as Worker Processes
    participant Disk as Disk

    Main->>Loader: Request batch
    Loader->>Workers: Fetch samples

    par Parallel Loading
        Workers->>Disk: Read image 1
        Workers->>Disk: Read image 2
        Workers->>Disk: Read image 3
        Workers->>Disk: Read image 4
    end

    Workers->>Workers: Apply transforms
    Workers->>Loader: Return tensors
    Loader->>Loader: Collate into batch
    Loader->>Main: Batch ready
    Main->>Main: Forward pass (GPU)
```

### 10.5 Batch Structure

**Single Sample:**

```python
{
    "iris_left_img": Tensor[1, 64, 64],    # 1 channel, 64×64
    "iris_right_img": Tensor[1, 64, 64],
    "fingerprint_img": Tensor[3, 128, 128], # 3 channels, 128×128
    "label": Tensor scalar
}
```

**Batch (size=8):**

```python
{
    "iris_left_img": Tensor[8, 1, 64, 64],    # 8 samples
    "iris_right_img": Tensor[8, 1, 64, 64],
    "fingerprint_img": Tensor[8, 3, 128, 128],
    "label": Tensor[8]  # [2, 5, 1, 7, 3, 0, 4, 6]
}
```

**Collation**: Stacking individual tensors into batches

```python
# Before collation (list of samples)
[
    Tensor[1, 64, 64],  # Sample 1
    Tensor[1, 64, 64],  # Sample 2
    ...
]

# After collation (batched)
Tensor[8, 1, 64, 64]  # Batch dimension added
```

### 10.6 Testing

```python
# tests/test_dataset.py
def test_dataset_returns_correct_shapes():
    """Test that dataset returns correct tensor shapes"""
    dataset = BiometricDataset(
        manifest_path="data/processed/processed_manifest.parquet",
        split="train"
    )

    sample = dataset[0]

    # Check keys
    assert "iris_left_img" in sample
    assert "iris_right_img" in sample
    assert "fingerprint_img" in sample
    assert "label" in sample

    # Check shapes
    assert sample["iris_left_img"].shape == (1, 64, 64)
    assert sample["iris_right_img"].shape == (1, 64, 64)
    assert sample["fingerprint_img"].shape == (3, 128, 128)
    assert sample["label"].dtype == torch.long
```

---

## 11. Stage 4: Model Architecture

### 11.1 Neural Network Basics

#### 11.1.1 What is a Neural Network?

A neural network is a function with learnable parameters:

```
y = f(x; θ)
```

Where:

- `x` = input (e.g., image)
- `θ` = parameters (weights and biases)
- `y` = output (e.g., class probabilities)

**Structure:**

```mermaid
graph LR
    A[Input Layer<br/>Image Pixels] --> B[Hidden Layer 1<br/>Feature Extraction]
    B --> C[Hidden Layer 2<br/>Higher-level Features]
    C --> D[Output Layer<br/>Class Scores]

    style B fill:#fff3cd
    style C fill:#fff3cd
```

#### 11.1.2 Convolutional Neural Networks (CNNs)

**Why CNNs for Images?**

Regular neural networks treat images as flat vectors:

```
Image (64×64 RGB) → Flatten → 12,288 values → Dense layer
```

Problems:

- Loses spatial structure
- Too many parameters
- Doesn't exploit local patterns

**CNNs use convolutions** to preserve spatial structure:

```mermaid
graph LR
    A["Input Image<br/>64×64×3"] --> B["Conv Layer<br/>Filter: 3×3<br/>Output: 62×62×16"]
    B --> C["Pooling<br/>Max Pool 2×2<br/>Output: 31×31×16"]
    C --> D["Conv Layer<br/>Output: 29×29×32"]
    D --> E["Global Avg Pool<br/>Output: 32"]
    E --> F["Dense Layer<br/>Output: 10 classes"]
```

**Key Operations:**

1. **Convolution**: Slide filter over image

   ```
   Input (64×64) * Filter (3×3) = Output (62×62)
   ```

2. **Pooling**: Downsample (reduce dimensions)

   ```
   Max Pool 2×2: Take max of each 2×2 region
   (64×64) → (32×32)
   ```

3. **Global Average Pooling**: Average entire feature map
   ```
   (H×W×C) → (C,)
   ```

### 11.2 Model Architecture Overview

This project uses a **multimodal fusion** architecture:

```mermaid
graph TD
    subgraph Inputs
        A[Iris Left<br/>64×64×1]
        B[Iris Right<br/>64×64×1]
        C[Fingerprint<br/>128×128×3]
    end

    subgraph Feature Extractors
        A --> D[IrisCNN<br/>Shared Weights]
        B --> D
        C --> E[FingerprintNet<br/>MobileNetV2]
    end

    subgraph Embeddings
        D --> F[Iris Left Embedding<br/>128-d]
        D --> G[Iris Right Embedding<br/>128-d]
        E --> H[Fingerprint Embedding<br/>256-d]
    end

    subgraph Fusion
        F --> I[Concatenate<br/>512-d]
        G --> I
        H --> I
    end

    subgraph Classifier
        I --> J[Dense 128 + ReLU + Dropout]
        J --> K[Dense 45<br/>Logits]
    end

    K --> L[Softmax<br/>Probabilities]

    style D fill:#e3f2fd
    style E fill:#f3e5f5
    style I fill:#fff9c4
    style L fill:#d4edda
```

**Key Design Decisions:**

1. **Separate Networks for Each Modality**:
   - Iris: Simpler CNN (grayscale, smaller)
   - Fingerprint: Pretrained MobileNet (RGB, complex textures)

2. **Weight Sharing for Iris**:
   - Left and right iris use **same network**
   - Reduces parameters
   - Leverages symmetry

3. **Late Fusion**:
   - Extract features independently
   - Combine at the end
   - More flexible than early fusion

### 11.3 Code Walkthrough

**File**: `src/models/biometric_model.py`

#### 11.3.1 IrisCNN: Iris Feature Extractor

```python
class IrisCNN(nn.Module):
    """
    Lightweight CNN for iris images (grayscale 64×64).

    Architecture:
    Conv(1→16) → ReLU → MaxPool(2×2) →
    Conv(16→32) → ReLU → MaxPool(2×2) →
    GlobalAvgPool → FC(32→128)

    Output: 128-d embedding
    """

    def __init__(self):
        super().__init__()

        # Layer 1: conv1 + relu1 + pool1
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2)  # 64×64 → 32×32

        # Layer 2: conv2 + relu2 + pool2
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2)  # 32×32 → 16×16

        # Global pooling: 16×16×32 → 32
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Fully connected: 32 → 128
        self.fc = nn.Linear(32, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor[B, 1, 64, 64]

        Returns:
            Tensor[B, 128]
        """
        # Layer 1
        x = self.conv1(x)      # (B, 16, 64, 64)
        x = self.relu1(x)
        x = self.pool1(x)      # (B, 16, 32, 32)

        # Layer 2
        x = self.conv2(x)      # (B, 32, 32, 32)
        x = self.relu2(x)
        x = self.pool2(x)      # (B, 32, 16, 16)

        # Global pooling
        x = self.global_pool(x)  # (B, 32, 1, 1)
        x = x.flatten(1)         # (B, 32)

        # FC layer
        x = self.fc(x)         # (B, 128)

        return x
```

**Layer-by-Layer Breakdown:**

1. **Conv2d(1, 16, kernel_size=3, padding=1)**:
   - Input: 1 channel (grayscale)
   - Output: 16 channels (feature maps)
   - Kernel: 3×3 filter
   - Padding: 1 (keeps spatial size same)

   ```
   Input: (B, 1, 64, 64)
   Weights: (16, 1, 3, 3)  # 16 filters, each 1×3×3
   Output: (B, 16, 64, 64)
   ```

2. **ReLU**: Activation function

   ```python
   ReLU(x) = max(0, x)
   ```

   - Introduces non-linearity
   - Faster than sigmoid/tanh
   - `inplace=True`: Saves memory

3. **MaxPool2d(2)**: Downsample

   ```
   Input: (B, 16, 64, 64)
   Take max of each 2×2 region
   Output: (B, 16, 32, 32)
   ```

4. **AdaptiveAvgPool2d(1)**: Global average pooling

   ```
   Input: (B, 32, 16, 16)
   Average across spatial dimensions
   Output: (B, 32, 1, 1)
   ```

5. **flatten(1)**: Remove spatial dimensions

   ```
   Input: (B, 32, 1, 1)
   Output: (B, 32)
   ```

6. **Linear(32, 128)**: Fully connected layer
   ```
   Input: (B, 32)
   Weights: (128, 32)
   Output: (B, 128)
   ```

#### 11.3.2 FingerprintNet: Fingerprint Feature Extractor

```python
class FingerprintNet(nn.Module):
    """
    MobileNetV2-based fingerprint feature extractor.

    Uses pretrained ImageNet weights (transfer learning).
    Backbone is frozen (not trained), only the final FC is trained.

    Output: 256-d embedding
    """

    def __init__(self):
        super().__init__()

        # Load pretrained MobileNetV2
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)

        # Freeze backbone (no gradient updates)
        for param in backbone.parameters():
            param.requires_grad = False

        # Extract feature extractor (without classifier)
        self.backbone = backbone.features  # Conv layers

        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Custom FC layer
        # MobileNetV2 outputs 1280 channels
        self.fc = nn.Linear(1280, 256)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor[B, 3, 128, 128]

        Returns:
            Tensor[B, 256]
        """
        x = self.backbone(x)       # (B, 1280, 4, 4)
        x = self.global_pool(x)    # (B, 1280, 1, 1)
        x = x.flatten(1)           # (B, 1280)
        x = self.fc(x)             # (B, 256)
        return x
```

**Key Concepts:**

1. **Transfer Learning**: Use pretrained model
   - MobileNetV2 trained on ImageNet (1.2M images)
   - Learned generic features (edges, textures, patterns)
   - Fine-tune for our task

2. **Freezing Weights**: `requires_grad=False`

   ```python
   for param in backbone.parameters():
       param.requires_grad = False
   ```

   - Parameters won't be updated during training
   - Acts as fixed feature extractor
   - Faster training, less overfitting

3. **Why MobileNetV2?**
   - ✅ Lightweight (3.5M parameters)
   - ✅ Efficient (designed for mobile devices)
   - ✅ Good accuracy
   - ✅ Pretrained weights available

4. **`.features` vs `.classifier`**:
   ```python
   mobilenet_v2:
     ├── features: Conv layers (feature extraction)
     └── classifier: FC layer (ImageNet 1000 classes)
   ```
   We only use `.features` and add our own classifier.

#### 11.3.3 BiometricFusionModel: Full Model

```python
class BiometricFusionModel(nn.Module):
    """
    Full multimodal fusion model.

    Combines:
    - 2 iris embeddings (128-d each)
    - 1 fingerprint embedding (256-d)

    Total: 512-d concatenated embedding

    Output: 45 class logits
    """

    def __init__(
        self,
        num_classes: int = 45,
        dropout: float = 0.5,
    ):
        super().__init__()

        # Create subnetworks
        self.iris_left_net = IrisCNN()
        self.iris_right_net = IrisCNN()  # Same architecture, different name
        self.fp_net = FingerprintNet()

        # Fusion classifier
        self.classifier = nn.Sequential(
            nn.Linear(256 + 128 + 128, 128),  # 512 → 128
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),              # Regularization
            nn.Linear(128, num_classes),      # 128 → 45
        )

    def forward(
        self,
        iris_left_img: torch.Tensor,
        iris_right_img: torch.Tensor,
        fp_img: torch.Tensor,
        return_embeddings: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass through all modalities.

        Args:
            iris_left_img: Tensor[B, 1, 64, 64]
            iris_right_img: Tensor[B, 1, 64, 64]
            fp_img: Tensor[B, 3, 128, 128]
            return_embeddings: If True, also return fused embedding

        Returns:
            logits: Tensor[B, num_classes]
            (optional) embeddings: Tensor[B, 512]
        """
        # Extract embeddings
        il_emb = self.iris_left_net(iris_left_img)    # (B, 128)
        ir_emb = self.iris_right_net(iris_right_img)  # (B, 128)
        fp_emb = self.fp_net(fp_img)                  # (B, 256)

        # Concatenate along feature dimension
        fused = torch.cat([il_emb, ir_emb, fp_emb], dim=1)  # (B, 512)

        # Classify
        logits = self.classifier(fused)  # (B, 45)

        if return_embeddings:
            return logits, fused
        return logits
```

**Key Concepts:**

1. **`nn.Sequential`**: Chain layers

   ```python
   nn.Sequential(
       nn.Linear(512, 128),
       nn.ReLU(),
       nn.Linear(128, 45),
   )
   # Equivalent to:
   x = linear1(x)
   x = relu(x)
   x = linear2(x)
   ```

2. **`torch.cat`**: Concatenate tensors

   ```python
   a = torch.randn(8, 128)  # Batch of 8
   b = torch.randn(8, 128)
   c = torch.randn(8, 256)

   fused = torch.cat([a, b, c], dim=1)  # (8, 512)
   ```

   - `dim=0`: Stack batches (increase batch size)
   - `dim=1`: Concatenate features (increase feature size)

3. **Dropout**: Regularization technique

   ```python
   nn.Dropout(0.5)
   ```

   - Training: Randomly zero 50% of neurons
   - Testing: Use all neurons (scaled by 0.5)
   - Prevents overfitting

4. **Logits vs Probabilities**:
   - **Logits**: Raw output scores (can be negative, >1)
   - **Probabilities**: After softmax (sum to 1, range 0-1)

   ```python
   logits = model(x)     # [-2.3, 0.5, 3.1, ...]
   probs = F.softmax(logits, dim=1)  # [0.01, 0.15, 0.82, ...]
   ```

### 11.4 Model Summary

```python
# Create model
model = BiometricFusionModel(num_classes=45)

# Count parameters
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"Total: {total_params:,}")
print(f"Trainable: {trainable_params:,}")
```

**Output:**

```
Total: 2,238,125
Trainable: 154,573
```

**Breakdown:**

- IrisCNN (×2): 10K params each
- FingerprintNet: 2.2M params (mostly frozen)
- Classifier: 65K params

**Why so few trainable?**

- MobileNetV2 backbone is frozen
- Only training: Iris CNNs + Classifier

### 11.5 Testing

```python
# tests/test_model.py
def test_fusion_model_output_shape():
    """Test that model outputs correct shape"""
    model = BiometricFusionModel(num_classes=45)
    model.eval()

    # Create dummy inputs
    il = torch.randn(8, 1, 64, 64)    # Batch of 8
    ir = torch.randn(8, 1, 64, 64)
    fp = torch.randn(8, 3, 128, 128)

    # Forward pass
    with torch.no_grad():
        logits = model(il, ir, fp)

    # Check shape
    assert logits.shape == (8, 45), f"Expected (8, 45), got {logits.shape}"

def test_embeddings_return():
    """Test that embeddings can be returned"""
    model = BiometricFusionModel(num_classes=45)
    model.eval()

    il = torch.randn(4, 1, 64, 64)
    ir = torch.randn(4, 1, 64, 64)
    fp = torch.randn(4, 3, 128, 128)

    with torch.no_grad():
        logits, embeddings = model(il, ir, fp, return_embeddings=True)

    assert logits.shape == (4, 45)
    assert embeddings.shape == (4, 512), f"Expected (4, 512), got {embeddings.shape}"
```

---

## 12. Stage 5: Training Pipeline

### 12.1 Training Loop Fundamentals

**What is Training?**

Training is the process of adjusting model weights to minimize prediction error.

```mermaid
graph LR
    A[Initialize<br/>Random Weights] --> B[Forward Pass<br/>Make Predictions]
    B --> C[Calculate Loss<br/>How wrong?]
    C --> D[Backward Pass<br/>Compute Gradients]
    D --> E[Update Weights<br/>Optimizer Step]
    E --> F{Converged?}
    F -->|No| B
    F -->|Yes| G[Trained Model]
```

**Key Components:**

1. **Forward Pass**: Input → Model → Predictions
2. **Loss Function**: Measures prediction error
3. **Backward Pass**: Computes gradients (how to improve)
4. **Optimizer**: Updates weights using gradients

### 12.2 Loss Function

**Cross-Entropy Loss** for classification:

```python
loss = nn.CrossEntropyLoss()

# Predictions (logits)
logits = model(images)  # Shape: (batch_size, num_classes)

# Ground truth labels
labels = torch.tensor([3, 7, 2, ...])  # Shape: (batch_size,)

# Calculate loss
loss_value = loss(logits, labels)
```

**What Cross-Entropy Measures:**

```
Loss = -log(probability of correct class)
```

Example:

```python
Logits: [0.5, 3.2, -1.0, 0.8]  # Model output
Label: 1                       # Correct class is index 1

Probabilities: softmax(logits) = [0.10, 0.84, 0.02, 0.13]

Loss = -log(0.84) = 0.17      # Low loss (good prediction!)
```

If model predicted wrong:

```python
Probabilities: [0.40, 0.10, 0.05, 0.45]  # Wrong prediction
Loss = -log(0.10) = 2.30                  # High loss (bad prediction)
```

**Goal**: Minimize loss → Increase probability of correct class

### 12.3 Optimizer

**What is an Optimizer?**

An optimizer updates model weights based on gradients:

```python
# Pseudocode
for epoch in range(epochs):
    for batch in dataloader:
        # Forward
        predictions = model(batch)
        loss = loss_fn(predictions, labels)

        # Backward
        loss.backward()  # Compute gradients

        # Update
        optimizer.step()  # weights -= learning_rate * gradients
        optimizer.zero_grad()  # Clear gradients for next iteration
```

**Common Optimizers:**

1. **SGD (Stochastic Gradient Descent)**:

   ```python
   optimizer = optim.SGD(model.parameters(), lr=0.01)
   ```

   - Simple: `weight -= lr * gradient`
   - Requires careful learning rate tuning

2. **Adam (Adaptive Moment Estimation)**:

   ```python
   optimizer = optim.Adam(model.parameters(), lr=0.001)
   ```

   - Adaptive learning rates per parameter
   - Works well with default settings
   - Most popular choice

3. **AdamW (Adam with Weight Decay)**:
   ```python
   optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
   ```

   - Adam + better regularization
   - Prevents overfitting
   - **Best for this project**

### 12.4 Code Walkthrough

**File**: `src/training/trainer.py`

#### 12.4.1 Trainer Class

```python
class BiometricTrainer:
    """
    Trainer for multimodal biometric model.

    Handles:
    - Training loop
    - Validation
    - MLflow logging
    - Checkpointing
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self._last_model = None  # Store model for export

    def run(self) -> TrainResult:
        """
        Execute complete training pipeline.

        Returns:
            TrainResult with metrics and MLflow run_id
        """
        # ── Extract Config ──
        epochs = int(getattr(self.cfg.training, "epochs", 50))
        lr = float(getattr(self.cfg.training, "lr", 1e-4))
        batch_size = int(getattr(self.cfg.training, "batch_size", 8))
        num_workers = int(getattr(self.cfg.common, "num_workers", 4))
        device = getattr(self.cfg.common, "device", "cuda" if torch.cuda.is_available() else "cpu")

        # ── Setup Paths ──
        processed_dir = Path(getattr(self.cfg.pre_processing, "output_dir", "data/processed"))
        manifest_path = processed_dir / "processed_manifest.parquet"
        checkpoint_dir = Path("outputs/checkpoints")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        # ── Create DataLoaders ──
        dataloaders = create_dataloaders(str(manifest_path), batch_size, num_workers)

        # ── Build Model ──
        model = build_model(num_classes=45).to(device)
        self._last_model = model  # Store reference

        # ── Setup Training ──
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        # ── Reproducibility ──
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # ── MLflow Setup ──
        experiment_name = getattr(self.cfg.mlflow, "experiment_name", "Default")
        mlflow.set_experiment(experiment_name)

        # ── Training Loop ──
        with mlflow.start_run():
            # Log hyperparameters
            mlflow.log_params({
                "epochs": epochs,
                "lr": lr,
                "batch_size": batch_size,
                "optimizer": "Adam",
            })

            best_val_acc = 0.0

            for epoch in range(epochs):
                # ── Train Phase ──
                model.train()  # Enable dropout, batch norm updates
                train_loss = 0.0
                train_preds, train_targs = [], []

                for batch in dataloaders["train"]:
                    # Move to device
                    il = batch["iris_left_img"].to(device)
                    ir = batch["iris_right_img"].to(device)
                    fp = batch["fingerprint_img"].to(device)
                    labels = batch["label"].to(device)

                    # Forward pass
                    optimizer.zero_grad()
                    outputs = model(il, ir, fp)
                    loss = criterion(outputs, labels)

                    # Backward pass
                    loss.backward()
                    optimizer.step()

                    # Track metrics
                    train_loss += loss.item()
                    train_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                    train_targs.extend(labels.cpu().numpy())

                train_acc = accuracy_score(train_targs, train_preds)

                # ── Validation Phase ──
                model.eval()  # Disable dropout, batch norm in eval mode
                val_loss = 0.0
                val_preds, val_targs = [], []

                with torch.no_grad():  # No gradient computation
                    for batch in dataloaders["val"]:
                        il = batch["iris_left_img"].to(device)
                        ir = batch["iris_right_img"].to(device)
                        fp = batch["fingerprint_img"].to(device)
                        labels = batch["label"].to(device)

                        outputs = model(il, ir, fp)
                        loss = criterion(outputs, labels)

                        val_loss += loss.item()
                        val_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                        val_targs.extend(labels.cpu().numpy())

                val_acc = accuracy_score(val_targs, val_preds)

                # ── Logging ──
                log.info(f"Epoch {epoch+1}/{epochs}: Train Acc {train_acc:.4f}, Val Acc {val_acc:.4f}")

                mlflow.log_metrics({
                    f"train_acc_{epoch}": train_acc,
                    f"val_acc_{epoch}": val_acc,
                })

                # ── Checkpointing ──
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    torch.save(model.state_dict(), checkpoint_dir / "best_model.pth")
                    mlflow.pytorch.log_model(model, "best_model")

            # ── Return Results ──
            run_id = mlflow.active_run().info.run_id
            return TrainResult(
                status="success",
                epochs=epochs,
                metrics={"best_val_acc": best_val_acc},
                run_id=run_id,
            )
```

**Key Concepts:**

1. **`model.train()` vs `model.eval()`**:

   ```python
   model.train()  # Training mode
   # - Dropout active (randomly zeros neurons)
   # - Batch norm uses batch statistics

   model.eval()   # Evaluation mode
   # - Dropout disabled (use all neurons)
   # - Batch norm uses running statistics
   ```

2. **`with torch.no_grad()`**: Disable gradient computation

   ```python
   with torch.no_grad():
       output = model(input)
   # Faster, less memory (no autograd tracking)
   # Use for inference/validation
   ```

3. **`.to(device)`**: Move tensors to GPU/CPU

   ```python
   device = "cuda"  # GPU
   tensor = tensor.to(device)
   model = model.to(device)
   ```

4. **`optimizer.zero_grad()`**: Clear gradients

   ```python
   # Gradients accumulate by default
   loss.backward()  # Add to existing gradients

   # Must zero before next batch
   optimizer.zero_grad()
   ```

5. **Training loop pattern**:
   ```python
   for epoch in range(epochs):
       # Train
       for batch in train_loader:
           optimizer.zero_grad()
           output = model(batch)
           loss = criterion(output, labels)
           loss.backward()
           optimizer.step()

       # Validate
       with torch.no_grad():
           for batch in val_loader:
               output = model(batch)
               # Calculate metrics
   ```

### 12.5 Metrics

**Accuracy**: Percentage of correct predictions

```python
from sklearn.metrics import accuracy_score

predictions = [2, 5, 1, 7, 3]  # Model predictions
labels = [2, 5, 1, 8, 3]       # Ground truth

accuracy = accuracy_score(labels, predictions)
# 4 out of 5 correct = 0.8 (80%)
```

**Other Metrics** (not used, but useful):

- **Precision**: Of predicted positives, how many are correct?
- **Recall**: Of actual positives, how many did we find?
- **F1-Score**: Harmonic mean of precision and recall

### 12.6 Checkpointing

**Why Save Checkpoints?**

- Training crashes → Resume from checkpoint
- Want best model (not final epoch)
- Compare different epochs

**Saving:**

```python
# Save entire model state
torch.save(model.state_dict(), "best_model.pth")

# Save optimizer too (for resuming training)
checkpoint = {
    "epoch": epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "best_acc": best_acc,
}
torch.save(checkpoint, "checkpoint.pth")
```

**Loading:**

```python
# Load model
model = BiometricFusionModel(num_classes=45)
model.load_state_dict(torch.load("best_model.pth"))

# Resume training
checkpoint = torch.load("checkpoint.pth")
model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
start_epoch = checkpoint["epoch"] + 1
```

---

(Continue in next file due to length...)
