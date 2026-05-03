# Multimodal Biometric MLOps — Model Architecture Deep-Dive

> **Audience:** Anyone who wants to truly understand _every line_ of `src/models/biometric_model.py`, the mathematics behind each layer, why design decisions were made, and how the pieces fit together.  
> **Prerequisites:** Basic Python. No prior deep-learning experience required — all concepts are explained from first principles.

---

## Table of Contents

1. [Problem Framing — What the Model Must Do](#1-problem-framing--what-the-model-must-do)
2. [How Neural Networks Learn — Core Concepts](#2-how-neural-networks-learn--core-concepts)
3. [Convolutional Neural Networks Explained](#3-convolutional-neural-networks-explained)
4. [IrisCNN — Architecture & Every Layer](#4-iriscnn--architecture--every-layer)
5. [FingerprintNet — MobileNetV2 Transfer Learning](#5-fingerprintnet--mobilenetv2-transfer-learning)
6. [BiometricFusionModel — Combining All Modalities](#6-biometricfusionmodel--combining-all-modalities)
7. [Loss Function — CrossEntropyLoss](#7-loss-function--crossentropyloss)
8. [Image Preprocessing & Transforms](#8-image-preprocessing--transforms)
9. [Parameter Count & Memory Budget](#9-parameter-count--memory-budget)
10. [The `build_model` Factory](#10-the-build_model-factory)
11. [Design Decisions FAQ](#11-design-decisions-faq)
12. [Debugging the Model](#12-debugging-the-model)

---

## 1. Problem Framing — What the Model Must Do

### 1.1 The Task

This is a **multi-class classification** problem:

```
Input:  Three images for one person
           iris_left_img   — grayscale,  64×64 pixels
           iris_right_img  — grayscale,  64×64 pixels
           fingerprint_img — RGB colour, 128×128 pixels

Output: One integer in [0, 44] — which of 45 known subjects this person is
```

### 1.2 Why This Is Hard

- **Small dataset**: 45 subjects, one sample each → extremely limited training data.
- **High-dimensional input**: Three images = thousands of raw pixels. The model must find which pixel patterns matter without memorising the entire training set.
- **Multiple modalities**: Each biometric type has different statistical properties. Iris texture is fine-grained and circular; fingerprints have ridge-flow patterns. A single network architecture cannot be optimal for both.

### 1.3 The Solution Strategy

```mermaid
graph TB
    PROB["Hard problem:\nfuse 3 different image types\nwith tiny dataset"]
    PROB --> S1["Divide: give each\nmodality its own network"]
    PROB --> S2["Transfer: use ImageNet\npre-training for fingerprints"]
    PROB --> S3["Unite: concatenate\nall embeddings, then classify"]
    S1 & S2 & S3 --> SOL["Three-branch\nfusion model"]
```

---

## 2. How Neural Networks Learn — Core Concepts

### 2.1 Parameters (Weights & Biases)

A neural network is a mathematical function with millions of **parameters** — numbers that the network adjusts during training to make its predictions more accurate.

```python
# A single neuron: weighted sum → nonlinearity
output = relu(w1*x1 + w2*x2 + w3*x3 + bias)
# w1, w2, w3, bias are PARAMETERS — learned from data
```

Before training, parameters are initialised randomly. Training is the process of finding parameter values that make the network output correct answers.

### 2.2 The Training Loop (Highly Simplified)

```
1. FORWARD PASS:  feed images through network → get predicted class probabilities
2. LOSS:          compare predictions to true labels → get a single number (loss)
                  loss is HIGH when predictions are wrong; LOW when correct
3. BACKWARD PASS: compute gradient (∂loss/∂each_weight) — how much each weight
                  contributed to the error
4. UPDATE:        nudge each weight in the direction that reduces the loss
                  weight ← weight − lr × gradient
5. REPEAT for millions of batches over many epochs
```

### 2.3 Tensors

PyTorch works with **tensors** — multi-dimensional arrays. Every image, every activation, every weight is a tensor.

```python
import torch

# A batch of 8 grayscale 64×64 images
x = torch.zeros(8, 1, 64, 64)
# Dimension meaning: [batch_size, channels, height, width]
# Shape notation: [B, C, H, W]

# After a convolution with 16 filters:
# Shape becomes: [8, 16, 64, 64]  — same spatial, more channels
```

### 2.4 `nn.Module` — The Base Class for All Networks

Every network component in PyTorch is a subclass of `nn.Module`:

```python
class MyLayer(nn.Module):
    def __init__(self):
        super().__init__()           # ← ALWAYS call this first
        self.weight = nn.Parameter(torch.randn(10, 5))  # registered as trainable
        # OR use built-in layers which auto-register their parameters:
        self.linear = nn.Linear(5, 10)

    def forward(self, x):            # ← called when you do model(x)
        return self.linear(x)

layer = MyLayer()
out = layer(torch.randn(4, 5))      # calls forward() internally
```

`nn.Module` provides:

- Automatic parameter registration (so the optimizer can find all weights)
- `.to(device)` to move all parameters to GPU
- `.train()` / `.eval()` mode switching
- `.state_dict()` / `load_state_dict()` for serialisation

---

## 3. Convolutional Neural Networks Explained

### 3.1 Why Convolutions for Images?

A fully-connected layer applied to a 64×64 image would have 4,096 inputs. A single hidden layer of 1,000 neurons would need 4,096,000 weights — and it ignores spatial structure (a pixel at position (3,3) is treated identically to position (30,30)).

A **convolution** instead applies a small filter (e.g. 3×3 = 9 weights) **everywhere** in the image. This gives two advantages:

1. **Parameter sharing** — the same 9 weights detect the same pattern (edge, corner, ridge) anywhere in the image.
2. **Translation equivariance** — if a pattern shifts right, the activation map shifts right correspondingly.

### 3.2 The Convolution Operation

```
Filter (3×3):         Image patch (3×3):        Result (1 value):
┌─────────────┐       ┌───────────────────┐
│  0  1  0    │       │  12   5  30       │       0×12 + 1×5 + 0×30
│ -1  0  1    │  ●    │   4  18   7       │  =  + (-1)×4 + 0×18 + 1×7
│  0 -1  0    │       │  22  11   3       │     + 0×22 + (-1)×11 + 0×3
└─────────────┘       └───────────────────┘  =  -5     (one output pixel)
```

This filter is slid over every position in the image, producing one output pixel per position → the **feature map** (or **activation map**).

**16 filters** → 16 feature maps stacked → shape `[B, 16, H, W]`.

### 3.3 `nn.Conv2d` Parameters

```python
nn.Conv2d(
    in_channels=1,      # number of input channels (1 for grayscale, 3 for RGB)
    out_channels=16,    # number of filters (= number of output channels)
    kernel_size=3,      # filter is 3×3
    padding=1,          # pad 1 pixel on each side so output H,W = input H,W
)
```

**`padding=1` effect on shape:**

```
Input:   [B, 1, 64, 64]
Without padding → [B, 16, 62, 62]   (3×3 kernel "eats" 2 rows/cols)
With padding=1  → [B, 16, 64, 64]   (pad 1 on each side → 64+2=66 before conv → 64 after)
```

**Number of parameters:**

```
Conv2d(in_channels=C_in, out_channels=C_out, kernel_size=K):
params = C_in × C_out × K × K + C_out (bias)

For Conv2d(1, 16, 3, padding=1):
params = 1 × 16 × 3 × 3 + 16 = 144 + 16 = 160
```

### 3.4 ReLU — Activation Function

```python
nn.ReLU(inplace=True)
```

**ReLU formula:**
$$\text{ReLU}(x) = \max(0, x)$$

```
Input:  [-3.2,  0.4, -0.1,  2.7,  0.0]
Output: [ 0.0,  0.4,  0.0,  2.7,  0.0]
```

**Why ReLU?**

- Negative activations → zero (sparse representations)
- Positive activations → unchanged (gradient = 1, no vanishing gradient)
- Extremely fast to compute
- Without a nonlinearity like ReLU, stacking layers would collapse to a single linear transformation (useless)

**`inplace=True`:** Modifies the tensor in-place instead of allocating a new one — saves memory with no correctness change.

### 3.5 MaxPool2d — Spatial Downsampling

```python
nn.MaxPool2d(kernel_size=2)
```

Takes the maximum value in each 2×2 non-overlapping patch:

```
Input [4×4]:          After MaxPool2d(2) [2×2]:
┌───────────────┐     ┌───────────┐
│  1   3  2  5  │     │  3  5     │
│  2   1  4  2  │ →   │  7  6     │
│  6   7  3  1  │     └───────────┘
│  2   4  5  6  │
└───────────────┘
```

**Effect on shape:**

```
Input:  [B, C, H, W]
Output: [B, C, H//2, W//2]
```

**Why MaxPool?**

- Reduces spatial size → fewer parameters in subsequent layers
- Retains the strongest activations (a filter that fired strongly keeps its signal)
- Provides some translation invariance (a feature can shift within the 2×2 region and still be detected)

### 3.6 AdaptiveAvgPool2d — Global Average Pooling

```python
nn.AdaptiveAvgPool2d(1)   # output_size=1 → each channel collapses to one number
```

Computes the **mean** over the entire spatial extent of each channel:

```
Input [B, 32, 16, 16]:
   Each of the 32 channels is a 16×16 grid of activation values
   → Average all 256 values in each channel → 32 scalar values

Output: [B, 32, 1, 1]          after .flatten(1): [B, 32]
```

**Why this instead of a fixed fully-connected layer?**

- **Input-size invariant**: works on any H×W input because it always outputs `[B, C, 1, 1]`
- **No spatial information needed after this point**: the embedding should capture "does this filter fire at all" not "where does it fire"
- **Fewer parameters**: a `Linear(32×16×16, 128)` = 2,621,440 params; `Linear(32, 128)` = 4,224 params

---

## 4. IrisCNN — Architecture & Every Layer

**File:** `src/models/biometric_model.py`, class `IrisCNN`

### 4.1 Full Architecture Diagram

```mermaid
graph TB
    IN["Input: Iris image\n[B, 1, 64, 64]\n1-channel grayscale"]

    subgraph BLOCK1["Block 1"]
        C1["conv1: Conv2d(1→16, 3×3, pad=1)\n[B, 1, 64, 64] → [B, 16, 64, 64]\n160 parameters"]
        R1["relu1: ReLU(inplace=True)\n[B, 16, 64, 64] — shape unchanged"]
        P1["pool1: MaxPool2d(2)\n[B, 16, 64, 64] → [B, 16, 32, 32]"]
    end

    subgraph BLOCK2["Block 2"]
        C2["conv2: Conv2d(16→32, 3×3, pad=1)\n[B, 16, 32, 32] → [B, 32, 32, 32]\n4,640 parameters"]
        R2["relu2: ReLU(inplace=True)\n[B, 32, 32, 32] — shape unchanged"]
        P2["pool2: MaxPool2d(2)\n[B, 32, 32, 32] → [B, 32, 16, 16]"]
    end

    subgraph HEAD["Head"]
        GAP["global_pool: AdaptiveAvgPool2d(1)\n[B, 32, 16, 16] → [B, 32, 1, 1]"]
        FL["flatten(1)\n[B, 32, 1, 1] → [B, 32]"]
        FC["fc: Linear(32, 128)\n[B, 32] → [B, 128]\n4,224 parameters"]
    end

    IN --> C1 --> R1 --> P1 --> C2 --> R2 --> P2 --> GAP --> FL --> FC

    OUT["Output: Iris embedding\n[B, 128]"]
    FC --> OUT

    style BLOCK1 fill:#e8f4f8
    style BLOCK2 fill:#e8f4f8
    style HEAD fill:#f0f8e8
```

### 4.2 The Actual Code

```python
class IrisCNN(nn.Module):
    """Shared CNN for iris (grayscale 64x64 → 128-d). Matches Keras."""
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU(inplace=True)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU(inplace=True)
        self.pool2 = nn.MaxPool2d(2)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(32, 128)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool1(self.relu1(self.conv1(x)))   # Block 1
        x = self.pool2(self.relu2(self.conv2(x)))   # Block 2
        x = self.global_pool(x).flatten(1)          # Spatial → vector
        x = self.fc(x)                              # Project to 128-d
        return x
```

### 4.3 Layer-by-Layer Explanation

#### `self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)` — First Convolution

- **Input channel = 1** because iris images are **grayscale** (see Section 8 — transforms convert to "L" mode)
- **16 output channels** = 16 different 3×3 filters, each learning to detect a different low-level feature (edges at different orientations, blobs, ridges)
- **`padding=1`** preserves spatial size: 64 → 64

**What these 16 filters learn:** Early conv layers in image networks typically learn Gabor-like filters — oriented edge detectors. For iris images, these capture the spoke-like radial texture of the iris stroma.

```
Parameters: 1 × 16 × 3 × 3 + 16 bias = 160
```

#### `self.relu1 = nn.ReLU(inplace=True)` — Nonlinearity

Every negative activation becomes zero. Only the filter responses that "fired" (found their pattern) are kept.

#### `self.pool1 = nn.MaxPool2d(2)` — Halve Spatial Size

`64×64 → 32×32`. After the first block, we have 16 channels of 32×32 feature maps — a compact representation of low-level features.

#### `self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)` — Second Convolution

- **Input = 16** channels (output of Block 1)
- **Output = 32** channels (double the number of filters)
- Each of the 32 filters operates on all 16 input channels simultaneously — it can learn patterns that combine multiple low-level features (e.g. "a vertical edge followed by a circular arc" → textural pattern in iris)

```
Parameters: 16 × 32 × 3 × 3 + 32 bias = 4,640
```

**Why double the channels after pooling?** This is a standard CNN design heuristic: when you halve the spatial size, double the channels to maintain the overall "information capacity" of the representation.

#### `self.pool2 = nn.MaxPool2d(2)` — Halve Again

`32×32 → 16×16`. After Block 2: `[B, 32, 16, 16]` — 32 channels of 16×16 feature maps.

#### `self.global_pool = nn.AdaptiveAvgPool2d(1)` — Collapse to 1×1

`[B, 32, 16, 16] → [B, 32, 1, 1]`

Each of the 32 channels is averaged to a single scalar — "how much, on average, did this feature fire across the entire iris?"

#### `.flatten(1)` — Remove Spatial Dimensions

`[B, 32, 1, 1] → [B, 32]`

`flatten(1)` flattens starting from dimension 1, keeping the batch dimension 0 intact.

#### `self.fc = nn.Linear(32, 128)` — Project to Embedding Space

`[B, 32] → [B, 128]`

A fully-connected layer projects 32 pooled features into a 128-dimensional embedding space. Why 128?

- Large enough to capture inter-subject differences
- Small enough to be trainable with 45 samples
- Matches the Keras notebook this project replicates

```
Parameters: 32 × 128 + 128 bias = 4,224
```

**Total IrisCNN parameters: 9,024** (per instance)

### 4.4 Why Grayscale for Iris?

Iris texture is a **structural** property, not a colour property. The melanin pigmentation that gives eyes their colour (brown, blue, green) is largely uniform across the iris. The discriminating information is in the fine texture: crypts, furrows, collarette patterns — all visible in grayscale.

Converting to grayscale (`PIL.Image.convert("L")`) also halves the input channels (3→1), reducing model size by 3× in the first convolution layer.

### 4.5 Independent vs Shared Weights: The Design Choice

The class is called `IrisCNN` with a docstring saying "Shared CNN" — but in `BiometricFusionModel`, there are **two separate instances**:

```python
self.iris_left_net  = IrisCNN()    # ← separate set of weights
self.iris_right_net = IrisCNN()    # ← separate set of weights
```

**Consequence:** Left and right iris networks start with different random initialisations and learn independently during training. This allows:

- Left iris network to specialise in left-eye texture patterns
- Right iris network to independently learn right-eye patterns

**The alternative (true shared weights)** would be a single instance applied to both:

```python
self.iris_extractor = IrisCNN()    # ← would be shared
# ...
il_emb = self.iris_extractor(iris_left_img)
ir_emb = self.iris_extractor(iris_right_img)
```

True sharing halves the iris parameters but forces both eyes to use the same feature detector. Given the 45-sample dataset, independent networks still only add 9K parameters — a negligible difference.

---

## 5. FingerprintNet — MobileNetV2 Transfer Learning

**File:** `src/models/biometric_model.py`, class `FingerprintNet`

### 5.1 Full Architecture Diagram

```mermaid
graph TB
    IN["Input: Fingerprint image\n[B, 3, 128, 128]\n3-channel RGB"]

    subgraph FROZEN["MobileNetV2 backbone.features (FROZEN)"]
        S0["Stem: Conv2d(3→32, 3×3, stride=2, pad=1)\n[B, 3, 128, 128] → [B, 32, 64, 64]"]
        IB["18× Inverted Residual Bottleneck blocks\nChannels: 16→24→32→64→96→160→320"]
        S_LAST["Final Conv: Conv2d(320→1280, 1×1)\n→ [B, 1280, H', W'] (H'≈4)"]
        S0 --> IB --> S_LAST
    end

    subgraph TRAINABLE["Custom Head (TRAINABLE)"]
        GAP["global_pool: AdaptiveAvgPool2d(1)\n[B, 1280, H', W'] → [B, 1280, 1, 1]"]
        FL["flatten(1)\n[B, 1280, 1, 1] → [B, 1280]"]
        FC["fc: Linear(1280, 256)\n[B, 1280] → [B, 256]\n327,936 parameters"]
    end

    IN --> FROZEN --> GAP --> FL --> FC

    OUT["Output: Fingerprint embedding\n[B, 256]"]
    FC --> OUT

    style FROZEN fill:#ffe5e5
    style TRAINABLE fill:#e8f4f8
```

### 5.2 The Actual Code

```python
class FingerprintNet(nn.Module):
    """MobileNetV2 for fingerprint (RGB → 256-d GAP). Frozen backbone."""
    def __init__(self):
        super().__init__()
        backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
        # Freeze backbone — no gradients flow through it
        for param in backbone.parameters():
            param.requires_grad = False
        self.backbone = backbone.features    # ← only the convolutional layers
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1280, 256)       # 1280 = last channel count in MobileNetV2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)                    # [B, 1280, H', W']
        x = self.global_pool(x).flatten(1)      # [B, 1280]
        x = self.fc(x)                          # [B, 256]
        return x
```

### 5.3 Transfer Learning — The Core Concept

**The fundamental idea:** A network trained on ImageNet (1.2 million images, 1000 classes) has learned to detect a rich hierarchy of visual features:

```
Layer 1–2:   Edges, gradients, colour blobs         (universal)
Layer 3–5:   Corners, curves, texture primitives     (universal)
Layer 6–10:  Object parts (wheels, eyes, fur)        (task-specific for ImageNet)
Last layers: Category-level detectors               (ImageNet-specific)
```

The **early layers are universal** — the features they detect (edges, curves, texture) are just as useful for fingerprints as for dogs and cars. We get all of this for free by using pretrained weights, rather than learning it from scratch with only 45 samples.

```mermaid
graph LR
    subgraph IMAGENET["ImageNet Pre-training (1.2M images)"]
        I1["All layers learn\nrich visual features"]
    end
    subgraph OURS["Our Task (45 samples)"]
        O1["Backbone frozen:\nuse learned features as-is"]
        O2["FC head trained:\nadapt 1280 → 256"]
    end
    IMAGENET -->|"copy weights"| O1
    O1 --> O2
```

### 5.4 Why MobileNetV2 Specifically?

#### The Architecture at a Glance

MobileNetV2 is built from **Inverted Residual Bottleneck** blocks:

```mermaid
graph TB
    subgraph IRB["Inverted Residual Bottleneck (one block)"]
        IN["[B, C_in, H, W]"]
        PW1["Pointwise Conv (1×1)\nC_in → C_in × t (expansion factor t=6)\nExpands channels"]
        DW["Depthwise Conv (3×3)\nOne filter per channel\nNo inter-channel mixing"]
        PW2["Pointwise Conv (1×1)\nC_in×t → C_out\nCompresses channels"]
        ADD["Residual add\n(only if C_in == C_out and stride==1)"]
        IN --> PW1 --> DW --> PW2 --> ADD
        IN -.->|"skip connection"| ADD
    end
```

**Depthwise Separable Convolution** is the key innovation:

| Standard Conv2d(C_in, C_out, 3×3)             | Depthwise + Pointwise                                          |
| --------------------------------------------- | -------------------------------------------------------------- |
| Every output channel mixes all input channels | Depthwise: one filter per input channel (no cross-channel)     |
| Params: C_in × C_out × 9                      | Depthwise params: C_in × 9                                     |
|                                               | Pointwise params: C_in × C_out × 1                             |
| Example: 64→128: 73,728 params                | Example: 64→128: 64×9 + 64×128 = 8,768 params (**8.4× fewer**) |

**Why "inverted" residual?** Standard ResNet bottlenecks compress (`wide → narrow → wide`). MobileNetV2 expands (`narrow → wide → narrow`) with the expansion happening inside the depthwise conv to capture richer features, then compresses back. The residual connection is between the narrow ends.

#### Comparison with Alternatives

| Architecture    | Params   | Top-1 Acc | Suited for edge? |
| --------------- | -------- | --------- | ---------------- |
| VGG-16          | 138M     | 71.3%     | No               |
| ResNet-50       | 25M      | 76.1%     | Marginal         |
| EfficientNet-B0 | 5.3M     | 77.1%     | Yes              |
| **MobileNetV2** | **3.4M** | **71.8%** | **Yes**          |
| SqueezeNet      | 1.25M    | 58.1%     | Yes              |

MobileNetV2 hits the best accuracy-vs-size trade-off at the low end. Since the serve endpoint may run on CPU, model size matters.

### 5.5 `backbone.features` vs Full `backbone`

```python
backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
```

A full MobileNetV2 has two parts:

- `backbone.features` — the convolutional feature extractor (what we use)
- `backbone.classifier` — the original 1000-class ImageNet classification head (we discard)

```python
self.backbone = backbone.features   # ← only convolutional layers
```

Output of `backbone.features` on `[B, 3, 128, 128]`:

```
[B, 1280, H', W']  where H' = ceil(128 / 32) ≈ 4
```

(MobileNetV2 has a total stride of 32 from its stem and maxpool-like strides)

`AdaptiveAvgPool2d(1)` then collapses the H'×W' spatial grid to `[B, 1280, 1, 1]`.

### 5.6 Freezing the Backbone

```python
for param in backbone.parameters():
    param.requires_grad = False
```

Setting `requires_grad = False` on all backbone parameters means:

1. **No gradients computed** for backbone params during `loss.backward()` — the frozen layers are not updated
2. **Memory savings** — no gradient buffers allocated for ~2.2M parameters
3. **Faster training** — backprop stops at `self.fc` and doesn't continue through the backbone

**Why freeze (and not fine-tune)?** With 45 training samples, fine-tuning 2.2M parameters would rapidly overfit. The model would memorise the training set exactly and generalise poorly. Freezing forces the training objective to focus on learning only the 327K head parameters — a much more tractable task for a 45-sample dataset.

**Rule of thumb:** Fine-tune (unfreeze backbone) when you have ≥ 1,000+ samples per class. With fewer, use as fixed feature extractor.

### 5.7 `MobileNet_V2_Weights.DEFAULT`

```python
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
backbone = mobilenet_v2(weights=MobileNet_V2_Weights.DEFAULT)
```

`DEFAULT` refers to `IMAGENET1K_V1` — weights trained on the full 1.2M-image ImageNet dataset to 71.8% top-1 accuracy. Using `MobileNet_V2_Weights.DEFAULT` (rather than a URL string like `"IMAGENET1K_V1"`) is the PyTorch 2.x recommended API — it also automatically downloads the weights on first use and caches them in `~/.cache/torch`.

---

## 6. BiometricFusionModel — Combining All Modalities

**File:** `src/models/biometric_model.py`, class `BiometricFusionModel`

### 6.1 Full Architecture Diagram

```mermaid
graph TB
    IL["iris_left_img\n[B, 1, 64, 64]"]
    IR["iris_right_img\n[B, 1, 64, 64]"]
    FP["fp_img\n[B, 3, 128, 128]"]

    ILN["iris_left_net: IrisCNN()\n9,024 params | fully trainable"]
    IRN["iris_right_net: IrisCNN()\n9,024 params | fully trainable"]
    FPN["fp_net: FingerprintNet()\n2,223,872 + 327,936 params\n(backbone frozen, fc trainable)"]

    IL --> ILN --> EL["il_emb [B, 128]"]
    IR --> IRN --> ER["ir_emb [B, 128]"]
    FP --> FPN --> EF["fp_emb [B, 256]"]

    EL & ER & EF --> CAT["torch.cat([il_emb, ir_emb, fp_emb], dim=1)\n[B, 128 + 128 + 256] = [B, 512]"]

    subgraph CLASSIFIER["classifier: nn.Sequential — 71,469 params"]
        FC1["Linear(512 → 128)\n+ ReLU(inplace=True)\n+ Dropout(p=0.5)"]
        FC2["Linear(128 → 45)"]
    end

    CAT --> FC1 --> FC2 --> LOGITS["Output logits\n[B, 45]"]

    style CLASSIFIER fill:#f0f8e8
```

### 6.2 The Actual Code

```python
class BiometricFusionModel(nn.Module):
    """Full 3-input fusion model matching Keras notebook."""
    def __init__(
        self,
        num_classes: int = 45,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.iris_left_net  = IrisCNN()
        self.iris_right_net = IrisCNN()
        self.fp_net = FingerprintNet()
        self.classifier = nn.Sequential(
            nn.Linear(256 + 128 + 128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(
        self,
        iris_left_img:  torch.Tensor,   # [B, 1, 64, 64]
        iris_right_img: torch.Tensor,   # [B, 1, 64, 64]
        fp_img:         torch.Tensor,   # [B, 3, 128, 128]
        return_embeddings: bool = False,
    ) -> torch.Tensor | tuple:
        il_emb = self.iris_left_net(iris_left_img)    # [B, 128]
        ir_emb = self.iris_right_net(iris_right_img)  # [B, 128]
        fp_emb = self.fp_net(fp_img)                  # [B, 256]
        fused  = torch.cat([il_emb, ir_emb, fp_emb], dim=1)  # [B, 512]
        logits = self.classifier(fused)               # [B, 45]
        if return_embeddings:
            return logits, fused                      # return both for analysis
        return logits
```

### 6.3 Feature Concatenation — How and Why

#### What `torch.cat([il_emb, ir_emb, fp_emb], dim=1)` Does

```python
il_emb.shape  # [B, 128]
ir_emb.shape  # [B, 128]
fp_emb.shape  # [B, 256]

torch.cat([il_emb, ir_emb, fp_emb], dim=1).shape  # [B, 512]
# dim=1 = channel dimension → concatenate along features (not batch)
```

For a single sample (ignoring batch), this is literally vector concatenation:

```
il_emb:   [f1, f2, ..., f128]
ir_emb:   [g1, g2, ..., g128]
fp_emb:   [h1, h2, ..., h256]
fused:    [f1, ..., f128, g1, ..., g128, h1, ..., h256]   ← 512-d vector
```

**Why concatenation (not averaging or summation)?**

| Fusion method          | Pros                                                    | Cons                                 |
| ---------------------- | ------------------------------------------------------- | ------------------------------------ |
| Sum/Average            | Very simple                                             | Destroys individual modality signals |
| Multiplication         | Handles uncertainty (one modality weak → all weak)      | Hard to train                        |
| **Concatenation**      | Classifier sees all 512 dimensions, learns which to use | None significant                     |
| Attention-weighted sum | Dynamic per-sample weighting                            | More complexity, more parameters     |

Concatenation gives the **classifier full access to all evidence** and lets it learn which features matter for each class, without adding the complexity of an attention mechanism.

### 6.4 The Classifier: `nn.Sequential`

```python
self.classifier = nn.Sequential(
    nn.Linear(256 + 128 + 128, 128),   # 512 → 128
    nn.ReLU(inplace=True),
    nn.Dropout(dropout),                # dropout=0.5
    nn.Linear(128, num_classes),       # 128 → 45
)
```

**`nn.Sequential`:** A container that chains modules in order. Calling `self.classifier(x)` passes `x` through each module sequentially.

#### Layer 1: `Linear(512, 128)`

A fully-connected layer:

$$\text{out} = x \cdot W^T + b$$

Where $W$ is `[128, 512]` and $b$ is `[128]`. This compresses the 512-d fused embedding into a 128-d abstract representation.

```
Parameters: 512 × 128 + 128 bias = 65,664
```

#### ReLU

Same role as before — introduce nonlinearity so the two linear layers aren't equivalent to one.

#### `nn.Dropout(p=0.5)`

During **training**, randomly sets 50% of the neurons to zero _at each forward pass_:

```
p=0.5 means:
  Input:    [0.4,  1.2, -0.3,  0.8,  2.1]
  Mask:     [  1,    0,    1,    0,    1]   ← random, different each batch
  Output:   [0.8,  0.0, -0.6,  0.0,  4.2]  ← surviving values rescaled by 1/(1-p)=2
```

The rescaling by `1/(1-p)` keeps the expected activation magnitude unchanged between train and eval.

**Why Dropout?**

- Forces the network not to rely on any single neuron — if neuron 42 is dropped, the network must use others to predict the same class
- Acts as training an ensemble of 2^n sub-networks
- Powerful regulariser for small datasets like this 45-sample problem
- During eval (`model.eval()`), dropout is disabled — all neurons are active

**`p=0.5` is the standard default.** Reduce (e.g. `p=0.3`) if the model underfits; increase (e.g. `p=0.7`) if it overfits.

#### Layer 2: `Linear(128, 45)`

Maps 128 abstract features to 45 raw **logits** — one per class.

```
Parameters: 128 × 45 + 45 bias = 5,805
```

### 6.5 `return_embeddings` Parameter

```python
logits, fused = model(il, ir, fp, return_embeddings=True)
# logits: [B, 45]
# fused:  [B, 512] — the concatenated embedding before classification
```

This is used for:

- **Embedding visualisation**: t-SNE/UMAP of the 512-d fused space to inspect clustering
- **Nearest-neighbour search**: compare fused embeddings of two samples to check similarity
- **Ablation studies**: inspect how much each modality contributes to the 512-d space

### 6.6 Raw Logits — Why Not Softmax in `forward()`?

The model outputs **raw logits** (unnormalised scores), not probabilities. Probabilities are obtained via softmax:

$$\text{softmax}(z_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

**Why not include softmax in `forward()`?**

1. **`nn.CrossEntropyLoss` expects raw logits** — it internally applies log-softmax for numerical stability. If you passed softmax output, the loss would be wrong.

2. **Numerical stability** — Large logit values → `exp(z)` overflows in float32. `CrossEntropyLoss` uses the numerically stable log-sum-exp trick internally.

For inference (serve endpoint):

```python
logits = model(il, ir, fp)
probs  = torch.softmax(logits, dim=1)          # [B, 45] probabilities
class_id   = probs.argmax(dim=1)               # predicted class
confidence = probs.max(dim=1).values           # probability of predicted class
```

---

## 7. Loss Function — CrossEntropyLoss

```python
self.criterion = nn.CrossEntropyLoss()
```

### 7.1 What It Computes

For a batch of B samples, each with `num_classes=45` raw logits:

$$\mathcal{L} = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{e^{z_{i, y_i}}}{\sum_{j=0}^{44} e^{z_{i,j}}}$$

Where:

- $z_{i,j}$ is the raw logit for sample $i$, class $j$
- $y_i$ is the true class label for sample $i$

In plain English: **the negative log-probability assigned to the correct class**.

### 7.2 Intuition

| Scenario           | Logits (class 0, 1, 2) | Softmax probs         | Loss (for class 1)      |
| ------------------ | ---------------------- | --------------------- | ----------------------- |
| Correct, confident | [−2, 5, −1]            | [0.001, 0.995, 0.003] | −log(0.995) ≈ **0.005** |
| Uncertain          | [1, 1.1, 0.9]          | [0.33, 0.35, 0.31]    | −log(0.35) ≈ **1.05**   |
| Wrong, confident   | [−1, −3, 5]            | [0.003, 0.000, 0.996] | −log(0.000) ≈ **∞**     |

Loss is large when the model is wrong or uncertain, and near zero when it is correctly confident. The optimizer reduces this loss by adjusting weights.

### 7.3 Why Not Binary Cross-Entropy?

Binary cross-entropy is for 2-class problems. Multi-class classification with `C` classes uses cross-entropy over C classes — which is exactly `nn.CrossEntropyLoss`.

---

## 8. Image Preprocessing & Transforms

**File:** `src/feature_eng/fusion.py`, class `BiometricDataset.__init__`

### 8.1 Iris Transforms (Grayscale Pipeline)

```python
self.transform_iris = transforms.Compose([
    transforms.Resize((img_size_iris, img_size_iris)),  # → 64×64
    transforms.Grayscale(num_output_channels=1),        # RGB→L (1 channel)
    transforms.ToTensor(),                              # PIL→tensor, /255
    transforms.Normalize(mean=[0.5], std=[0.5]),        # [0,1] → [-1,1]
])
```

And in `__getitem__`:

```python
il_img = Image.open(il_path).convert("L")  # open as grayscale
```

| Step                           | Input           | Output                          | Purpose                                     |
| ------------------------------ | --------------- | ------------------------------- | ------------------------------------------- |
| `Image.open().convert("L")`    | BMP/PNG file    | PIL Image, mode="L"             | Load as single-channel grayscale            |
| `Resize(64, 64)`               | any size PIL    | 64×64 PIL                       | match IrisCNN input expectation             |
| `Grayscale(1)`                 | RGB or L        | L (1-ch)                        | ensure single channel even if source is RGB |
| `ToTensor()`                   | PIL [H,W] uint8 | Tensor [1,64,64] float32 ∈[0,1] | convert to PyTorch format                   |
| `Normalize(mean=0.5, std=0.5)` | [0, 1]          | [−1, 1]                         | centre around zero                          |

**`Normalize(mean=[0.5], std=[0.5])` maps:**
$$\text{out} = \frac{\text{in} - 0.5}{0.5} = 2 \cdot \text{in} - 1$$
So pixel value `0.0 → -1.0`, `0.5 → 0.0`, `1.0 → 1.0`.

**Why 0.5/0.5 and not ImageNet statistics?** IrisCNN is trained from scratch. The 0.5/0.5 normalisation is an appropriate prior for grayscale images with no established pre-training statistics.

### 8.2 Fingerprint Transforms (RGB Pipeline)

```python
self.transform_fp = transforms.Compose([
    transforms.Resize((img_size_fp, img_size_fp)),   # → 128×128
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
```

And in `__getitem__`:

```python
fp_img = Image.open(fp_path).convert("RGB")   # always 3 channels
```

| Step                        | Input             | Output                            | Purpose                                                              |
| --------------------------- | ----------------- | --------------------------------- | -------------------------------------------------------------------- |
| `.convert("RGB")`           | any PIL mode      | RGB (3-ch)                        | `FingerprintNet` (MobileNetV2) expects 3 channels                    |
| `Resize(128, 128)`          | any size          | 128×128                           | match `img_size_fp` config (default 128)                             |
| `ToTensor()`                | PIL [H,W,3] uint8 | Tensor [3,128,128] float32 ∈[0,1] | PyTorch format                                                       |
| `Normalize(ImageNet stats)` | [0,1]             | typically [-2.1, 2.6]             | match the pixel statistics used during MobileNetV2 ImageNet training |

**Why ImageNet mean/std for fingerprints?** MobileNetV2 was trained on images normalised with these pixel statistics. Using the same normalisation ensures the input distribution matches what the backbone's pretrained weights expect. Using different statistics would effectively "shift" the inputs away from what the backbone neurons learned, degrading the quality of extracted features.

**ImageNet statistics (per channel):**

| Channel | Mean  | Std   |
| ------- | ----- | ----- |
| Red     | 0.485 | 0.229 |
| Green   | 0.456 | 0.224 |
| Blue    | 0.406 | 0.225 |

These are the pixel-value means and standard deviations computed over the full 1.2M-image ImageNet training set.

### 8.3 Fingerprint at 128×128 (not 224×224)

MobileNetV2 was designed for 224×224 input. In this project, fingerprints are resized to **128×128**.

This works because:

- `AdaptiveAvgPool2d(1)` in `FingerprintNet` collapses whatever spatial size `backbone.features` produces into `[B, 1280, 1, 1]`
- MobileNetV2's total stride is 32, so 128/32=4 → `backbone.features` output is `[B, 1280, 4, 4]`, then pooled to `[B, 1280, 1, 1]`
- For 224 input: 224/32=7 → output `[B, 1280, 7, 7]`, also pooled to `[B, 1280, 1, 1]`

The trade-off: 128×128 means less spatial detail enters the backbone, but the GAP collapses spatial anyway, and inference is faster (smaller inputs).

---

## 9. Parameter Count & Memory Budget

### 9.1 Accurate Parameter Breakdown

```
Component                    Formula                                   Count
────────────────────────────────────────────────────────────────────────────
IrisCNN (iris_left_net):
  conv1: Conv2d(1,16,3)      1×16×3×3 + 16                 =         160
  conv2: Conv2d(16,32,3)    16×32×3×3 + 32                 =       4,640
  fc: Linear(32,128)          32×128 + 128                  =       4,224
  Subtotal                                                   =       9,024  ← TRAINABLE

IrisCNN (iris_right_net):    (identical structure, separate weights)
  Subtotal                                                   =       9,024  ← TRAINABLE

FingerprintNet:
  backbone (MobileNetV2):    see torchvision source          ≈   2,223,872  ← FROZEN
  fc: Linear(1280,256)       1280×256 + 256                 =     327,936  ← TRAINABLE

Fusion classifier:
  Linear(512,128)             512×128 + 128                 =      65,664
  Linear(128,45)              128×45 + 45                   =       5,805
  Subtotal                                                   =      71,469  ← TRAINABLE

────────────────────────────────────────────────────────────────────────────
TOTAL TRAINABLE              9,024 + 9,024 + 327,936 + 71,469 =  417,453
TOTAL FROZEN                 MobileNetV2 backbone              ≈ 2,223,872
TOTAL ALL PARAMS                                               ≈ 2,641,325
```

### 9.2 Memory Estimate for a [B=32] Forward Pass

| Tensor                       | Shape             | Memory (float32) |
| ---------------------------- | ----------------- | ---------------- |
| iris_left input              | [32, 1, 64, 64]   | 0.52 MB          |
| iris_right input             | [32, 1, 64, 64]   | 0.52 MB          |
| fingerprint input            | [32, 3, 128, 128] | 6.29 MB          |
| IL embedding                 | [32, 128]         | 0.02 MB          |
| IR embedding                 | [32, 128]         | 0.02 MB          |
| FP embedding                 | [32, 256]         | 0.03 MB          |
| Fused                        | [32, 512]         | 0.07 MB          |
| Logits                       | [32, 45]          | 0.01 MB          |
| **Model params (trainable)** | 417K × 4B         | **1.67 MB**      |
| **Backbone params (frozen)** | 2.2M × 4B         | **8.89 MB**      |

Total: well within a 4 GB GPU for batch_size=32. Can run comfortably on 8 GB RAM CPU.

---

## 10. The `build_model` Factory

```python
def build_model(
    num_classes: int = 45,
    checkpoint_path: Optional[str] = None,
) -> BiometricFusionModel:
    """Factory: create model and optionally load weights."""
    model = BiometricFusionModel(num_classes=num_classes)
    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]     # handle Lightning-style checkpoints
        model.load_state_dict(state, strict=False)
    return model
```

### How to Use

```python
# Fresh model
model = build_model(num_classes=45)

# Resume from checkpoint
model = build_model(
    num_classes=45,
    checkpoint_path="outputs/checkpoints/best_model.pth",
)
```

### `strict=False` Explained

`model.load_state_dict(state, strict=False)` allows:

- **Missing keys**: checkpoint doesn't have weights for some layers → those layers keep random init
- **Unexpected keys**: checkpoint has keys not in the model → they are silently ignored

This is useful when loading checkpoints across slightly different model versions (e.g., a checkpoint trained without the `fc` dropout, loaded into a model that has it).

Use `strict=True` (default) in production to guarantee exact weight matching.

### `map_location="cpu"` Explained

```python
torch.load(checkpoint_path, map_location="cpu")
```

If the checkpoint was saved from a GPU run (tensors on `"cuda:0"`), loading it without `map_location` would fail if your current machine has no GPU. `map_location="cpu"` remaps all tensors to CPU regardless of where they were saved — safe and portable.

---

## 11. Design Decisions FAQ

**Q: Why not use a pre-trained model for iris as well?**

> There are no large publicly released pretrained models specifically for iris recognition. General vision models (ImageNet-trained) are less appropriate for iris because iris texture patterns are very different from natural scene features. A lightweight custom IrisCNN trained from scratch works well here because the two-block architecture is appropriate for the fine circular texture of iris at 64×64 resolution.

---

**Q: Why use 45 output classes? Wouldn't a similarity/verification approach be better?**

> This project implements **closed-set identification** (who among N registered subjects is this person?). An alternative is **open-set verification** (is this person subject X, yes or no?). Verification uses a Siamese network or metric learning and would generalise better to new, unseen subjects. The 45-class approach is chosen here because it matches the academic benchmark dataset structure and is simpler to train with limited data.

---

**Q: Why is `num_classes` configurable?**

> The `build_model(num_classes=45)` signature allows deploying the same codebase with different datasets (e.g., a deployment with 200 registered employees instead of 45). The only layer that changes dimensionality with `num_classes` is the final `Linear(128, num_classes)`.

---

**Q: Could you add attention fusion later?**

> Yes. Replace `torch.cat([il_emb, ir_emb, fp_emb], dim=1)` with an attention mechanism:
>
> ```python
> stacked = torch.stack([il_emb, ir_emb, expand(fp_emb)], dim=1)  # [B, 3, 128]
> weights = softmax(self.attention_fc(stacked), dim=1)             # [B, 3, 1]
> fused = (weights * stacked).sum(dim=1)                           # [B, 128]
> ```
>
> This would dynamically weight modalities per sample (e.g., down-weight a blurry fingerprint). The `fusion` config key is reserved for this purpose.

---

## 12. Debugging the Model

### 12.1 Print the full model

```python
model = BiometricFusionModel()
print(model)
# BiometricFusionModel(
#   (iris_left_net): IrisCNN(
#     (conv1): Conv2d(1, 16, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
#     ...
#   )
#   (iris_right_net): IrisCNN(...)
#   (fp_net): FingerprintNet(...)
#   (classifier): Sequential(...)
# )
```

### 12.2 Count Parameters

```python
total = sum(p.numel() for p in model.parameters())
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total: {total:,}  |  Trainable: {trainable:,}")
# Total: 2,641,325  |  Trainable: 417,453
```

### 12.3 Trace Tensor Shapes

```python
import torch
from src.models.biometric_model import BiometricFusionModel

model = BiometricFusionModel()
model.eval()

# Dummy batch of 2 samples
il = torch.randn(2, 1, 64, 64)
ir = torch.randn(2, 1, 64, 64)
fp = torch.randn(2, 3, 128, 128)

# With embeddings
logits, fused = model(il, ir, fp, return_embeddings=True)

print(f"logits: {logits.shape}")   # → torch.Size([2, 45])
print(f"fused:  {fused.shape}")    # → torch.Size([2, 512])
print(f"probs:  {torch.softmax(logits, dim=1).shape}")  # → [2, 45]
```

### 12.4 Check Which Params Are Frozen

```python
for name, param in model.named_parameters():
    status = "TRAINABLE" if param.requires_grad else "FROZEN"
    print(f"{status:10s} | {name:60s} | shape: {list(param.shape)}")
```

Expected output (truncated):

```
TRAINABLE  | iris_left_net.conv1.weight                       | shape: [16, 1, 3, 3]
TRAINABLE  | iris_left_net.conv1.bias                         | shape: [16]
...
FROZEN     | fp_net.backbone.0.0.weight                       | shape: [32, 3, 3, 3]
FROZEN     | fp_net.backbone.0.1.weight                       | shape: [32]
...
TRAINABLE  | fp_net.fc.weight                                 | shape: [256, 1280]
TRAINABLE  | classifier.0.weight                              | shape: [128, 512]
```

### 12.5 Verify Loss Gradient Flow

```python
import torch.nn as nn

criterion = nn.CrossEntropyLoss()
labels = torch.tensor([0, 1])     # [B=2] 0-indexed labels

logits = model(il, ir, fp)        # forward
loss = criterion(logits, labels)  # compute loss
loss.backward()                   # backward

# Check gradients exist on trainable params
for name, param in model.named_parameters():
    if param.requires_grad:
        assert param.grad is not None, f"No gradient for {name}!"
print("All trainable parameter gradients present ✓")
```

---

> **Navigation:** [Guide Index](GUIDE_INDEX.md) | [Part 1 — Foundations](GUIDE_PART1_Foundations.md) | [Part 2 — Data Pipeline](GUIDE_PART2_DataPipeline.md) | [Part 3 — Training & Serving](GUIDE_PART3_ModelsTrainingServing.md) | [Part 4 — Operations](GUIDE_PART4_Operations.md)
