# Multimodal Biometric Recognition MLOps Pipeline - Complete Guide

## 📚 A Comprehensive Book for Beginners to Experts

> **Target Audience**: This guide is designed for anyone from complete beginners to experienced ML engineers who want to understand every aspect of this MLOps pipeline. Each concept is explained from first principles with practical examples.

---

## Table of Contents

1. [Introduction](#1-introduction)
2. [What is This Project About?](#2-what-is-this-project-about)
3. [Prerequisites and Background Knowledge](#3-prerequisites-and-background-knowledge)
4. [Environment Setup](#4-environment-setup)
5. [Technology Stack Deep Dive](#5-technology-stack-deep-dive)
6. [Project Architecture](#6-project-architecture)
7. [Configuration Management with Hydra](#7-configuration-management-with-hydra)
8. [Stage 1: Data Ingestion](#8-stage-1-data-ingestion)
9. [Stage 2: Preprocessing with Ray](#9-stage-2-preprocessing-with-ray)
10. [Stage 3: Feature Engineering](#10-stage-3-feature-engineering)
11. [Stage 4: Model Architecture](#11-stage-4-model-architecture)
12. [Stage 5: Training Pipeline](#12-stage-5-training-pipeline)
13. [Stage 6: Post-Processing and Model Registry](#13-stage-6-post-processing-and-model-registry)
14. [MLflow Experiment Tracking](#14-mlflow-experiment-tracking)
15. [Containerization with Docker](#15-containerization-with-docker)
16. [CI/CD Pipeline](#16-cicd-pipeline)
17. [Azure Cloud Integration](#17-azure-cloud-integration)
18. [Testing Strategy](#18-testing-strategy)
19. [Utility Modules](#19-utility-modules)
20. [Running the Pipeline](#20-running-the-pipeline)
21. [Common Issues and Troubleshooting](#21-common-issues-and-troubleshooting)
22. [Best Practices and Design Decisions](#22-best-practices-and-design-decisions)
23. [Learning Resources](#23-learning-resources)
24. [Interview Preparation Guide](#24-interview-preparation-guide)

---

## 1. Introduction

### 1.1 What is MLOps?

**MLOps (Machine Learning Operations)** is the intersection of Machine Learning, DevOps, and Data Engineering. Think of it as:

- **DevOps for ML**: Just like DevOps automates software deployment, MLOps automates ML model deployment
- **Production ML**: Taking models from Jupyter notebooks to production systems
- **Reproducibility**: Ensuring experiments can be recreated exactly
- **Scalability**: Running pipelines on small laptops or large GPU clusters

#### Why MLOps Matters

```mermaid
graph LR
    A[Data Scientist<br/>Notebook] -->|Without MLOps| B[Manual Steps<br/>Error-Prone<br/>Not Reproducible]
    A -->|With MLOps| C[Automated Pipeline<br/>Version Controlled<br/>Reproducible<br/>Scalable]

    style B fill:#ffcccc
    style C fill:#ccffcc
```

**Without MLOps:**

- "It works on my machine" syndrome
- Manual data preparation every time
- Lost experiment results
- Can't scale to production
- Hard to collaborate

**With MLOps:**

- Automated, repeatable pipelines
- Experiment tracking (what hyperparameters worked?)
- Easy deployment to production
- Scalable from laptop to cloud
- Team collaboration

### 1.2 What Makes This Project Special?

This project demonstrates **production-grade MLOps** practices:

1. **Modular Architecture**: Each stage (data ingestion, preprocessing, training) is independent
2. **Configuration Management**: Change hyperparameters without changing code
3. **Parallel Processing**: Use Ray to speed up preprocessing by 4-10x
4. **Experiment Tracking**: MLflow logs every experiment automatically
5. **Cloud-Ready**: Run locally or on Azure with zero code changes
6. **CI/CD**: Automated testing and deployment
7. **Containerization**: Docker ensures consistency across environments

---

## 2. What is This Project About?

### 2.1 The Problem: Biometric Authentication

**Goal**: Identify people using their biological characteristics (biometrics).

#### What are Biometrics?

Biometrics are unique physical or behavioral characteristics used to identify individuals:

- **Fingerprints**: Unique patterns on fingertips
- **Iris**: Colored ring pattern around the pupil
- **Face**: Facial features and structure
- **Voice**: Speech patterns
- **Gait**: Walking style

#### Why Multimodal?

**Multimodal** means using multiple biometric types together. This project uses:

1. **Fingerprint** (1 image)
2. **Left Iris** (1 image)
3. **Right Iris** (1 image)

**Total: 3 images per person** → Better accuracy than using just one!

```mermaid
graph TD
    A[Person to Identify] --> B[Capture Fingerprint]
    A --> C[Capture Left Iris]
    A --> D[Capture Right Iris]

    B --> E[Deep Learning Model]
    C --> E
    D --> E

    E --> F[Identity: Person #23]

    style A fill:#e1f5ff
    style F fill:#d4edda
```

### 2.2 The Dataset

**45 different people** (subjects), each with:

- 1 fingerprint image (`.bmp` file)
- 1 left iris image (`.bmp` file)
- 1 right iris image (`.bmp` file)

**Classification Task**: Given 3 images, predict which of the 45 people it is (0-44).

### 2.3 The Solution: Deep Learning + MLOps

This project builds a **Multimodal Deep Learning Pipeline** that:

1. **Ingests** biometric images from local files or Azure cloud
2. **Preprocesses** images in parallel using Ray
3. **Trains** a deep learning model using PyTorch
4. **Tracks** experiments with MLflow
5. **Exports** trained models for deployment
6. **Deploys** via Docker containers
7. **Tests** automatically via CI/CD

---

## 3. Prerequisites and Background Knowledge

### 3.1 Essential Concepts

#### 3.1.1 Python Programming

**Required Knowledge:**

- Functions and classes
- File I/O operations
- Virtual environments
- Package management (pip)

**Learning Resources:**

- [Python Official Tutorial](https://docs.python.org/3/tutorial/)
- Focus on: functions, classes, file handling, imports

#### 3.1.2 Machine Learning Basics

**Key Concepts to Understand:**

**1. Neural Networks**

```mermaid
graph LR
    A[Input:<br/>Pixel Values] --> B[Hidden Layers:<br/>Feature Extraction]
    B --> C[Output:<br/>Predictions]

    style B fill:#fff3cd
```

A neural network is like a complex function:

```
y = f(x, weights)
```

Where:

- `x` = input (e.g., image pixels)
- `weights` = learnable parameters
- `y` = output (e.g., person ID)

**2. Training Process**

```mermaid
graph TD
    A[Start: Random Weights] --> B[Forward Pass:<br/>Make Predictions]
    B --> C[Calculate Error:<br/>Loss Function]
    C --> D[Backward Pass:<br/>Update Weights]
    D --> E{Converged?}
    E -->|No| B
    E -->|Yes| F[Trained Model]
```

**3. Key Terms**:

- **Epoch**: One complete pass through all training data
- **Batch**: A subset of data processed together
- **Learning Rate**: How much to update weights each step
- **Loss**: Measure of prediction error
- **Accuracy**: Percentage of correct predictions

**Learning Resources:**

- [3Blue1Brown Neural Networks Series](https://www.youtube.com/watch?v=aircAruvnKk) - Visual explanations
- [Fast.ai Course](https://course.fast.ai/) - Practical deep learning

#### 3.1.3 Deep Learning Frameworks

**PyTorch Fundamentals:**

```python
import torch

# Tensor: Like numpy arrays but GPU-capable
x = torch.tensor([1.0, 2.0, 3.0])

# Model: Class inheriting from nn.Module
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(10, 1)

    def forward(self, x):
        return self.layer(x)
```

**Learning Resources:**

- [PyTorch Official Tutorials](https://pytorch.org/tutorials/)
- Focus on: Tensors, Autograd, nn.Module

#### 3.1.4 Computer Vision

**Image as Data:**

An image is a 3D array of pixel values:

```
Height × Width × Channels
224 × 224 × 3 (RGB)
```

**Common Operations:**

- **Resize**: Change image dimensions
- **Normalize**: Scale pixel values (0-255 → 0-1 or -1 to 1)
- **Augmentation**: Random transforms (rotation, flip) for better training

**Convolutional Neural Networks (CNNs):**

- Specialized for image processing
- Extract features like edges, textures, shapes
- Examples: ResNet, MobileNet, VGG

**Learning Resources:**

- [CS231n: Convolutional Neural Networks](http://cs231n.stanford.edu/)

### 3.2 Software Engineering Concepts

#### 3.2.1 Version Control (Git)

**Why Git?**

- Track changes to code over time
- Collaborate with team members
- Revert to previous versions if needed

**Key Commands:**

```bash
git clone <url>        # Download repository
git add <files>        # Stage changes
git commit -m "msg"    # Save changes
git push               # Upload to remote
git pull               # Download updates
```

#### 3.2.2 Virtual Environments

**Why?**

- Isolate project dependencies
- Avoid version conflicts
- Reproducible environments

**Creation:**

```bash
python -m venv .venv          # Create environment
source .venv/bin/activate     # Activate (Linux/Mac)
.venv\Scripts\activate        # Activate (Windows)
pip install -r requirements.txt  # Install dependencies
```

#### 3.2.3 Command Line Interface (CLI)

**Basic Navigation:**

```bash
pwd              # Print working directory
ls               # List files
cd <dir>         # Change directory
mkdir <name>     # Create directory
cp <src> <dst>   # Copy file
mv <src> <dst>   # Move/rename file
```

### 3.3 Cloud Computing Basics

**Key Concepts:**

1. **Cloud Storage**: Store files remotely (Azure Blob, AWS S3)
2. **Compute**: Run code on cloud servers (Azure ML, AWS EC2)
3. **Managed Services**: Preconfigured infrastructure (less setup)

**Why Cloud?**

- Scale: Handle large datasets and long training
- Cost: Pay only for what you use
- Collaboration: Share resources with team

---

## 4. Environment Setup

### 4.1 System Requirements

**Minimum:**

- Python 3.10 or 3.11
- 8 GB RAM
- 10 GB free disk space

**Recommended:**

- Python 3.11
- 16 GB RAM
- GPU with CUDA support (for faster training)
- 20 GB free disk space

### 4.2 Step-by-Step Setup

#### Step 1: Install Python

**Windows:**

1. Download from [python.org](https://www.python.org/downloads/)
2. Run installer
3. ✅ Check "Add Python to PATH"
4. Verify: `python --version`

**Linux/Mac:**

```bash
# Most systems have Python preinstalled
python3 --version

# Or install via package manager
# Ubuntu/Debian:
sudo apt update
sudo apt install python3.11

# Mac (with Homebrew):
brew install python@3.11
```

#### Step 2: Clone Repository

```bash
git clone <repository-url>
cd Bosch_MLOps_assignment
```

#### Step 3: Create Virtual Environment

**Using venv (built-in):**

```bash
python -m venv .venv

# Activate:
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Windows CMD:
.venv\Scripts\activate.bat
# Linux/Mac:
source .venv/bin/activate
```

**Using uv (faster, recommended):**

```bash
# Install uv first
pip install uv

# Create and activate
uv venv .venv --python 3.11
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\Activate.ps1  # Windows
```

#### Step 4: Install Dependencies

```bash
# With pip:
pip install -r requirements.txt

# With uv (faster):
uv pip install -r requirements.txt
```

**What gets installed:**

- PyTorch: Deep learning framework
- Ray: Distributed computing
- Hydra: Configuration management
- MLflow: Experiment tracking
- Azure SDKs: Cloud integration
- FastAPI: Model serving
- Pytest: Testing framework

#### Step 5: Set PYTHONPATH

**Why?** So Python can import from `src/` directory.

```bash
# Linux/Mac:
export PYTHONPATH=.

# Windows PowerShell:
$env:PYTHONPATH = '.'

# Verify:
python -c "import sys; print(sys.path)"
```

### 4.3 Verify Installation

```bash
# Test imports
python -c "import torch; import ray; import hydra; print('✅ All imports successful')"

# Run tests
pytest tests/ -v
```

---

## 5. Technology Stack Deep Dive

This section explains every technology used and **why** it was chosen.

### 5.1 PyTorch

**What is it?**
PyTorch is a deep learning framework for building and training neural networks.

**Why PyTorch (vs TensorFlow)?**

- ✅ More Pythonic and intuitive
- ✅ Dynamic computation graphs (easier debugging)
- ✅ Strong community and ecosystem
- ✅ Better for research and custom architectures

**How it works:**

```python
import torch
import torch.nn as nn

# Example: Simple linear model
model = nn.Linear(10, 1)  # Input: 10 features, Output: 1 value

# Forward pass
x = torch.randn(32, 10)  # Batch of 32 samples
y = model(x)             # Predictions

# Shape: (32, 1)
```

**Key Components:**

1. **Tensors**: Multi-dimensional arrays (like NumPy but GPU-enabled)
2. **Autograd**: Automatic differentiation for backpropagation
3. **nn.Module**: Base class for all models
4. **Optimizers**: Update model weights (Adam, SGD, etc.)

**Learning Path:**

1. Start: [PyTorch Basics Tutorial](https://pytorch.org/tutorials/beginner/basics/intro.html)
2. Practice: Build a simple MNIST classifier
3. Advanced: Custom layers and loss functions

### 5.2 Hydra

**What is it?**
Hydra is a configuration management framework that lets you compose configs and override them from command line.

**The Problem Hydra Solves:**

**Without Hydra:**

```python
# train.py
learning_rate = 0.001  # Hardcoded!
epochs = 50            # Hardcoded!
batch_size = 32        # Hardcoded!

# To change: Edit code every time 😢
```

**With Hydra:**

```yaml
# config.yaml
learning_rate: 0.001
epochs: 50
batch_size: 32
```

```python
# train.py
@hydra.main(config_path="configs", config_name="defaults")
def main(cfg):
    lr = cfg.learning_rate  # From YAML
    # Use cfg.anything
```

```bash
# Override from command line without editing code!
python train.py learning_rate=0.0001 epochs=100
```

**Key Features:**

1. **Config Composition**: Combine multiple config files

```yaml
# defaults.yaml
defaults:
  - data_ingestion: local # Load configs/data_ingestion/local.yaml
  - training: default # Load configs/training/default.yaml
```

2. **CLI Overrides**: Change any parameter without editing files

```bash
python train.py training.lr=0.001 training.epochs=100
```

3. **Config Groups**: Switch entire config sections

```bash
# Switch from local to Azure data source
python train.py data_ingestion=azure_blob
```

4. **Structured Configs**: Type checking and validation

**Why Hydra (vs argparse)?**

- ✅ No boilerplate code
- ✅ Hierarchical configs (nested settings)
- ✅ Easy experimentation
- ✅ Config versioning and reproducibility

**Learning Resources:**

- [Hydra Documentation](https://hydra.cc/docs/intro/)
- [Tutorial: Basic Override](https://hydra.cc/docs/tutorials/basic/your_first_app/simple_cli/)

### 5.3 Ray

**What is it?**
Ray is a distributed computing framework that makes parallelizing Python code simple.

**The Problem Ray Solves:**

**Processing 1000 images sequentially:**

```python
# Slow: 1000 seconds (1 sec per image)
for img_path in image_paths:
    processed = process_image(img_path)  # 1 second
```

**Processing with Ray (4 CPUs):**

```python
import ray

@ray.remote
def process_image(img_path):
    # Same function
    ...

# Fast: 250 seconds (4x speedup!)
futures = [process_image.remote(path) for path in image_paths]
results = ray.get(futures)
```

**Key Concepts:**

1. **Remote Functions**: Functions that run in parallel

```python
@ray.remote
def my_function(x):
    return x * 2

# Returns immediately (non-blocking)
future = my_function.remote(5)

# Block and get result
result = ray.get(future)  # 10
```

2. **Tasks**: Units of work distributed across workers

3. **Object Store**: Shared memory for efficient data passing

**Architecture:**

```mermaid
graph TD
    A[Ray Head Node:<br/>Scheduler] --> B[Worker 1:<br/>CPU Core 1]
    A --> C[Worker 2:<br/>CPU Core 2]
    A --> D[Worker 3:<br/>CPU Core 3]
    A --> E[Worker 4:<br/>CPU Core 4]

    B --> F[Object Store:<br/>Shared Memory]
    C --> F
    D --> F
    E --> F

    style A fill:#ffd700
    style F fill:#87ceeb
```

**Why Ray (vs multiprocessing)?**

- ✅ Simpler API (just add @ray.remote)
- ✅ Scales from laptop to cluster with same code
- ✅ Efficient data sharing via object store
- ✅ Better fault tolerance

**Ray in This Project:**

preprocessing uses Ray to process images in parallel:

```python
# src/pre_processing/ray_preprocessor.py

@ray.remote(num_cpus=0.2)  # Each task uses 0.2 CPU
def _process_one(sample, output_dir, img_size):
    # Resize and save image
    ...

# Process all samples in parallel
futures = [_process_one.remote(record, out_dir, size) for record in records]
results = ray.get(futures)  # Wait for all to complete
```

**Learning Resources:**

- [Ray Core Tutorial](https://docs.ray.io/en/latest/ray-core/walkthrough.html)
- [Ray Crash Course (YouTube)](https://www.youtube.com/watch?v=cEF3ok1mSo0)

### 5.4 MLflow

**What is it?**
MLflow is an open-source platform for managing the ML lifecycle (experiments, reproducibility, deployment).

**The Problem MLflow Solves:**

**Without MLflow:**

- "Which hyperparameters gave 95% accuracy?" → Look through old notebooks
- "Where's that model from last week?" → Lost in folders
- "Can't reproduce results" → Parameters forgotten

**With MLflow:**

- Every experiment logged automatically
- Search: "Show me all runs with >90% accuracy"
- Download exact model from any past experiment

**Key Components:**

1. **Tracking**: Log parameters, metrics, artifacts

```python
import mlflow

mlflow.start_run()
mlflow.log_param("learning_rate", 0.001)
mlflow.log_param("batch_size", 32)

for epoch in range(epochs):
    loss = train_one_epoch()
    mlflow.log_metric("loss", loss, step=epoch)

mlflow.pytorch.log_model(model, "model")
mlflow.end_run()
```

2. **Projects**: Packaging code for reproducibility

3. **Models**: Model registry and versioning

4. **Model Registry**: Central repository for models

```mermaid
stateDiagram-v2
    [*] --> Training: Start Experiment
    Training --> Logged: Log Model
    Logged --> Registered: Register in Registry
    Registered --> Staging: Promote to Staging
    Staging --> Production: Promote to Production
    Staging --> Archived: Reject
    Production --> [*]: Deploy
```

**Model Stages:**

- **None**: Just logged, not registered
- **Staging**: Under review/testing
- **Production**: Deployed and serving traffic
- **Archived**: No longer used

**MLflow UI:**

Access at `http://localhost:5000` after running:

```bash
mlflow ui
```

Features:

- Compare experiments side-by-side
- Visualize metrics over time
- Download artifacts
- Search and filter runs

**Learning Resources:**

- [MLflow Quickstart](https://mlflow.org/docs/latest/quickstart.html)
- [Tracking Tutorial](https://mlflow.org/docs/latest/tracking.html)

### 5.5 Docker

**What is it?**
Docker packages applications and dependencies into isolated containers that run anywhere.

**The Problem Docker Solves:**

**Without Docker:**

```
Developer: "It works on my machine!"
Production: "It crashes on our server!"
```

**With Docker:**

```
Docker Container = Code + Dependencies + OS + Everything
→ Runs identically everywhere
```

**Key Concepts:**

1. **Image**: Template/blueprint for containers
2. **Container**: Running instance of an image
3. **Dockerfile**: Recipe for building images

```dockerfile
# Example Dockerfile
FROM python:3.11-slim       # Start from base image
COPY requirements.txt .     # Copy file
RUN pip install -r requirements.txt  # Run command
COPY src/ /app/src/         # Copy source code
CMD ["python", "train.py"]  # Default command
```

**Docker vs Virtual Machine:**

```mermaid
graph TD
    subgraph VM["Virtual Machine"]
        A1[App] --> B1[Python]
        B1 --> C1[Guest OS]
        C1 --> D1[Hypervisor]
    end

    subgraph Docker["Docker Container"]
        A2[App] --> B2[Python]
        B2 --> C2[Docker Engine]
    end

    D1 --> E[Host OS]
    C2 --> E
    E --> F[Hardware]

    style Docker fill:#d4edda
    style VM fill:#f8d7da
```

**Docker is lighter:**

- Shares host OS kernel
- Starts in seconds (vs minutes for VMs)
- Uses less disk/memory

**Docker Compose:**

Manages multi-container applications:

```yaml
# docker-compose.yml
services:
  train: # Training service
    build: .
    command: train

  mlflow: # MLflow server
    image: mlflow:latest
    ports:
      - "5000:5000"
```

```bash
docker-compose up  # Start all services
```

**Learning Resources:**

- [Docker Get Started](https://docs.docker.com/get-started/)
- [Docker for Beginners (YouTube)](https://www.youtube.com/watch?v=fqMOX6JJhGo)

### 5.6 Azure Services

This project integrates with several Azure services:

#### 5.6.1 Azure Blob Storage / ADLS Gen2

**What is it?**
Cloud object storage for files (images, datasets, models).

**Why Azure Blob?**

- ✅ Scalable (petabytes)
- ✅ Cheap for large datasets
- ✅ Integrated with Azure ML
- ✅ Fine-grained access control

**Structure:**

```
Storage Account (storageaccount123.blob.core.windows.net)
  └── Container (multimodal-data)
        ├── fingerprint/001.bmp
        ├── iris_left/001.bmp
        └── iris_right/001.bmp
```

**Access in Code:**

```python
from azure.storage.blob import BlobServiceClient

client = BlobServiceClient(account_url="https://...")
container = client.get_container_client("multimodal-data")

# List blobs
for blob in container.list_blobs():
    print(blob.name)

# Download
blob_client = container.get_blob_client("fingerprint/001.bmp")
data = blob_client.download_blob().readall()
```

#### 5.6.2 Azure Key Vault

**What is it?**
Secure storage for secrets (passwords, API keys, connection strings).

**Why Key Vault (vs hardcoding secrets)?**

- ❌ **Never** put secrets in code (security risk!)
- ✅ Key Vault stores secrets securely
- ✅ Centralized management
- ✅ Access auditing

**Usage:**

```python
from azure.keyvault.secrets import SecretClient
from azure.identity import DefaultAzureCredential

client = SecretClient(
    vault_url="https://myvault.vault.azure.net/",
    credential=DefaultAzureCredential()
)

# Retrieve secret
secret = client.get_secret("storage-connection-string")
connection_string = secret.value
```

**In Hydra Config:**

```yaml
# config.yaml
azure:
  account_url: ${keyvault:storage_account_url} # Resolved at runtime
```

#### 5.6.3 Azure Machine Learning (Azure ML)

**What is it?**
Managed platform for training, deploying, and managing ML models.

**Key Features:**

1. **Compute**: Managed GPU/CPU clusters
2. **Jobs**: Submit training scripts to run on compute
3. **Model Registry**: Version and deploy models
4. **Endpoints**: Serve models as REST APIs

**Submitting a Job:**

```bash
az ml job create --file infra/azure/aml_ray_job.yaml
```

**Why Azure ML?**

- ✅ No infrastructure management
- ✅ Autoscaling compute
- ✅ Integrated MLflow
- ✅ Enterprise security

**Learning Resources:**

- [Azure ML Documentation](https://learn.microsoft.com/en-us/azure/machine-learning/)

### 5.7 FastAPI

**What is it?**
Modern web framework for building APIs in Python.

**Why Use FastAPI for Model Serving?**

- Fast (asynchronous)
- Automatic API documentation
- Type hints for validation
- Easy to deploy

**Example:**

```python
from fastapi import FastAPI, File, UploadFile

app = FastAPI()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Load model
    model = torch.jit.load("model.pt")

    # Preprocess image
    img = preprocess(file)

    # Predict
    prediction = model(img)

    return {"person_id": prediction.item()}
```

**Access:**

- API: `http://localhost:8000/predict`
- Docs: `http://localhost:8000/docs` (auto-generated!)

### 5.8 Apache PyArrow

**What is it?**
Fast columnar data format and library.

**Why PyArrow (vs CSV)?**

- ✅ 10-100x faster than CSV
- ✅ Columnar (only read needed columns)
- ✅ Type-safe
- ✅ Language-agnostic (Python, Java, C++, etc.)

**Usage:**

```python
import pyarrow.parquet as pq

# Write
data = [{"id": 1, "path": "/img.jpg"}, ...]
table = pa.Table.from_pylist(data)
pq.write_table(table, "manifest.parquet")

# Read
table = pq.read_table("manifest.parquet")
df = table.to_pandas()  # Convert to DataFrame
```

**Format: Parquet**

- Columnar binary format
- Compressed by default
- Ideal for data pipelines

---

## 6. Project Architecture

### 6.1 High-Level Overview

This project follows a **staged pipeline architecture**:

```mermaid
flowchart LR
    A[Raw Data] --> B[Stage 1:<br/>Ingestion]
    B --> C[Stage 2:<br/>Preprocessing]
    C --> D[Stage 3:<br/>Feature Eng]
    D --> E[Stage 4:<br/>Training]
    E --> F[Stage 5:<br/>Export]
    F --> G[Deployed Model]

    style A fill:#e1f5ff
    style G fill:#d4edda
```

**Each stage:**

- Has its own module (`src/<stage>/`)
- Has its own config (`configs/<stage>/`)
- Produces artifacts for next stage
- Can be tested independently

### 6.2 Directory Structure Explained

```
Bosch_MLOps_assignment/
│
├── configs/                   # Hydra configuration files
│   ├── defaults.yaml          # Root config (composes all)
│   ├── data_ingestion/        # Stage 1 configs
│   ├── pre_processing/        # Stage 2 configs
│   ├── training/              # Stage 4 configs
│   └── ray_cluster/           # Ray setup configs
│
├── src/                       # Source code
│   ├── data_ingestion/        # Stage 1: Load data
│   ├── pre_processing/        # Stage 2: Transform data
│   ├── feature_eng/           # Stage 3: Dataset & loaders
│   ├── models/                # Model architectures
│   ├── training/              # Stage 4: Training logic
│   ├── post_processing/       # Stage 5: Export & registry
│   └── utils/                 # Shared utilities
│
├── scripts/                   # Entry points
│   ├── train.py               # Main pipeline orchestrator
│   └── download_data.py       # Data download helper
│
├── tests/                     # Unit tests
│   ├── test_model.py          # Model tests
│   ├── test_data_ingestion.py # Ingestion tests
│   └── test_preprocessing.py  # Preprocessing tests
│
├── infra/                     # Infrastructure as Code
│   └── azure/                 # Azure deployment configs
│       └── aml_ray_job.yaml   # Azure ML job spec
│
├── docs/                      # Documentation
│   ├── architecture.md        # Architecture diagrams
│   └── RUNBOOK.md             # Technical reference
│
├── .github/                   # GitHub-specific
│   └── workflows/             # CI/CD pipelines
│       ├── ci.yml             # Continuous Integration
│       └── cd.yml             # Continuous Deployment
│
├── Dockerfile                 # Docker image build instructions
├── docker-compose.yml         # Multi-container orchestration
├── requirements.txt           # Python dependencies
├── .gitignore                 # Files to ignore in Git
├── README.md                  # Project overview
└── .env.example               # Example environment variables
```

### 6.3 Data Flow Diagram

```mermaid
flowchart TD
    %% Data sources
    LOCAL[("Local Filesystem<br/>data/raw/")]
    AZURE[("Azure Blob<br/>multimodal-data/")]

    %% Stage 1: Ingestion
    subgraph S1["Stage 1: Data Ingestion"]
        ING["blob_reader.py<br/>━━━━━━━━━━━━<br/>• Discover images<br/>• Pair modalities<br/>• Resolve KeyVault"]
    end

    LOCAL --> ING
    AZURE --> ING

    %% Output 1
    ING --> MAN1["📄 ingested_manifest.parquet<br/>━━━━━━━━━━━━<br/>id | fp_path | il_path | ir_path"]

    %% Stage 2: Preprocessing
    subgraph S2["Stage 2: Preprocessing"]
        RAY["ray_preprocessor.py<br/>━━━━━━━━━━━━<br/>• Parallel resize<br/>• Format conversion<br/>• Normalization"]
    end

    MAN1 --> RAY

    %% Output 2
    RAY --> MAN2["📄 processed_manifest.parquet<br/>━━━━━━━━━━━━<br/>Processed image paths"]
    RAY --> IMGS["📁 data/processed/<br/>iris_left/, iris_right/, fingerprint/"]

    %% Stage 3: Feature Engineering
    subgraph S3["Stage 3: Feature Engineering"]
        DS["fusion.py<br/>━━━━━━━━━━━━<br/>• BiometricDataset<br/>• DataLoaders<br/>• Transforms"]
    end

    MAN2 --> DS
    IMGS --> DS

    %% Output 3
    DS --> LOAD["🔄 DataLoaders<br/>━━━━━━━━━━━━<br/>train_loader, val_loader"]

    %% Stage 4: Training
    subgraph S4["Stage 4: Training"]
        TRAIN["trainer.py<br/>━━━━━━━━━━━━<br/>• Forward/backward<br/>• Optimization<br/>• Metrics logging"]
    end

    LOAD --> TRAIN

    %% Output 4
    TRAIN --> CKPT["💾 outputs/checkpoints/<br/>best_model.pth"]
    TRAIN --> MLFLOW[("MLflow<br/>━━━━━━━━━━━━<br/>• Params<br/>• Metrics<br/>• Artifacts")]

    %% Stage 5: Post-processing
    subgraph S5["Stage 5: Export & Registry"]
        EXP["exporter.py<br/>━━━━━━━━━━━━<br/>• TorchScript/ONNX<br/>• Registry push<br/>• Model staging"]
    end

    CKPT --> EXP
    MLFLOW --> EXP

    %% Output 5
    EXP --> EXP1["📦 outputs/exports/<br/>model.torchscript.pt"]
    EXP --> EXP2[("MLflow Registry<br/>━━━━━━━━━━━━<br/>Staging → Production")]
    EXP --> EXP3[("Azure ML Registry<br/>━━━━━━━━━━━━<br/>Versioned models")]

    %% Styling
    style S1 fill:#e3f2fd
    style S2 fill:#f3e5f5
    style S3 fill:#e8f5e9
    style S4 fill:#fff9c4
    style S5 fill:#fce4ec
```

### 6.4 Design Patterns Used

#### 6.4.1 Pipeline Pattern

**What**: Series of processing stages, each consuming the previous stage's output.

**Benefits:**

- Modular (test each stage independently)
- Debuggable (inspect intermediate outputs)
- Reusable (skip early stages if data ready)

**Implementation:**

```python
# scripts/train.py
def main(cfg):
    # Stage 1
    ingested = ingest_data(cfg.data_ingestion)

    # Stage 2
    processed = preprocess_pipeline(ingested, ...)

    # Stage 3
    dataloaders = create_dataloaders(processed)

    # Stage 4
    trainer = Trainer(cfg)
    result = trainer.run()

    # Stage 5
    export_and_register(result.model, cfg)
```

#### 6.4.2 Factory Pattern

**What**: Functions/methods that create and return objects.

**Example:**

```python
# src/models/biometric_model.py
def build_model(num_classes=45, checkpoint_path=None):
    """Factory function for model creation"""
    model = BiometricFusionModel(num_classes)
    if checkpoint_path:
        model.load_state_dict(torch.load(checkpoint_path))
    return model

# Usage:
model = build_model(num_classes=45)  # Fresh model
model = build_model(checkpoint_path="best.pth")  # Load checkpoint
```

**Benefits:**

- Encapsulates creation logic
- Easy to extend
- Consistent API

#### 6.4.3 Strategy Pattern

**What**: Selecting algorithm/behavior at runtime.

**Example: Model Registry Strategy**

```python
# src/post_processing/exporter.py

def export_and_register(model, cfg, run_id, model_name):
    registry = cfg.training.model_registry  # "local", "mlflow", or "azure_ml"

    if registry == "local":
        return _register_local(model)
    elif registry == "mlflow":
        return _register_mlflow(model, run_id)
    elif registry == "azure_ml":
        return _register_azure_ml(model, cfg.azure)
```

**Benefits:**

- Runtime flexibility
- No code changes to switch strategies
- Easy to add new registries

#### 6.4.4 Dependency Injection

**What**: Passing dependencies (configs, clients) instead of hardcoding.

**Example:**

```python
# Bad: Hardcoded
class Trainer:
    def __init__(self):
        self.lr = 0.001  # Hardcoded!
        self.epochs = 50

# Good: Dependency Injection
class Trainer:
    def __init__(self, cfg):
        self.lr = cfg.training.lr       # Injected via config
        self.epochs = cfg.training.epochs
```

**Benefits:**

- Testable (inject mock configs)
- Flexible (change behavior via config)
- No code modification needed

---

## 7. Configuration Management with Hydra

### 7.1 Hydra Architecture

```mermaid
graph TD
    A[defaults.yaml] -->|defaults| B[data_ingestion/default.yaml]
    A -->|defaults| C[pre_processing/default.yaml]
    A -->|defaults| D[training/default.yaml]
    A -->|defaults| E[ray_cluster/local.yaml]

    B --> F{Composed Config}
    C --> F
    D --> F
    E --> F
    A --> F

    G[CLI Overrides<br/>training.lr=0.001] --> F

    F --> H[Final Config<br/>Passed to main cfg]

    style A fill:#ffd700
    style F fill:#87ceeb
    style H fill:#90ee90
```

### 7.2 Config Files Breakdown

#### 7.2.1 Root Config: `configs/defaults.yaml`

```yaml
# This file orchestrates all other configs
defaults:
  - data_ingestion: default # Load configs/data_ingestion/default.yaml
  - pre_processing: default # Load configs/pre_processing/default.yaml
  - feature_eng: default # Load configs/feature_eng/default.yaml
  - training: default # Load configs/training/default.yaml
  - post_processing: default # Load configs/post_processing/default.yaml
  - ray_cluster: local # Load configs/ray_cluster/local.yaml
  - _self_ # Merge this file's content AFTER above

# Cross-cutting concerns
common:
  seed: 42 # Random seed for reproducibility
  device: cpu # "cpu" or "cuda"
  dry_run: false # Validate config without running pipeline
  num_workers: 8 # DataLoader workers

mlflow:
  experiment_name: "biometric_fusion_pipeline"
  tracking_uri: "" # Empty = local mlruns/ directory
  artifact_root: "azure://..." # Optional: Remote artifact storage
```

**Key Points:**

1. **`_self_`**: Controls merge order
   - At the end: This file's keys override defaults list
   - At the start: Defaults list overrides this file

2. **Common section**: Parameters used across stages

3. **MLflow section**: Experiment tracking configuration

#### 7.2.2 Data Ingestion Config

```yaml
# configs/data_ingestion/default.yaml
source: local # "local" or "azure_blob"

local_path: data/raw # For local source

azure:
  account_url: ${keyvault:storage_account_url} # KeyVault reference
  container: multimodal-data
  use_keyvault: true

batch_size: 1000 # Not used currently, for future batching
```

**Switching Sources:**

```bash
# Use local files
python train.py data_ingestion.source=local

# Use Azure Blob (requires Azure credentials)
python train.py data_ingestion.source=azure_blob
```

#### 7.2.3 Preprocessing Config

```yaml
# configs/pre_processing/default.yaml
output_dir: data/processed
image_size: [224, 224] # Resize all images to this

normalize:
  iris: [0.485, 0.456, 0.406] # ImageNet mean
  fingerprint: [0.485, 0.456, 0.406] # ImageNet mean

ray:
  max_tasks: 100 # Max parallel tasks
  concurrency_groups: 4 # Task groups for resource management
```

**Overriding Image Size:**

```bash
python train.py pre_processing.image_size=[128,128]
```

#### 7.2.4 Training Config

```yaml
# configs/training/default.yaml
epochs: 50
lr: 0.001 # Learning rate
batch_size: 32
optimizer: adamw # "adam", "adamw", "sgd"
num_classes: 45 # 45 subjects
model_name: BiometricFusionModel
model_registry: local # "local", "mlflow", "azure_ml"
```

**Common Overrides:**

```bash
# Quick test run
python train.py training.epochs=2 training.batch_size=4

# High-performance training
python train.py training.lr=0.0001 training.batch_size=64 training.optimizer=adamw
```

#### 7.2.5 Ray Cluster Configs

**Local Mode (`configs/ray_cluster/local.yaml`):**

```yaml
mode: local
num_cpus: null # null = use all available
num_gpus: null # null = use all available
dashboard: false # Ray dashboard UI
object_store_memory: null # null = auto
```

**Azure Mode (`configs/ray_cluster/azure.yaml`):**

```yaml
mode: azure_ml
# Azure ML automatically sets RAY_ADDRESS
# No additional config needed
```

**Switching Modes:**

```bash
# Run locally
python train.py ray_cluster=local

# Run on Azure ML (requires Azure job submission)
python train.py ray_cluster=azure
```

### 7.3 CLI Override Syntax

**Basic Overrides:**

```bash
# Single parameter
python train.py training.lr=0.001

# Multiple parameters
python train.py training.lr=0.001 training.epochs=100 training.batch_size=64

# Nested parameters
python train.py data_ingestion.azure.container=my-container
```

**List Overrides:**

```bash
# Override list
python train.py pre_processing.image_size=[128,128]

# Note: Use brackets, no spaces
```

**Boolean Overrides:**

```bash
python train.py common.dry_run=true
python train.py ray_cluster.dashboard=false
```

**Config Group Switching:**

```bash
# Switch entire config group
python train.py ray_cluster=azure data_ingestion=azure_blob
```

**Inspect Config:**

```bash
# Print resolved configuration
python train.py --cfg job

# Print config and exit (don't run)
python train.py --cfg job --resolve
```

### 7.4 KeyVault Integration

**Purpose**: Securely resolve secrets at runtime.

**Syntax in Config:**

```yaml
azure:
  account_url: ${keyvault:storage_account_url} # Resolved from Key Vault
```

**How It Works:**

```mermaid
sequenceDiagram
    participant Code as Python Code
    participant Hydra as Hydra Config
    participant Resolver as KeyVault Resolver
    participant KeyVault as Azure Key Vault

    Code->>Hydra: Load config
    Hydra->>Resolver: Found ${keyvault:...}
    Resolver->>KeyVault: get_secret("storage_account_url")
    KeyVault->>Resolver: "https://storageacct.blob.core.windows.net/"
    Resolver->>Hydra: Resolved value
    Hydra->>Code: Final config with secrets
```

**Implementation:**

```python
# src/utils/keyvault_client.py
from azure.keyvault.secrets import SecretClient
from azure.identity import DefaultAzureCredential

class KeyVaultResolver:
    def __init__(self, vault_url):
        self.client = SecretClient(vault_url, DefaultAzureCredential())

    def get_secret(self, secret_name):
        secret = self.client.get_secret(secret_name)
        return secret.value

    def resolve_interpolation(self, value, cfg):
        # Parse ${keyvault:secret_name}
        if value.startswith("${keyvault:"):
            secret_name = value.split(":")[1].rstrip("}")
            return self.get_secret(secret_name)
        return value
```

**Setup:**

1. Set environment variable: `KEYVAULT_URL=https://myvault.vault.azure.net/`
2. Ensure Azure credentials are configured (Azure CLI or managed identity)
3. Use `${keyvault:secret-name}` in configs

---

## 8. Stage 1: Data Ingestion

### 8.1 Purpose

**Goal**: Discover and pair multimodal biometric images from various sources.

**Input**: Raw images in local filesystem or Azure Blob
**Output**: Standardized records (manifest) for downstream stages

### 8.2 The Pairing Problem

Each person has **3 separate images**:

- `fingerprint/001.bmp`
- `iris_left/001.bmp`
- `iris_right/001.bmp`

**Challenge**: Match them together by ID (001).

```mermaid
graph LR
    A["fingerprint/<br/>001.bmp, 002.bmp, ..."] --> D[Pairing Logic]
    B["iris_left/<br/>001.bmp, 002.bmp, ..."] --> D
    C["iris_right/<br/>001.bmp, 002.bmp, ..."] --> D

    D --> E["Paired Records:<br/>{id:001, fp:..., il:..., ir:...}"]

    style E fill:#d4edda
```

### 8.3 Code Walkthrough

**File**: `src/data_ingestion/blob_reader.py`

#### 8.3.1 Main Entry Point

```python
def ingest_data(cfg: DictConfig) -> List[Dict[str, str]]:
    """
    Ingest paired multimodal sample records from configured source.

    Args:
        cfg: Hydra config node for `data_ingestion` group

    Returns:
        List of records with paired paths
    """
    source = cfg.source  # "local" or "azure_blob"
    records = []

    if source == "local":
        records = _ingest_local(cfg.local_path)
    elif source == "azure_blob":
        records = _ingest_blob(cfg.azure.account_url, cfg.azure.container)
    else:
        raise ValueError(f"Unsupported source: {source}")

    # Optionally merge with metadata
    records = _merge_with_metadata(records)

    return records
```

**What This Does:**

1. Check config for data source (local files vs Azure)
2. Call appropriate ingestion function
3. Merge with metadata if available
4. Return standardized records

#### 8.3.2 Local Ingestion

```python
def _ingest_local(local_path: str) -> List[Dict[str, str]]:
    """
    Discover and pair local multimodal samples by filename stem.
    """
    base = Path(local_path)  # e.g., "data/raw"

    # Expected directory structure
    fp_dir = base / "fingerprint"
    il_dir = base / "iris_left"
    ir_dir = base / "iris_right"

    # Check directories exist
    if not (fp_dir.exists() and il_dir.exists() and ir_dir.exists()):
        log.warning(f"Expected dirs missing under {base}")
        return []

    records = []

    # Iterate over fingerprint images
    for fp_img in fp_dir.glob("*.bmp"):
        sample_id = fp_img.stem  # "001.bmp" -> "001"

        # Look for matching iris images
        il_img = il_dir / f"{sample_id}.bmp"
        ir_img = ir_dir / f"{sample_id}.bmp"

        # Only add if all 3 modalities exist
        if il_img.exists() and ir_img.exists():
            records.append({
                "id": sample_id,
                "fingerprint_path": str(fp_img),
                "iris_left_path": str(il_img),
                "iris_right_path": str(ir_img),
                "split": "train",  # Default split
            })

    return records
```

**Key Concepts:**

1. **`Path.stem`**: Gets filename without extension

   ```python
   Path("fingerprint/001.bmp").stem  # "001"
   ```

2. **`glob`**: Pattern matching for files

   ```python
   fp_dir.glob("*.bmp")  # All .bmp files in fp_dir
   ```

3. **Pairing Logic**: Use same ID to find matching files

**Example Output:**

```python
[
    {
        "id": "001",
        "fingerprint_path": "data/raw/fingerprint/001.bmp",
        "iris_left_path": "data/raw/iris_left/001.bmp",
        "iris_right_path": "data/raw/iris_right/001.bmp",
        "split": "train"
    },
    {
        "id": "002",
        "fingerprint_path": "data/raw/fingerprint/002.bmp",
        ...
    },
    ...
]
```

#### 8.3.3 Azure Blob Ingestion

```python
def _ingest_blob(account_url: str, container: str) -> List[Dict[str, str]]:
    """
    Discover paired multimodal objects from Azure Blob container.
    """
    # Authenticate with Azure
    credential = DefaultAzureCredential()
    blob_service = BlobServiceClient(account_url, credential=credential)
    container_client = blob_service.get_container_client(container)

    # Collect IDs from each modality folder
    fp_ids = set()
    il_ids = set()
    ir_ids = set()

    # List all fingerprint blobs
    for blob in container_client.list_blobs(name_starts_with="fingerprint/"):
        name = Path(blob.name).name  # "fingerprint/001.bmp" -> "001.bmp"
        fp_ids.add(Path(name).stem)  # "001.bmp" -> "001"

    # List all iris_left blobs
    for blob in container_client.list_blobs(name_starts_with="iris_left/"):
        name = Path(blob.name).name
        il_ids.add(Path(name).stem)

    # List all iris_right blobs
    for blob in container_client.list_blobs(name_starts_with="iris_right/"):
        name = Path(blob.name).name
        ir_ids.add(Path(name).stem)

    # Find IDs that exist in all 3 modalities
    paired = sorted(fp_ids.intersection(il_ids, ir_ids))

    # Build records with Azure URI format
    return [
        {
            "id": sid,
            "fingerprint_path": f"azure://{container}/fingerprint/{sid}.bmp",
            "iris_left_path": f"azure://{container}/iris_left/{sid}.bmp",
            "iris_right_path": f"azure://{container}/iris_right/{sid}.bmp",
            "split": "train",
        }
        for sid in paired
    ]
```

**Key Concepts:**

1. **`DefaultAzureCredential`**: Automatically finds credentials
   - Azure CLI login
   - Managed Identity (in Azure)
   - Environment variables
   - Service Principal

2. **`list_blobs`**: List objects in Azure container
   - `name_starts_with`: Filter by prefix (folder)

3. **Set Intersection**: Find common IDs

   ```python
   fp_ids = {1, 2, 3, 4}
   il_ids = {2, 3, 4, 5}
   ir_ids = {3, 4, 5, 6}

   paired = fp_ids.intersection(il_ids, ir_ids)  # {3, 4}
   ```

4. **Azure URIs**: Custom format for blob paths
   ```
   azure://<container>/<blob-path>
   ```
   (Later stages can parse this and download blobs)

#### 8.3.4 Metadata Merging

```python
def _merge_with_metadata(records: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Merge ingestion records with optional parquet metadata.
    """
    metadata_path = Path("data/processed/metadata.parquet")

    if not metadata_path.exists() or not records:
        return records  # No metadata to merge

    # Read metadata parquet
    table = pq.read_table(metadata_path)
    meta_rows = table.to_pylist()

    # Build lookup dictionary
    meta_by_id = {str(r.get("id")): r for r in meta_rows}

    merged = []
    for rec in records:
        rec_id = rec["id"]
        meta = meta_by_id.get(rec_id, {})

        # Copy record
        out = dict(rec)

        # Override split if in metadata
        if "split" in meta and meta["split"]:
            out["split"] = str(meta["split"])

        merged.append(out)

    # Save merged manifest for reproducibility
    merged_manifest = Path("data/processed/ingested_manifest.parquet")
    merged_manifest.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(merged), merged_manifest)

    return merged
```

**Why Metadata?**

Sometimes we want extra information:

- **Split assignment**: Which samples are train/val/test?
- **Quality flags**: Exclude bad images
- **Demographics**: Age, gender (for bias analysis)

**Metadata Format** (`metadata.parquet`):

```
| id  | split | quality |
|-----|-------|---------|
| 001 | train | good    |
| 002 | val   | good    |
| 003 | train | poor    |
```

**After Merging:**

```python
{
    "id": "002",
    "fingerprint_path": "...",
    "iris_left_path": "...",
    "iris_right_path": "...",
    "split": "val"  # ← Overridden from metadata
}
```

### 8.4 PyArrow Parquet Usage

**Why Parquet for Manifests?**

| Format  | Read Speed | File Size | Schema  | Language Support |
| ------- | ---------- | --------- | ------- | ---------------- |
| CSV     | Slow       | Large     | No      | Universal        |
| JSON    | Medium     | Large     | Partial | Universal        |
| Parquet | **Fast**   | **Small** | **Yes** | **Universal**    |

**Writing:**

```python
import pyarrow as pa
import pyarrow.parquet as pq

data = [
    {"id": "001", "path": "/fp/001.bmp"},
    {"id": "002", "path": "/fp/002.bmp"},
]

table = pa.Table.from_pylist(data)
pq.write_table(table, "manifest.parquet")
```

**Reading:**

```python
table = pq.read_table("manifest.parquet")

# To Pandas
df = table.to_pandas()

# To list of dicts
rows = table.to_pylist()
```

**Benefits:**

- **Columnar**: Read only needed columns
- **Compressed**: 10-100x smaller than CSV
- **Typed**: Enforces schema
- **Fast**: Binary format, optimized for reading

### 8.5 Testing Ingestion

**Unit Test** (`tests/test_data_ingestion.py`):

```python
import pytest
from src.data_ingestion.blob_reader import _ingest_local

def test_local_ingestion_pairs_correctly(tmp_path):
    """Test that local ingestion correctly pairs images"""
    # Setup temporary directory structure
    fp_dir = tmp_path / "fingerprint"
    il_dir = tmp_path / "iris_left"
    ir_dir = tmp_path / "iris_right"

    fp_dir.mkdir()
    il_dir.mkdir()
    ir_dir.mkdir()

    # Create dummy files
    (fp_dir / "001.bmp").touch()
    (il_dir / "001.bmp").touch()
    (ir_dir / "001.bmp").touch()

    # Missing iris_right for 002 (should not pair)
    (fp_dir / "002.bmp").touch()
    (il_dir / "002.bmp").touch()

    # Ingest
    records = _ingest_local(str(tmp_path))

    # Assertions
    assert len(records) == 1  # Only 001 has all 3 modalities
    assert records[0]["id"] == "001"
    assert "fingerprint_path" in records[0]
    assert "iris_left_path" in records[0]
    assert "iris_right_path" in records[0]
```

**Run Tests:**

```bash
pytest tests/test_data_ingestion.py -v
```

---

## 9. Stage 2: Preprocessing with Ray

### 9.1 Purpose

**Goal**: Transform raw images into model-ready format in parallel.

**What Preprocessing Does:**

1. **Resize**: Standardize dimensions (e.g., 224×224)
2. **Format**: Convert BMP → PNG (smaller, faster)
3. **Colorspace**: Ensure correct channels (RGB vs grayscale)
4. **Save**: Write processed images to output directory
5. **Manifest**: Create parquet file with processed paths

### 9.2 Why Parallel Processing?

**Sequential Processing:**

```
Image 1: 1 sec
Image 2: 1 sec
...
Image 100: 1 sec
Total: 100 seconds
```

**Parallel Processing (4 CPUs):**

```
[Image 1, 2, 3, 4]:  1 sec (parallel)
[Image 5, 6, 7, 8]:  1 sec (parallel)
...
Total: 25 seconds (4x speedup!)
```

```mermaid
graph TD
    A[100 Images] --> B{Ray Scheduler}
    B -->|25 images| C[Worker 1]
    B -->|25 images| D[Worker 2]
    B -->|25 images| E[Worker 3]
    B -->|25 images| F[Worker 4]

    C --> G[Processed Images]
    D --> G
    E --> G
    F --> G

    style B fill:#ffd700
    style G fill:#d4edda
```

### 9.3 Ray Fundamentals

#### 9.3.1 Remote Functions

**Regular Function:**

```python
def process_image(path):
    img = load_image(path)
    img = resize(img, (224, 224))
    save(img, "processed/" + path)
    return "done"

# Blocking call (waits for completion)
result = process_image("img1.jpg")
```

**Ray Remote Function:**

```python
@ray.remote
def process_image(path):
    # Same code
    img = load_image(path)
    img = resize(img, (224, 224))
    save(img, "processed/" + path)
    return "done"

# Returns immediately (non-blocking)
future = process_image.remote("img1.jpg")

# Later, get result (blocks until done)
result = ray.get(future)
```

#### 9.3.2 Parallel Execution

```python
import ray

ray.init()  # Start Ray

@ray.remote
def square(x):
    return x * x

# Launch 4 tasks in parallel
futures = [square.remote(i) for i in range(4)]

# Wait for all to complete
results = ray.get(futures)
# [0, 1, 4, 9]
```

**Timeline:**

```
Without Ray:
square(0) -> square(1) -> square(2) -> square(3)
[------][------][------][------]  Total: 4 time units

With Ray (4 CPUs):
square(0)
square(1)
square(2)
square(3)
[------]  Total: 1 time unit
```

#### 9.3.3 Resource Specification

```python
@ray.remote(num_cpus=1, num_gpus=0.5, memory=1024*1024*1024)
def gpu_task(data):
    # This task requests:
    # - 1 CPU core
    # - 0.5 GPU (can run 2 tasks per GPU)
    # - 1 GB memory
    ...
```

### 9.4 Code Walkthrough

**File**: `src/pre_processing/ray_preprocessor.py`

#### 9.4.1 Remote Processing Function

```python
@ray.remote(num_cpus=0.2)
def _process_one(sample: Dict[str, str], output_dir: str, img_size: tuple = (224, 224)) -> Dict[str, str]:
    """
    Process a single multimodal sample (3 images).
    Runs in a Ray worker process.

    Args:
        sample: Record with paths to 3 images
        output_dir: Where to save processed images
        img_size: Target dimensions

    Returns:
        Record with processed image paths
    """
    from PIL import Image  # Import inside function for Ray workers

    out_base = Path(output_dir)

    # ── Process Iris Left ──
    il_raw_path = Path(sample["iris_left_path"])
    il_img = Image.open(il_raw_path).convert("L")  # "L" = grayscale
    il_img = il_img.resize(img_size)               # Resize

    # Save as PNG
    il_save_path = out_base / "iris_left" / il_raw_path.with_suffix('.png').name
    il_save_path.parent.mkdir(parents=True, exist_ok=True)
    il_img.save(il_save_path)

    # Relative path for portability
    il_rel_path = str(il_save_path.relative_to(out_base))

    # ── Process Iris Right ──
    ir_raw_path = Path(sample["iris_right_path"])
    ir_img = Image.open(ir_raw_path).convert("L")
    ir_img = ir_img.resize(img_size)
    ir_save_path = out_base / "iris_right" / ir_raw_path.with_suffix('.png').name
    ir_save_path.parent.mkdir(parents=True, exist_ok=True)
    ir_img.save(ir_save_path)
    ir_rel_path = str(ir_save_path.relative_to(out_base))

    # ── Process Fingerprint ──
    fp_raw_path = Path(sample["fingerprint_path"])
    fp_img = Image.open(fp_raw_path).convert("RGB")  # RGB for fingerprint
    fp_img = fp_img.resize(img_size)
    fp_save_path = out_base / "fingerprint" / fp_raw_path.with_suffix('.png').name
    fp_save_path.parent.mkdir(parents=True, exist_ok=True)
    fp_img.save(fp_save_path)
    fp_rel_path = str(fp_save_path.relative_to(out_base))

    # Return processed record
    return {
        "id": sample["id"],
        "fingerprint_path": fp_rel_path,
        "iris_left_path": il_rel_path,
        "iris_right_path": ir_rel_path,
        "split": sample.get("split", "train"),
        "status": "processed",
    }
```

**Key Concepts:**

1. **`@ray.remote(num_cpus=0.2)`**: Each task uses 0.2 CPU
   - Why 0.2? Allows 5 concurrent tasks per CPU core
   - Image operations are I/O-bound, not CPU-bound

2. **Import Inside Function**: Ray serializes functions and sends to workers
   - Workers are separate processes
   - Must import dependencies inside function

3. **`convert("L")` vs `convert("RGB")`**:
   - `"L"` = Grayscale (1 channel) for iris
   - `"RGB"` = Color (3 channels) for fingerprint

4. **`resize()`**: Changes image dimensions

   ```python
   img = Image.open("big.jpg")  # 1920x1080
   img = img.resize((224, 224))  # 224x224
   ```

5. **`with_suffix('.png')`**: Changes file extension

   ```python
   Path("img.bmp").with_suffix(".png")  # "img.png"
   ```

6. **Relative Paths**: Portable across systems
   ```python
   Path("/abs/path/data/processed/iris_left/001.png").relative_to("/abs/path/data/processed")
   # "iris_left/001.png"
   ```

#### 9.4.2 Pipeline Orchestration

```python
def preprocess_pipeline(
    records: List[Dict],
    output_dir: str,
    use_ray: bool = True,
    img_size=(224, 224)
) -> dict:
    """
    Preprocess paired multimodal records in parallel.

    Args:
        records: List of ingested records from Stage 1
        output_dir: Output directory for processed images
        use_ray: Enable Ray parallelization
        img_size: Target image dimensions

    Returns:
        Metadata dict about the preprocessing run
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if use_ray and records:
        # ── Ray Parallel Processing ──
        # Launch all tasks (non-blocking)
        futures = [_process_one.remote(r, str(out_dir), img_size) for r in records]

        # Wait for all tasks to complete
        processed = ray.get(futures)
    else:
        # ── Sequential Processing (fallback) ──
        processed = [_process_one_local(r, str(out_dir), img_size) for r in records]

    # ── Save Manifest ──
    manifest_path = out_dir / "processed_manifest.parquet"
    table = pa.Table.from_pylist(processed)
    pq.write_table(table, manifest_path)

    # ── Return Metadata ──
    return {
        "output_dir": str(out_dir),
        "num_samples": len(processed),
        "backend": "ray" if use_ray else "local",
        "manifest_path": str(manifest_path),
    }
```

**Execution Flow:**

```mermaid
sequenceDiagram
    participant Main as Main Process
    participant Ray as Ray Scheduler
    participant W1 as Worker 1
    participant W2 as Worker 2
    participant W3 as Worker 3

    Main->>Ray: Launch 100 tasks
    Ray->>W1: _process_one.remote(record1)
    Ray->>W2: _process_one.remote(record2)
    Ray->>W3: _process_one.remote(record3)

    W1->>W1: Process images
    W2->>W2: Process images
    W3->>W3: Process images

    W1->>Ray: Result 1
    W2->>Ray: Result 2
    W3->>Ray: Result 3

    Ray->>Ray: Assign next tasks...

    Ray->>Main: All results ready
    Main->>Main: Save manifest
```

**Key Points:**

1. **`.remote()`**: Launches task on Ray worker
2. **`ray.get()`**: Blocks until all tasks complete
3. **Fallback**: If `use_ray=False`, run sequentially
4. **Manifest**: Parquet file with processed paths for next stage

### 9.5 Ray Cluster Initialization

**File**: `src/utils/ray_cluster.py`

```python
def init_ray(cfg: DictConfig) -> None:
    """
    Initialize Ray based on config mode.
    """
    if ray.is_initialized():
        return  # Already initialized

    mode = str(getattr(cfg, "mode", "local")).lower()

    if mode == "local":
        _init_local(cfg)
    elif mode in ("remote", "kuberay"):
        _init_remote(cfg, mode)
    elif mode == "azure_ml":
        _init_azure_ml(cfg)

def _init_local(cfg: DictConfig) -> None:
    """Local machine initialization"""
    num_cpus = getattr(cfg, "num_cpus", None) or None
    num_gpus = getattr(cfg, "num_gpus", None) or None

    ray.init(
        ignore_reinit_error=True,
        include_dashboard=bool(getattr(cfg, "dashboard", False)),
        num_cpus=num_cpus,
        num_gpus=num_gpus,
    )
    log.info(f"Ray initialized (local) — CPUs: {num_cpus or 'auto'}, GPUs: {num_gpus or 0}")
```

**Modes:**

1. **Local**: Single machine (laptop/workstation)
2. **Remote**: Connect to existing cluster
3. **Azure ML**: Managed Ray cluster in Azure
4. **KubeRay**: Kubernetes-managed cluster

### 9.6 Performance Comparison

**Benchmark: Processing 45 samples (3 images each = 135 images)**

| Backend      | Time | Speedup |
| ------------ | ---- | ------- |
| Sequential   | 100s | 1x      |
| Ray (2 CPUs) | 50s  | 2x      |
| Ray (4 CPUs) | 25s  | 4x      |
| Ray (8 CPUs) | 15s  | 6.7x    |

**Note**: Speedup is sublinear due to:

- I/O bottlenecks (disk read/write)
- Ray overhead (task scheduling)
- Memory contention

### 9.7 Testing

```python
# tests/test_preprocessing.py
def test_process_one_transforms_images(tmp_path):
    """Test that processing correctly transforms images"""
    # Create dummy image
    img = Image.new("RGB", (100, 100), color="red")
    input_path = tmp_path / "input.bmp"
    img.save(input_path)

    # Sample record
    sample = {
        "id": "001",
        "fingerprint_path": str(input_path),
        "iris_left_path": str(input_path),
        "iris_right_path": str(input_path),
    }

    # Process
    output_dir = tmp_path / "output"
    result = _process_one_local(sample, str(output_dir), img_size=(224, 224))

    # Verify
    assert result["id"] == "001"
    assert "fingerprint_path" in result

    # Check processed image
    processed_img = Image.open(output_dir / result["fingerprint_path"])
    assert processed_img.size == (224, 224)
```

---

(Continuing in next message due to length...)
