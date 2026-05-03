# Architecture Diagrams

## 1 — ML Lifecycle (Repository-Level)

End-to-end view of how data flows from source through all pipeline stages to a
registered, staged model, plus the CI/CD loop.

```mermaid
flowchart TD
    %% ── Data sources ──────────────────────────────────────────────────────────
    DS1[("Local filesystem\ndata/raw/iris/\ndata/raw/fingerprint/")]
    DS2[("Azure ADLS Gen2 /\nBlob Storage\niris/  fingerprint/")]

    %% ── Pipeline stages ───────────────────────────────────────────────────────
    subgraph PIPELINE["Pipeline  —  scripts/train.py"]
        direction TB

        S1["Stage 1 · Data Ingestion\nsrc/data_ingestion/blob_reader.py\n─────────────────────────────\n• Discover & pair iris↔fingerprint\n• Keyvault secret resolution\n• Emit ingested_manifest.parquet"]

        S2["Stage 2 · Pre-processing\nsrc/pre_processing/ray_preprocessor.py\n─────────────────────────────\n• Ray-parallel transforms\n• Output: processed_manifest.parquet"]

        S3["Stage 3 · Feature Engineering\nsrc/feature_eng/fusion.py\n─────────────────────────────\n• BiometricDataset (iris + fp → tensor)\n• Train / Val multimodal DataLoaders\n• Configurable img_size, normalisation"]

        S4["Stage 4 · Training\nsrc/training/trainer.py\n─────────────────────────────\n• IrisCNN (×2) + FingerprintNet + Fusion MLP\n• Adam  ·  CrossEntropyLoss\n• Per-epoch metrics (train_acc, val_acc)\n• Checkpoint best val_acc"]

        S5["Stage 5 · Post-processing\nsrc/post_processing/exporter.py\n─────────────────────────────\n• TorchScript / ONNX export\n• Registry push (see routing below)"]

        S1 --> S2 --> S3 --> S4 --> S5
    end

    %% ── Config ────────────────────────────────────────────────────────────────
    HC{"Hydra Configuration\nconfigs/defaults.yaml\n+ stage overrides\n+ CLI overrides"}

    %% ── MLflow tracking ───────────────────────────────────────────────────────
    MLF[("MLflow Tracking Server\n────────────────────\nExperiment: biometric_training\n• log_params  (lr, epochs, …)\n• log_metric  (loss, acc, throughput)\n• log_model   (best_model artifact)\nTracking URI via MLFLOW_TRACKING_URI")]

    %% ── Model registries ──────────────────────────────────────────────────────
    subgraph REGISTRY["Model Registry  (training.model_registry)"]
        direction LR
        LR_BOX["local\noutputs/exports/\nmodel.torchscript.pt"]
        MR_BOX["mlflow\nMLflow Model Registry\nStaging → Production"]
        AR_BOX["azure_ml\nAzure ML Model Registry\nversioned asset"]
    end

    %% ── Ray cluster ───────────────────────────────────────────────────────────
    subgraph RAY["Ray Cluster  (ray_cluster.mode)"]
        direction LR
        RL["local\nray.init()"]
        RR["remote / kuberay\nray.init(address=…)"]
        RA["azure_ml\nRAY_ADDRESS injected\nby AML runtime"]
    end

    %% ── CI/CD ─────────────────────────────────────────────────────────────────
    subgraph CICD["CI / CD  —  .github/workflows/"]
        CI_JOB["CI  (ci.yml)\nruff lint\npytest tests/\ndry-run validate"]
        CD_JOB["CD  (cd.yml)\nDocker build + push → ghcr.io\nModel artifact validate\nGitHub Release"]
    end

    %% ── Wiring ────────────────────────────────────────────────────────────────
    DS1 --> S1
    DS2 --> S1

    HC --> S1
    HC --> S2
    HC --> S3
    HC --> S4
    HC --> S5

    S2 --> RAY
    RAY --> S2

    S4 -->|"params / metrics / model artifact"| MLF
    MLF -.->|"run_id → register_model()"| MR_BOX

    S5 --> LR_BOX
    S5 --> MR_BOX
    S5 --> AR_BOX

    CI_JOB -->|"gate on PR / push"| PIPELINE
    CD_JOB -->|"containerise + publish"| PIPELINE
```

---

## 2 — Azure Cloud Architecture

How this repository maps onto Azure services when running fully in the cloud.
Data lives on ADLS Gen2, training runs on Azure ML GPU compute with Ray autoscaling,
and the model is versioned in Azure ML Model Registry.

```mermaid
flowchart TD
    %% ── External actors ───────────────────────────────────────────────────────
    DEV(["👩‍💻 Developer /\nData Scientist"])
    GH(["GitHub\nCI/CD Actions"])

    %% ── Azure boundary ────────────────────────────────────────────────────────
    subgraph AZURE["Microsoft Azure"]

        %% ── Data layer ──────────────────────────────────────────────────────
        subgraph DATA["Data Layer"]
            ADLS[("ADLS Gen2\n─────────────\ncontainer: raw-data\n  iris/\n  fingerprint/\n─────────────\ncontainer: processed\n  *_manifest.parquet")]
            BLOB[("Azure Blob\n─────────────\ncontainer: model-artifacts\n  checkpoints/\n  exports/")]
        end

        %% ── Security ─────────────────────────────────────────────────────────
        AKV[("Azure Key Vault\n─────────────\nstorage_account_url\nmlflow_tracking_uri\napp secrets")]

        %% ── Container registry ───────────────────────────────────────────────
        ACR[("Azure Container\nRegistry\n─────────────\nbiometric-mlops:<tag>")]

        %% ── Compute layer ────────────────────────────────────────────────────
        subgraph COMPUTE["Compute Layer"]
            direction LR

            subgraph AML_COMP["Azure ML Managed Compute"]
                AML_HEAD["AML Job Head Node\nGPU: Standard_NC6s_v3\n─ Ray head process\n─ scripts/train.py\n─ Stages 1, 4, 5"]
                AML_WRK["AML Worker Nodes\n(autoscale 0 → N)\nGPU: Standard_NC6s_v3\n─ Ray worker processes\n─ Stage 2 preprocessing\n─ Stage 3 dataloaders"]
                AML_HEAD <-->|"Ray object store\n(gRPC port 6379)"| AML_WRK
            end

            subgraph AKS_COMP["AKS + KubeRay (alternative)"]
                KUBE_HEAD["KubeRay Head Pod\nRayService / RayCluster CRD\n─ ray.init address"]
                KUBE_WRK["GPU Worker Pods\nnode-pool: gpu-nodes\nrequests: nvidia.com/gpu: 1"]
                KUBE_HEAD <-->|"Ray cluster"| KUBE_WRK
            end
        end

        %% ── ML tracking & registry ───────────────────────────────────────────
        subgraph MLOPS_LAYER["MLOps Tracking & Registry"]
            MLFSRV["MLflow Tracking Server\n(AML built-in or self-hosted)\n─────────────────────\nExperiments · Runs\nParams · Metrics\nModel artifacts"]
            AMLREG["Azure ML Model Registry\n─────────────────────\nBiometricFusionModel\nv1 (Staging)\nv2 (Production)\n…"]
        end

        %% ── Serving layer ────────────────────────────────────────────────────
        subgraph SERVING["Serving Layer"]
            EP["Azure ML Online Endpoint\n(real-time inference)\n─ iris + fp → identity score"]
            BATCH["Azure ML Batch Endpoint\n(bulk scoring)"]
        end

        %% ── Observability ────────────────────────────────────────────────────
        MON["Azure Monitor\n+Application Insights\n─────────────────────\nLatency · Error rate\nData drift alerts\nMLflow metric dashboards"]
    end

    %% ── Wiring ────────────────────────────────────────────────────────────────
    DEV -->|"git push / PR"| GH
    GH -->|"docker build + push"| ACR
    GH -->|"az ml job create\n(infra/azure/aml_ray_job.yaml)"| AML_HEAD

    ACR -->|"pull training image"| AML_HEAD
    ACR -->|"pull training image"| KUBE_HEAD

    AKV -->|"Managed Identity\nsecret injection"| AML_HEAD
    AKV -->|"Managed Identity\nsecret injection"| KUBE_HEAD

    ADLS -->|"read raw data\n(azure_blob source)"| AML_HEAD
    ADLS -->|"read raw data"| AML_WRK
    AML_HEAD -->|"write processed manifests"| ADLS

    AML_HEAD -->|"log runs / metrics / model"| MLFSRV
    AML_HEAD -->|"register_model  (Stage 5)"| AMLREG
    AML_HEAD -->|"checkpoint + export artifacts"| BLOB

    AMLREG -->|"deploy Staging → Production"| EP
    AMLREG -->|"deploy batch scoring"| BATCH

    EP --> MON
    BATCH --> MON
    MLFSRV --> MON

    %% AKS alternative path
    GH -.->|"kubectl apply KubeRay CRD\n(alternative compute)"| KUBE_HEAD
    ADLS -.->|"read data"| KUBE_WRK
```

---

## 3 — MLflow Model Lifecycle

Detailed state transitions once training completes.

```mermaid
stateDiagram-v2
    [*] --> Logged : mlflow.pytorch.log_model()\nduring training run

    Logged --> Registered : mlflow.register_model()\nexporter.py — model_registry=mlflow

    Registered --> Staging : MlflowClient.transition_model_version_stage()\n"Staging"  (automatic after registration)

    Staging --> Production : Manual promotion\nor CD gate (metrics threshold check)

    Staging --> Archived : Superseded by newer version

    Production --> Archived : Replaced by next Production version

    Production --> Serving : Deploy to Online Endpoint\n(Azure ML / self-hosted)

    Serving --> [*] : Endpoint deleted / model retired
```

---

## 4 — On-Demand GPU via Ray on Azure: Decision Flow

```mermaid
flowchart TD
    START(["Start: scripts/train.py\nray_cluster.mode = ?"])

    LOCAL{"mode = local"}
    REMOTE{"mode = remote\nor kuberay"}
    AZML{"mode = azure_ml"}

    L1["ray.init()\nCurrent machine\nCPU / local GPU"]

    R1{"RAY_ADDRESS set\nor address in config?"}
    R2["ray.init(address=address)\nConnect to external cluster\n(AKS KubeRay or standalone)"]
    R_ERR["Raise ValueError\n—\nSet ray_cluster.address\nor RAY_ADDRESS env var"]

    A1{"RAY_ADDRESS env var\ninjected by AzureML?"}
    A2["ray.init(address='auto')\nConnects to AML-managed\nRay head node\n(on-demand GPU workers\nscale 0→N automatically)"]
    A_WARN["ray.init(address='auto')\nWarning: RAY_ADDRESS not set,\nfalling back to local"]

    START --> LOCAL
    START --> REMOTE
    START --> AZML

    LOCAL --> L1
    REMOTE --> R1
    R1 -->|"Yes"| R2
    R1 -->|"No"| R_ERR
    AZML --> A1
    A1 -->|"Yes (inside AML job)"| A2
    A1 -->|"No (running locally)"| A_WARN
```
