# Multimodal Biometric MLOps — Documentation Index

> **Audience:** All contributors and reviewers of the `Bosch_MLOps_assignment` project.  
> **Purpose:** Navigation hub for the four-part comprehensive guide.

---

## Quick Links

| Document                                                           | Contents                                                                                                                      | Best for                                       |
| ------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------- |
| [Part 1 — Foundations](GUIDE_PART1_Foundations.md)                 | Project overview, setup, technology stack, Hydra config system                                                                | Anyone new to the project; environment setup   |
| [Part 2 — Data Pipeline](GUIDE_PART2_DataPipeline.md)              | Data ingestion (Stage 1), Ray preprocessing (Stage 2), Feature engineering (Stage 3)                                          | Data engineers; understanding data flow        |
| [Part 3 — Models & Training](GUIDE_PART3_ModelsTrainingServing.md) | Model architecture, training loop + AMP/DDP, FastAPI serving, MLflow                                                          | ML engineers; model development                |
| [**Model Architecture Deep-Dive**](GUIDE_MODEL_ARCHITECTURE.md)    | Every layer explained from scratch: CNN concepts, IrisCNN, MobileNetV2, fusion, loss, transforms, parameter counts, debugging | Anyone studying the model in depth; interviews |
| [Part 4 — Operations](GUIDE_PART4_Operations.md)                   | Docker, CI/CD, Azure integration, testing, troubleshooting, interview Q&A                                                     | DevOps; production; interview prep             |
| [Architecture](architecture.md)                                    | High-level Mermaid diagrams                                                                                                   | Quick visual reference                         |
| [Runbook](RUNBOOK.md)                                              | On-call procedures, commands, SLA targets                                                                                     | Production operations                          |

---

## Role-Based Reading Paths

### "I'm new — what should I read first?"

1. [Part 1 §1–3](GUIDE_PART1_Foundations.md#1-what-is-this-project) — What the project does and why
2. [Part 1 §6](GUIDE_PART1_Foundations.md#6-environment-setup) — Set up your local environment
3. [Part 1 §8](GUIDE_PART1_Foundations.md#8-hydra-configuration-system) — Understand config overrides
4. Run: `python scripts/train.py common.dry_run=true` — Validate setup

### "I'm preparing for an interview about this repo"

- [Part 4 §25](GUIDE_PART4_Operations.md#25-interview-qa) — Full Q&A session
- [Part 3 §13](GUIDE_PART3_ModelsTrainingServing.md#13-stage-4--training-pipeline) — Training features (AMP, DDP, checkpoint)
- [Part 1 §3](GUIDE_PART1_Foundations.md#3-how-the-pipeline-fits-together) — End-to-end architecture diagram

### "I need to modify the data pipeline"

- [Part 2 §9](GUIDE_PART2_DataPipeline.md#9-stage-1--data-ingestion) — Ingest from a new source
- [Part 2 §10](GUIDE_PART2_DataPipeline.md#10-stage-2--preprocessing-with-ray) — Change preprocessing logic
- [Part 2 §11](GUIDE_PART2_DataPipeline.md#11-stage-3--feature-engineering--dataloaders) — Modify dataset/transforms

### "I need to tune training performance"

- [Part 3 §13.4](GUIDE_PART3_ModelsTrainingServing.md#134-automatic-mixed-precision-amp) — Enable AMP
- [Part 3 §13.3](GUIDE_PART3_ModelsTrainingServing.md#133-learning-rate-schedulers) — Choose LR scheduler
- [Part 3 §13.8](GUIDE_PART3_ModelsTrainingServing.md#138-ray-train-distributed-_run_distributed) — Scale to multiple GPUs
- [Part 1 §8.4](GUIDE_PART1_Foundations.md#84-cli-override-examples) — CLI override examples

### "I need to deploy / serve the model"

- [Part 3 §14](GUIDE_PART3_ModelsTrainingServing.md#14-stage-5--model-export--registry) — Export formats + registry
- [Part 3 §15](GUIDE_PART3_ModelsTrainingServing.md#15-fastapi-inference-server) — FastAPI serve endpoint
- [Part 4 §17](GUIDE_PART4_Operations.md#17-docker--containerisation) — Docker + Compose
- [Part 4 §22.7](GUIDE_PART4_Operations.md#227-start-the-inference-server) — Start server commands

### "I'm debugging a failure"

- [Part 4 §23](GUIDE_PART4_Operations.md#23-troubleshooting-guide) — Error table + Azure connectivity
- [Part 2 §10.5](GUIDE_PART2_DataPipeline.md#105-error-threshold-check) — Preprocessing error threshold
- [Part 2 §11.6](GUIDE_PART2_DataPipeline.md#116-common-issues--fixes) — DataLoader issues

### "I need to set up CI/CD or run in Azure"

- [Part 4 §18](GUIDE_PART4_Operations.md#18-cicd-with-github-actions) — GitHub Actions workflows
- [Part 4 §19](GUIDE_PART4_Operations.md#19-azure-cloud-integration) — AML job submission + Key Vault

---

## Key Configuration Reference

All parameters are set in `configs/defaults.yaml` and overridable via CLI `key=value`.

### Top 10 Most-Used Overrides

```bash
# Fast dev iteration
python scripts/train.py training.epochs=2 training.batch_size=4 data_ingestion.max_samples=20

# GPU + AMP
python scripts/train.py common.device=cuda training.use_amp=true

# LR schedule
python scripts/train.py training.lr_scheduler=cosine training.epochs=100

# Resume training
python scripts/train.py training.resume_from_checkpoint=outputs/checkpoints/best_model.pth

# Streaming large datasets
python scripts/train.py feature_eng.streaming=true common.num_workers=0

# Ray Data preprocessing
python scripts/train.py pre_processing.use_ray_data=true

# Azure source
python scripts/train.py data_ingestion.source=azure_blob

# Distributed training
python scripts/train.py training.use_ray_train=true training.num_ray_workers=2 common.device=cuda

# ONNX export
python scripts/train.py post_processing.export_format=onnx

# Dry run (validate config only)
python scripts/train.py common.dry_run=true
```

---

## Codebase Map

```
scripts/train.py          ← pipeline entry-point (Hydra @main)
scripts/serve.py          ← FastAPI inference server
│
src/data_ingestion/
  blob_reader.py          ← Stage 1: ingest from local/azure
src/pre_processing/
  ray_preprocessor.py     ← Stage 2: resize/convert with Ray
src/feature_eng/
  fusion.py               ← Stage 3: Dataset + DataLoaders
src/models/
  biometric_model.py      ← IrisCNN + FingerprintNet + BiometricFusionModel
src/training/
  trainer.py              ← Stage 4: train loop (AMP, DDP, scheduling)
src/post_processing/
  exporter.py             ← Stage 5: TorchScript/ONNX + registry
src/utils/
  logger.py               ← Rich + file logger
  keyvault_client.py      ← Azure Key Vault secret resolution
  ray_cluster.py          ← Ray init (local/azure/kuberay) + shutdown_ray
  hydra_config.py         ← OmegaConf resolver registration
│
configs/
  defaults.yaml           ← Root config (all defaults)
  training/default.yaml
  data_ingestion/default.yaml
  pre_processing/default.yaml
  feature_eng/default.yaml
  post_processing/default.yaml
  ray_cluster/local.yaml
  ray_cluster/azure.yaml
│
tests/
  conftest.py             ← Shared fixtures (sample_batch, default_cfg)
  test_model.py           ← Shape + NaN + parametrize tests
  test_data_ingestion.py
  test_preprocessing.py
│
.github/workflows/
  ci.yml                  ← ruff + pytest (on push/PR)
  cd.yml                  ← docker build+push (on version tag)
│
Dockerfile                ← Multi-stage: builder + slim runtime
docker-compose.yml        ← train + serve + mlflow services
infra/azure/
  aml_ray_job.yaml        ← Azure ML distributed job
```

---

## Technology Stack Summary

| Technology     | Version | Role                           |
| -------------- | ------- | ------------------------------ |
| Python         | 3.11    | Primary language               |
| PyTorch        | ≥ 2.0   | Model, training, export        |
| torchvision    | ≥ 0.15  | MobileNetV2 backbone           |
| Ray            | ≥ 2.10  | Parallel preprocessing + DDP   |
| Hydra          | ≥ 1.3   | Configuration management       |
| MLflow         | ≥ 2.9   | Experiment tracking + registry |
| FastAPI        | ≥ 0.104 | Inference REST API             |
| tenacity       | any     | Retry with backoff             |
| PyArrow        | ≥ 14    | Parquet manifest I/O           |
| Azure SDK      | various | Blob, ADLS, Key Vault, AML     |
| Docker         | 20+     | Containerisation               |
| GitHub Actions | —       | CI + CD automation             |
| ruff           | any     | Lint + format                  |
| pytest         | ≥ 7.4   | Test runner + coverage         |

---

_Generated from codebase at current HEAD. Update this index when new stages or major components are added._
