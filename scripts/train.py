#!/usr/bin/env python
"""
Main training entrypoint. Hydra-config driven E2E MLOps pipeline.
Usage: python scripts/train.py
Overrides: python scripts/train.py training.epochs=10
Dry-run:   python scripts/train.py common.dry_run=true
"""

from __future__ import annotations

import time
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from rich.console import Console

from src.data_ingestion.blob_reader import ingest_data
from src.pre_processing.ray_preprocessor import preprocess_pipeline
from src.training.trainer import BiometricTrainer
from src.utils.logger import setup_hydra_logging
from src.utils.ray_cluster import init_ray

console = Console()


@hydra.main(version_base=None, config_path="../configs", config_name="defaults")
def main(cfg: DictConfig) -> None:
    log = setup_hydra_logging()

    # Reproducibility
    seed = int(getattr(cfg.common, "seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    console.print("Starting pipeline with config:", style="bold blue")
    console.print(OmegaConf.to_yaml(cfg), width=100)

    # Dry-run: validate config and exit without executing the pipeline
    if getattr(cfg.common, "dry_run", False):
        console.print("Dry-run complete — config validated, pipeline not executed.", style="bold yellow")
        return

    # Initialise Ray cluster (local, remote, azure_ml, or kuberay)
    init_ray(cfg.ray_cluster)

    # Stage 1: Data Ingestion
    log.info("Stage 1: Data Ingestion")
    ingested = ingest_data(cfg.data_ingestion)

    # Stage 2: Preprocessing (parallel Ray/local)
    log.info("Stage 2: Parallel Preprocessing")
    output_dir = getattr(cfg.pre_processing, "output_dir", "data/processed")
    img_size = getattr(cfg.pre_processing, "image_size", [224, 224])
    processed_meta = preprocess_pipeline(
        records=ingested,
        output_dir=output_dir,
        use_ray=True,
        img_size=tuple(img_size),
    )

    # Stage 3: Feature Engineering (multimodal fusion Dataset)
    fe_start = time.time()
    log.info("Stage 3: Feature Engineering")
    from src.feature_eng.fusion import create_dataloaders
    manifest_path = Path(output_dir) / "processed_manifest.parquet"
    dataloaders = create_dataloaders(str(manifest_path))
    feature_summary = {
        "enabled": True,
        "strategy": "torch.Dataset + fusion",
        "dataset_size": len(dataloaders["train"].dataset),
        "dataloader_workers": dataloaders["train"].num_workers,
        "stage_time_sec": time.time() - fe_start,
    }

    # Stage 4: Training
    log.info("Stage 4: Model Training")
    trainer = BiometricTrainer(cfg)
    train_result = trainer.run()

    # Stage 5: Post-processing — export + registry
    log.info("Stage 5: Post-processing / Registry")
    from src.post_processing.exporter import export_and_register
    post_summary = export_and_register(
        model=trainer._last_model,
        cfg=cfg,
        run_id=train_result.run_id,
        model_name=getattr(cfg.training, "model_name", "BiometricFusionModel"),
    )

    console.print("Pipeline complete!", style="bold green")
    console.print(
        {
            "ingested_samples": len(ingested),
            "processed": processed_meta,
            "training": train_result.__dict__,
            "features": feature_summary,
            "post_processing": post_summary,
        }
    )


if __name__ == "__main__":
    main()
