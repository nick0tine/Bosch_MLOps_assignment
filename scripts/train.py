#!/usr/bin/env python
"""
Main training entrypoint — Hydra-config driven E2E MLOps pipeline.

Pipeline stages:
    1. Data Ingestion   — discover & pair samples (local or Azure Blob/ADLS)
    2. Pre-processing   — parallel image transforms via Ray (per-task or map_batches)
    3. Feature Eng.     — build train/val DataLoaders from processed manifest
    4. Training         — single-device or Ray Train DDP, with AMP & LR scheduling
    5. Post-processing  — export (TorchScript / ONNX) + model registry push

Usage:
    python scripts/train.py                               # all defaults (local CPU)
    python scripts/train.py training.epochs=10            # override single param
    python scripts/train.py common.device=cuda training.use_amp=true
    python scripts/train.py ray_cluster=azure data_ingestion.source=azure_blob
    python scripts/train.py common.dry_run=true           # validate config only
    python scripts/train.py --cfg job                     # print resolved config

Error handling:
    Each stage is wrapped in a try/except.  Transient errors are retried up to
    cfg.retry.attempts times.  A fatal error in any stage stops the pipeline and
    prints a clear diagnostic message.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from rich.console import Console
from rich.table import Table
from src.data_ingestion.blob_reader import ingest_data
from src.pre_processing.ray_preprocessor import preprocess_pipeline
from src.training.trainer import BiometricTrainer
from src.utils.logger import setup_hydra_logging
from src.utils.ray_cluster import init_ray, shutdown_ray

console = Console()


# ---------------------------------------------------------------------------
# Stage runner with retry
# ---------------------------------------------------------------------------

def _run_stage(name: str, fn, attempts: int, wait_s: float, *args, **kwargs):
    """Execute fn with up to `attempts` retries, logging each failure."""
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < attempts:
                sleep_s = min(wait_s * (2 ** (attempt - 1)), 30)
                console.print(
                    f"[yellow]Stage '{name}' attempt {attempt}/{attempts} failed: "
                    f"{exc}. Retrying in {sleep_s:.0f}s…[/yellow]"
                )
                time.sleep(sleep_s)
            else:
                console.print(
                    f"[bold red]Stage '{name}' failed after {attempts} attempt(s): {exc}[/bold red]"
                )
    raise RuntimeError(f"Stage '{name}' could not complete.") from last_exc


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

@hydra.main(version_base=None, config_path="../configs", config_name="defaults")
def main(cfg: DictConfig) -> None:
    log = setup_hydra_logging()

    # Reproducibility
    seed = int(getattr(cfg.common, "seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    console.rule("[bold blue]Biometric MLOps Pipeline[/bold blue]")
    console.print(OmegaConf.to_yaml(cfg), width=120)

    # Dry-run: validate config and exit
    if getattr(cfg.common, "dry_run", False):
        console.print(
            "\n[bold yellow]Dry-run complete — config validated, pipeline not executed.[/bold yellow]"
        )
        return

    # Retry config (root-level)
    retry_cfg = getattr(cfg, "retry", None)
    r_attempts: int = int(getattr(retry_cfg, "attempts", 3)) if retry_cfg else 3
    r_wait: float = float(getattr(retry_cfg, "wait_seconds", 2)) if retry_cfg else 2.0

    pipeline_start = time.time()
    stage_timings: dict = {}
    stage_results: dict = {}

    # ── Ray initialisation ─────────────────────────────────────────────────
    try:
        init_ray(cfg.ray_cluster)
    except Exception as exc:
        console.print(f"[yellow]Ray init failed: {exc}. Continuing without Ray.[/yellow]")

    # ── Stage 1: Data Ingestion ────────────────────────────────────────────
    console.rule("Stage 1 · Data Ingestion")
    t = time.time()
    ingested = _run_stage(
        "data_ingestion", ingest_data, r_attempts, r_wait,
        cfg.data_ingestion, retry_cfg,
    )
    stage_timings["ingestion"] = round(time.time() - t, 2)
    stage_results["ingestion"] = {"samples": len(ingested)}
    log.info("Stage 1 done — %d samples (%.1fs)", len(ingested), stage_timings["ingestion"])

    if not ingested:
        console.print(
            "[bold yellow]Warning: 0 samples ingested. "
            "Check data_ingestion.local_path or Azure config.[/bold yellow]"
        )

    # ── Stage 2: Pre-processing ────────────────────────────────────────────
    console.rule("Stage 2 · Pre-processing")
    t = time.time()
    processed_meta = _run_stage(
        "pre_processing", preprocess_pipeline, r_attempts, r_wait,
        ingested,
        str(getattr(cfg.pre_processing, "output_dir", "data/processed")),
        True,                         # use_ray
        tuple(getattr(cfg.pre_processing, "image_size", [224, 224])),
        cfg.pre_processing,           # cfg — takes precedence over positional args
    )
    stage_timings["preprocessing"] = round(time.time() - t, 2)
    stage_results["preprocessing"] = processed_meta
    log.info(
        "Stage 2 done — %d samples, %d errors (%.1fs)",
        processed_meta["num_samples"], processed_meta.get("num_errors", 0),
        stage_timings["preprocessing"],
    )

    # ── Stage 3: Feature Engineering ──────────────────────────────────────
    console.rule("Stage 3 · Feature Engineering")
    t = time.time()
    manifest_path = Path(getattr(cfg.pre_processing, "output_dir", "data/processed")) / "processed_manifest.parquet"

    def _build_dataloaders():
        from src.feature_eng.fusion import create_dataloaders
        streaming = bool(getattr(getattr(cfg, "feature_eng", {}), "streaming", False))
        return create_dataloaders(
            str(manifest_path),
            batch_size=int(getattr(cfg.training, "batch_size", 32)),
            num_workers=int(getattr(cfg.common, "num_workers", 4)),
            streaming=streaming,
        )

    dataloaders = _run_stage("feature_engineering", _build_dataloaders, r_attempts, r_wait)
    stage_timings["feature_eng"] = round(time.time() - t, 2)
    stage_results["feature_eng"] = {
        "train_batches": len(dataloaders["train"]) if hasattr(dataloaders["train"], "__len__") else "streaming",
        "streaming": bool(getattr(getattr(cfg, "feature_eng", {}), "streaming", False)),
    }
    log.info("Stage 3 done (%.1fs)", stage_timings["feature_eng"])

    # ── Stage 4: Training ─────────────────────────────────────────────────
    console.rule("Stage 4 · Model Training")
    t = time.time()
    trainer = BiometricTrainer(cfg)
    train_result = _run_stage("training", trainer.run, r_attempts, r_wait)
    stage_timings["training"] = round(time.time() - t, 2)
    stage_results["training"] = train_result.__dict__
    log.info(
        "Stage 4 done — best_val_acc=%.4f  run_id=%s (%.1fs)",
        train_result.metrics.get("best_val_acc", 0),
        train_result.run_id,
        stage_timings["training"],
    )

    # ── Stage 5: Post-processing / Registry ───────────────────────────────
    console.rule("Stage 5 · Export & Registry")
    t = time.time()

    def _export():
        from src.post_processing.exporter import export_and_register
        return export_and_register(
            model=trainer._last_model,
            cfg=cfg,
            run_id=train_result.run_id,
            model_name=str(getattr(cfg.training, "model_name", "BiometricFusionModel")),
        )

    if trainer._last_model is not None:
        post_summary = _run_stage("post_processing", _export, r_attempts, r_wait)
    else:
        post_summary = {"skipped": "no model in memory (distributed training)"}
    stage_timings["post_processing"] = round(time.time() - t, 2)
    stage_results["post_processing"] = post_summary
    log.info("Stage 5 done (%.1fs)", stage_timings["post_processing"])

    # ── Pipeline summary ──────────────────────────────────────────────────
    total = round(time.time() - pipeline_start, 2)
    console.rule("[bold green]Pipeline Complete[/bold green]")

    tbl = Table(title=f"Pipeline Summary  (total {total}s)", show_header=True)
    tbl.add_column("Stage")
    tbl.add_column("Time (s)", justify="right")
    tbl.add_column("Key Result")
    for stage, secs in stage_timings.items():
        res = stage_results.get(stage, {})
        summary_str = ", ".join(f"{k}={v}" for k, v in res.items() if not isinstance(v, dict))
        tbl.add_row(stage, str(secs), summary_str[:80])
    console.print(tbl)

    # Tear down Ray
    shutdown_ray()


if __name__ == "__main__":
    main()
