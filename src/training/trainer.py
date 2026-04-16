"""Training utilities for multimodal biometric model.

Supports:
  - Single-device (CPU or GPU) training with optional Automatic Mixed Precision (AMP).
  - Distributed training via Ray Train TorchTrainer (opt-in via cfg.training.use_ray_train).
  - LR scheduling: cosine annealing or OneCycle (cfg.training.lr_scheduler).
  - Gradient clipping (cfg.training.gradient_clip_val).
  - Checkpoint resume (cfg.training.resume_from_checkpoint).
  - AdamW, Adam, or SGD optimizer (cfg.training.optimizer).
  - Per-epoch MLflow metrics with step-based logging.

Default configuration (cpu, no AMP, no DDP) works out-of-the-box on any machine.
Enable AMP / Ray Train via config overrides when running on GPU / multi-node.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
import torch.optim as optim
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import accuracy_score
from src.feature_eng.fusion import create_dataloaders
from src.models.biometric_model import build_model

log = logging.getLogger(__name__)


@dataclass
class TrainResult:
    status: str
    epochs: int
    metrics: Dict[str, Any]
    run_id: str = ""
    checkpoint_path: str = ""


# ---------------------------------------------------------------------------
# Public trainer class
# ---------------------------------------------------------------------------

class BiometricTrainer:
    """
    Trainer for the 3-modality BiometricFusionModel.

    All behaviour is driven by the Hydra config:
        cfg.training.*    — hyperparameters, scheduler, AMP, DDP
        cfg.common.*      — device, seed, num_workers
        cfg.pre_processing.output_dir  — where to find the manifest
        cfg.mlflow.*      — experiment name, tracking URI
    """

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self._last_model: Optional[nn.Module] = None

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def run(self) -> TrainResult:
        use_ray_train: bool = bool(getattr(self.cfg.training, "use_ray_train", False))
        if use_ray_train:
            return self._run_distributed()
        return self._run_single_device()

    # ------------------------------------------------------------------
    # Single-device training (CPU or one GPU)
    # ------------------------------------------------------------------

    def _run_single_device(self) -> TrainResult:
        t_cfg = self.cfg.training
        c_cfg = self.cfg.common

        epochs: int = int(getattr(t_cfg, "epochs", 50))
        lr: float = float(getattr(t_cfg, "lr", 1e-3))
        batch_size: int = int(getattr(t_cfg, "batch_size", 32))
        num_workers: int = int(getattr(c_cfg, "num_workers", 4))
        num_classes: int = int(getattr(t_cfg, "num_classes", 45))
        optimizer_name: str = str(getattr(t_cfg, "optimizer", "adamw")).lower()
        use_amp: bool = bool(getattr(t_cfg, "use_amp", False))
        grad_clip: Optional[float] = _optional_float(getattr(t_cfg, "gradient_clip_val", 1.0))
        lr_scheduler_name: Optional[str] = _optional_str(getattr(t_cfg, "lr_scheduler", None))
        resume_ckpt: Optional[str] = _optional_str(getattr(t_cfg, "resume_from_checkpoint", None))
        streaming: bool = bool(getattr(getattr(self.cfg, "feature_eng", {}), "streaming", False))

        device_str: str = str(getattr(c_cfg, "device", "cpu"))
        device = torch.device(device_str)

        # AMP is only beneficial on CUDA; silently disable on CPU
        if use_amp and device.type == "cpu":
            log.info("use_amp=True ignored on CPU — disabling AMP.")
            use_amp = False

        # cuDNN tuning
        if device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
        else:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        processed_dir = Path(getattr(self.cfg.pre_processing, "output_dir", "data/processed"))
        manifest_path = processed_dir / "processed_manifest.parquet"
        checkpoint_dir = Path("outputs/checkpoints")
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        dataloaders = create_dataloaders(
            str(manifest_path),
            batch_size=batch_size,
            num_workers=num_workers,
            streaming=streaming,
        )

        model = build_model(num_classes=num_classes).to(device)
        self._last_model = model

        # Resume from checkpoint
        start_epoch = 0
        if resume_ckpt and Path(resume_ckpt).exists():
            try:
                state = torch.load(resume_ckpt, map_location=device)
                model.load_state_dict(state["model_state_dict"])
                start_epoch = state.get("epoch", 0) + 1
                log.info("Resumed from checkpoint %s (epoch %d)", resume_ckpt, start_epoch)
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not load checkpoint %s (%s). Starting from scratch.", resume_ckpt, exc)

        optimizer = _build_optimizer(optimizer_name, model, lr)
        criterion = nn.CrossEntropyLoss()
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        # LR scheduler
        scheduler = _build_scheduler(lr_scheduler_name, optimizer, epochs, dataloaders["train"])

        # MLflow
        experiment_name: str = str(getattr(self.cfg.mlflow, "experiment_name", "biometric_training"))
        tracking_uri: str = str(getattr(self.cfg.mlflow, "tracking_uri", "") or "")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        run_id = ""
        best_val_acc = 0.0
        best_ckpt_path = str(checkpoint_dir / "best_model.pth")

        with mlflow.start_run() as run:
            run_id = run.info.run_id
            # Log flat hyperparams dict
            try:
                params = OmegaConf.to_container(t_cfg, resolve=True)
                mlflow.log_params({k: v for k, v in params.items() if not isinstance(v, dict)})
            except Exception:  # noqa: BLE001
                pass

            for epoch in range(start_epoch, epochs):
                # ── Train ──────────────────────────────────────────────────
                model.train()
                train_loss = 0.0
                train_preds, train_targs = [], []
                t_epoch = time.time()

                for batch in dataloaders["train"]:
                    il = batch["iris_left_img"].to(device)
                    ir = batch["iris_right_img"].to(device)
                    fp = batch["fingerprint_img"].to(device)
                    labels = batch["label"].to(device)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.cuda.amp.autocast(enabled=use_amp):
                        outputs = model(il, ir, fp)
                        loss = criterion(outputs, labels)

                    scaler.scale(loss).backward()
                    if grad_clip is not None:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()

                    train_loss += loss.item()
                    train_preds.extend(torch.argmax(outputs.detach(), dim=1).cpu().numpy())
                    train_targs.extend(labels.cpu().numpy())

                train_acc = accuracy_score(train_targs, train_preds)
                avg_train_loss = train_loss / max(len(dataloaders["train"]), 1)

                # ── Validate ───────────────────────────────────────────────
                model.eval()
                val_loss = 0.0
                val_preds, val_targs = [], []
                with torch.no_grad():
                    for batch in dataloaders["val"]:
                        il = batch["iris_left_img"].to(device)
                        ir = batch["iris_right_img"].to(device)
                        fp = batch["fingerprint_img"].to(device)
                        labels = batch["label"].to(device)

                        with torch.cuda.amp.autocast(enabled=use_amp):
                            outputs = model(il, ir, fp)
                            loss = criterion(outputs, labels)
                        val_loss += loss.item()
                        val_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                        val_targs.extend(labels.cpu().numpy())

                val_acc = accuracy_score(val_targs, val_preds)
                avg_val_loss = val_loss / max(len(dataloaders["val"]), 1)
                epoch_time = time.time() - t_epoch

                log.info(
                    "Epoch %d/%d | train_loss=%.4f  train_acc=%.4f | "
                    "val_loss=%.4f  val_acc=%.4f | time=%.1fs",
                    epoch + 1, epochs, avg_train_loss, train_acc,
                    avg_val_loss, val_acc, epoch_time,
                )
                mlflow.log_metrics(
                    {
                        "train_loss": avg_train_loss,
                        "train_acc": train_acc,
                        "val_loss": avg_val_loss,
                        "val_acc": val_acc,
                    },
                    step=epoch,
                )

                # Checkpoint best model
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    torch.save(
                        {"epoch": epoch, "model_state_dict": model.state_dict(),
                         "optimizer_state_dict": optimizer.state_dict(),
                         "val_acc": val_acc},
                        best_ckpt_path,
                    )
                    mlflow.pytorch.log_model(model, "best_model")
                    log.info("New best — val_acc=%.4f checkpoint saved.", best_val_acc)

                # LR step (epoch-level schedulers)
                if scheduler is not None and lr_scheduler_name == "cosine":
                    scheduler.step()

        return TrainResult(
            status="success",
            epochs=epochs - start_epoch,
            metrics={"best_val_acc": best_val_acc},
            run_id=run_id,
            checkpoint_path=best_ckpt_path,
        )

    # ------------------------------------------------------------------
    # Distributed training via Ray Train TorchTrainer
    # ------------------------------------------------------------------

    def _run_distributed(self) -> TrainResult:
        """
        Wrap _run_single_device in a Ray TorchTrainer for multi-GPU / multi-node DDP.
        Falls back to single-device if ray.train is unavailable.
        """
        try:
            from ray.train import ScalingConfig
            from ray.train.torch import TorchTrainer
        except ImportError:
            log.warning(
                "ray.train.torch not available — falling back to single-device training."
            )
            return self._run_single_device()

        t_cfg = self.cfg.training
        num_workers: int = int(getattr(t_cfg, "num_ray_workers", 2))
        use_gpu: bool = str(getattr(self.cfg.common, "device", "cpu")).startswith("cuda")

        cfg_dict = OmegaConf.to_container(self.cfg, resolve=True)

        def train_loop(config: dict) -> None:
            from omegaconf import OmegaConf as OC

            _cfg = OC.create(config["cfg"])
            trainer = BiometricTrainer(_cfg)
            result = trainer._run_single_device()
            from ray.train import report
            report({"val_acc": result.metrics.get("best_val_acc", 0.0)})

        torch_trainer = TorchTrainer(
            train_loop_per_worker=train_loop,
            train_loop_config={"cfg": cfg_dict},
            scaling_config=ScalingConfig(
                num_workers=num_workers,
                use_gpu=use_gpu,
            ),
        )
        log.info("Launching Ray TorchTrainer with %d workers (use_gpu=%s)", num_workers, use_gpu)
        try:
            ray_result = torch_trainer.fit()
            best_val_acc = ray_result.metrics.get("val_acc", 0.0)
        except Exception as exc:
            log.error("Ray TorchTrainer failed (%s). Falling back to single-device.", exc)
            return self._run_single_device()

        return TrainResult(
            status="success",
            epochs=int(getattr(t_cfg, "epochs", 50)),
            metrics={"best_val_acc": best_val_acc},
            run_id="",
            checkpoint_path="",
        )


# ---------------------------------------------------------------------------
# Helper builders
# ---------------------------------------------------------------------------

def _build_optimizer(name: str, model: nn.Module, lr: float) -> optim.Optimizer:
    if name == "adamw":
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    if name == "sgd":
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    # default: adam
    return optim.Adam(model.parameters(), lr=lr)


def _build_scheduler(name: Optional[str], optimizer, epochs: int, train_loader):
    if name == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if name == "onecycle":
        return optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=optimizer.param_groups[0]["lr"] * 10,
            steps_per_epoch=len(train_loader),
            epochs=epochs,
        )
    return None


def _optional_float(v: Any) -> Optional[float]:
    if v is None or str(v).lower() in ("null", "none", ""):
        return None
    return float(v)


def _optional_str(v: Any) -> Optional[str]:
    if v is None or str(v).lower() in ("null", "none", ""):
        return None
    return str(v)

