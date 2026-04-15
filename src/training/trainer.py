"""Training utilities for multimodal biometric model."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score

from src.feature_eng.fusion import create_dataloaders
from src.models.biometric_model import build_model


@dataclass
class TrainResult:
    status: str
    epochs: int
    metrics: Dict[str, Any]
    run_id: str = ""  # MLflow run-id


class BiometricTrainer:
    """Trainer for 3-modality model."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._last_model = None

    def run(self) -> TrainResult:
        epochs = int(getattr(self.cfg.training, "epochs", 50))
        lr = float(getattr(self.cfg.training, "lr", 1e-4))
        batch_size = int(getattr(self.cfg.training, "batch_size", 8))
        num_workers = int(getattr(self.cfg.common, "num_workers", 4))
        device = getattr(self.cfg.common, "device", "cuda" if torch.cuda.is_available() else "cpu")
        processed_dir = Path(getattr(self.cfg.pre_processing, "output_dir", "data/processed"))
        manifest_path = processed_dir / "processed_manifest.parquet"
        num_classes = 45  # 45 subjects
        checkpoint_dir = Path("outputs/checkpoints")

        checkpoint_dir.mkdir(parents=True, exist_ok=True)

        log = logging.getLogger(__name__)

        dataloaders = create_dataloaders(str(manifest_path), batch_size, num_workers)

        model = build_model(num_classes=num_classes).to(device)
        self._last_model = model
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        experiment_name = getattr(self.cfg.mlflow, "experiment_name", "Default")
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run():
            mlflow.log_params(vars(self.cfg.training) if hasattr(self.cfg, 'training') else {})

            best_val_acc = 0.0
            for epoch in range(epochs):
                model.train()
                train_loss = 0.0
                train_preds, train_targs = [], []

                for batch in dataloaders["train"]:
                    il = batch["iris_left_img"].to(device)
                    ir = batch["iris_right_img"].to(device)
                    fp = batch["fingerprint_img"].to(device)
                    labels = batch["label"].to(device)

                    optimizer.zero_grad()
                    outputs = model(il, ir, fp)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item()
                    train_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                    train_targs.extend(labels.cpu().numpy())

                train_acc = accuracy_score(train_targs, train_preds)

                # Val
                model.eval()
                val_loss = 0.0
                val_preds, val_targs = [], []
                with torch.no_grad():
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

                log.info(f"Epoch {epoch+1}: Train Acc {train_acc:.4f}, Val Acc {val_acc:.4f}")

                mlflow.log_metrics({
                    f"train_acc_{epoch}": train_acc,
                    f"val_acc_{epoch}": val_acc,
                })

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    torch.save(model.state_dict(), checkpoint_dir / f"best_model.pth")
                    mlflow.pytorch.log_model(model, "model")

            return TrainResult("success", epochs, {"best_val_acc": best_val_acc})

