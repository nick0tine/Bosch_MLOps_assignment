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
    run_id: str = ""  # MLflow run-id; empty when tracking is disabled


class BiometricTrainer:
    """Minimal trainer scaffold used by scripts/train.py orchestration."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._last_model = None  # populated after run(); used by post-processing

    def run(self) -> TrainResult:
        """Full reproducible training loop with perf metrics, checkpointing, MLflow."""
        # Config
        epochs = int(getattr(self.cfg.training, "epochs", 50))
        lr = float(getattr(self.cfg.training, "lr", 0.001))
        batch_size = int(getattr(self.cfg.training, "batch_size", 32))
        num_workers = int(getattr(self.cfg.common, "num_workers", 8))
        device = getattr(self.cfg.common, "device", "cuda" if torch.cuda.is_available() else "cpu")
        manifest_path = Path(getattr(self.cfg.pre_processing, "output_dir", "data/processed")) / "processed_manifest.parquet"
        num_classes = int(getattr(self.cfg.training, "num_classes", 2))
        checkpoint_dir = Path("outputs/checkpoints")

        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        log = logging.getLogger(__name__)
        
        # Data (multimodal fusion)
        log.info(f"Loading data from {manifest_path}")
        dataloaders = create_dataloaders(
            str(manifest_path),
            batch_size=batch_size,
            num_workers=num_workers,
        )
        
        # Model/Optimizer/Loss
        model = build_model(num_classes=num_classes).to(device)
        self._last_model = model  # expose for post-processing stage
        optimizer = optim.AdamW(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        # Reproducibility (already in train.py, reinforce)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        
        # MLflow
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("biometric_training")
        with mlflow.start_run() as active_run:
            mlflow.log_params({
                "epochs": epochs,
                "lr": lr,
                "batch_size": batch_size,
                "num_workers": num_workers,
                "device": device,
                "dataset_size": len(dataloaders["train"].dataset),
            })
            
            best_val_acc = 0.0
            train_losses, val_losses = [], []
            train_accs, val_accs = [], []
            
            # Training Loop + Perf Timing
            total_start = time.perf_counter()
            for epoch in range(epochs):
                epoch_start = time.perf_counter()
                
                # Train
                model.train()
                train_loss, train_preds, train_targs = 0.0, [], []
                for batch_idx, batch in enumerate(dataloaders["train"]):
                    batch_start = time.perf_counter()
                    
                    iris = batch["iris_img"].to(device)
                    fp = batch["fingerprint_img"].to(device)
                    labels = batch["label"].to(device)
                    
                    optimizer.zero_grad()
                    outputs = model(iris, fp)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    
                    train_loss += loss.item()
                    train_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                    train_targs.extend(labels.cpu().numpy())
                    
                    batch_time = time.perf_counter() - batch_start
                    throughput = len(labels) / batch_time  # samples/sec
                    
                    if batch_idx % 10 == 0:
                        log.info(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}, Loss: {loss.item():.4f}, Throughput: {throughput:.2f} img/s")
                
                train_acc = accuracy_score(train_targs, train_preds)
                train_losses.append(train_loss / len(dataloaders["train"]))
                train_accs.append(train_acc)
                
                # Val
                model.eval()
                val_loss, val_preds, val_targs = 0.0, [], []
                with torch.no_grad():
                    for batch in dataloaders["val"]:
                        iris = batch["iris_img"].to(device)
                        fp = batch["fingerprint_img"].to(device)
                        labels = batch["label"].to(device)
                        
                        outputs = model(iris, fp)
                        loss = criterion(outputs, labels)
                        
                        val_loss += loss.item()
                        val_preds.extend(torch.argmax(outputs, dim=1).cpu().numpy())
                        val_targs.extend(labels.cpu().numpy())
                
                val_acc = accuracy_score(val_targs, val_preds)
                val_losses.append(val_loss / len(dataloaders["val"]))
                val_accs.append(val_acc)
                
                epoch_time = time.perf_counter() - epoch_start
                log.info(f"Epoch {epoch+1}/{epochs}: Train Loss: {train_loss/len(dataloaders['train']):.4f}, Acc: {train_acc:.4f} | Val Loss: {val_loss/len(dataloaders['val']):.4f}, Acc: {val_acc:.4f} | Epoch Time: {epoch_time:.2f}s")
                
                # Log metrics
                mlflow.log_metric(f"train_loss_epoch_{epoch+1}", train_loss/len(dataloaders['train']))
                mlflow.log_metric(f"val_loss_epoch_{epoch+1}", val_loss/len(dataloaders['val']))
                mlflow.log_metric(f"train_acc_epoch_{epoch+1}", train_acc)
                mlflow.log_metric(f"val_acc_epoch_{epoch+1}", val_acc)
                
                # Checkpoint best
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    ckpt_path = checkpoint_dir / f"best_model_epoch_{epoch+1}.pth"
                    torch.save(model.state_dict(), ckpt_path)
                    mlflow.pytorch.log_model(model, "best_model")
            
            total_time = time.perf_counter() - total_start
            overall_throughput = (len(dataloaders["train"].dataset) * epochs) / total_time
            
            # Final log
            mlflow.log_metric("overall_throughput_samples_sec", overall_throughput)
            
            log.info(f"Training complete. Best Val Acc: {best_val_acc:.4f}, Overall Throughput: {overall_throughput:.2f} samples/s")
            run_id = active_run.info.run_id
        
        return TrainResult(
            status="success",
            epochs=epochs,
            run_id=run_id,
            metrics={
                "best_val_acc": best_val_acc,
                "overall_throughput": overall_throughput,
                "avg_train_loss": np.mean(train_losses),
                "avg_val_loss": np.mean(val_losses),
            },
        )
