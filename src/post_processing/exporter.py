"""
Post-processing: model export (TorchScript / ONNX) + MLflow registry + staging.

Registry routing is driven by cfg.training.model_registry:
    local     — save artifact to outputs/exports/, no registry push
    mlflow    — register in MLflow Model Registry and transition to Staging
    azure_ml  — register in Azure ML Model Registry

Required environment variables for azure_ml mode:
    AZURE_SUBSCRIPTION_ID
    AZURE_RESOURCE_GROUP
    AZURE_ML_WORKSPACE

Retry policy:
    MLflow and Azure ML registry calls are wrapped with retry logic (using
    tenacity when available, otherwise a simple inline loop).  The number of
    attempts is read from cfg.retry if present; defaults to 3.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from omegaconf import DictConfig
from src.models.biometric_model import BiometricFusionModel

log = logging.getLogger(__name__)

_DUMMY_IMG_SIZE = 224

try:
    from tenacity import (before_sleep_log, retry, retry_if_exception_type,
                          stop_after_attempt, wait_exponential)

    HAS_TENACITY = True
except ImportError:
    HAS_TENACITY = False


# ---------------------------------------------------------------------------
# Retry helper
# ---------------------------------------------------------------------------

def _with_retry(fn, attempts: int, wait_s: float, *args, **kwargs):
    """Call fn with simple exponential-backoff retry."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < attempts:
                sleep_s = min(wait_s * (2 ** (attempt - 1)), 30)
                log.warning(
                    "Registry call failed (attempt %d/%d): %s. Retrying in %.1fs…",
                    attempt, attempts, exc, sleep_s,
                )
                time.sleep(sleep_s)
    raise RuntimeError(f"Registry operation failed after {attempts} attempts") from last_exc


# ---------------------------------------------------------------------------
# Public entry-point
# ---------------------------------------------------------------------------

def export_and_register(
    model: BiometricFusionModel,
    cfg: DictConfig,
    run_id: str,
    model_name: str = "BiometricFusionModel",
) -> Dict[str, Any]:
    """
    Export the trained model and push it to the configured registry.

    Args:
        model:      Trained BiometricFusionModel instance.
        cfg:        Full Hydra config (needs cfg.training and cfg.post_processing).
        run_id:     Active MLflow run-id used to locate the logged model artifact.
        model_name: Registry model name (used for MLflow / Azure ML).

    Returns:
        Summary dict with keys: registry, artifact_path, export_format,
        and optionally model_name / version.
    """
    export_dir = Path("outputs/exports")
    export_dir.mkdir(parents=True, exist_ok=True)

    registry: str = str(getattr(cfg.training, "model_registry", "local"))
    export_format: str = str(getattr(cfg.post_processing, "export_format", "torchscript"))

    # Retry config (root-level retry node)
    retry_cfg = getattr(cfg, "retry", None)
    attempts: int = int(getattr(retry_cfg, "attempts", 3)) if retry_cfg else 3
    wait_s: float = float(getattr(retry_cfg, "wait_seconds", 2)) if retry_cfg else 2.0

    # 1. Serialise the model
    artifact_path = _export_model(model, export_dir, export_format)

    # 2. Push to the chosen registry
    if registry == "mlflow":
        version = _with_retry(_register_mlflow, attempts, wait_s, run_id, model_name)
        return {
            "registry": "mlflow",
            "model_name": model_name,
            "version": version,
            "artifact_path": str(artifact_path),
            "export_format": export_format,
        }

    if registry == "azure_ml":
        return _with_retry(
            _register_azure_ml, attempts, wait_s,
            artifact_path, model_name, export_format,
        )

    # Default: local
    log.info("Registry mode 'local' — artifact saved at %s", artifact_path)
    return {
        "registry": "local",
        "artifact_path": str(artifact_path),
        "export_format": export_format,
    }


# ---------------------------------------------------------------------------
# Export helpers
# ---------------------------------------------------------------------------

def _export_model(model: BiometricFusionModel, export_dir: Path, export_format: str) -> Path:
    model.eval()
    dummy_il = torch.randn(1, 1, 64, 64)   # IrisCNN: 1ch grayscale
    dummy_ir = torch.randn(1, 1, 64, 64)
    dummy_fp = torch.randn(1, 3, 224, 224)  # Fingerprint: RGB 224×224

    if export_format == "torchscript":
        try:
            with torch.no_grad():
                scripted = torch.jit.trace(model, (dummy_il, dummy_ir, dummy_fp))
            path = export_dir / "model.torchscript.pt"
            torch.jit.save(scripted, path)
            log.info("TorchScript model saved: %s", path)
            return path
        except Exception as exc:
            raise RuntimeError(f"TorchScript export failed: {exc}") from exc

    if export_format == "onnx":
        path = export_dir / "model.onnx"
        try:
            torch.onnx.export(
                model,
                (dummy_il, dummy_ir, dummy_fp),
                str(path),
                input_names=["iris_left_img", "iris_right_img", "fingerprint_img"],
                output_names=["logits"],
                dynamic_axes={
                    "iris_left_img": {0: "batch"},
                    "iris_right_img": {0: "batch"},
                    "fingerprint_img": {0: "batch"},
                },
                opset_version=17,
            )
            log.info("ONNX model saved: %s", path)
            return path
        except Exception as exc:
            raise RuntimeError(f"ONNX export failed: {exc}") from exc

    raise ValueError(f"Unsupported export_format: {export_format!r}. Choose 'torchscript' or 'onnx'.")


# ---------------------------------------------------------------------------
# Registry: MLflow
# ---------------------------------------------------------------------------

def _register_mlflow(run_id: str, model_name: str) -> str:
    """
    Register the best_model artifact logged during training in the MLflow Model
    Registry and transition that version to the *Staging* stage.
    """
    import mlflow
    from mlflow.tracking import MlflowClient

    if not run_id:
        log.warning("No MLflow run_id provided — skipping registry push.")
        return "unknown"

    model_uri = f"runs:/{run_id}/best_model"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)
    log.info("Registered model '%s' version %s from run %s", model_name, mv.version, run_id)

    client = MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=mv.version,
        stage="Staging",
        archive_existing_versions=False,
    )
    log.info("Model '%s' v%s → Staging", model_name, mv.version)
    return mv.version


# ---------------------------------------------------------------------------
# Registry: Azure ML
# ---------------------------------------------------------------------------

def _register_azure_ml(
    artifact_path: Path,
    model_name: str,
    export_format: str,
) -> Dict[str, Any]:
    """
    Register the exported artifact in the Azure ML Model Registry.

    Required env vars:
        AZURE_SUBSCRIPTION_ID, AZURE_RESOURCE_GROUP, AZURE_ML_WORKSPACE
    """
    try:
        from azure.ai.ml import MLClient
        from azure.ai.ml.constants import AssetTypes
        from azure.ai.ml.entities import Model
        from azure.identity import DefaultAzureCredential
    except ImportError as exc:
        log.warning("azure-ai-ml not installed (%s). Falling back to local storage.", exc)
        return {"registry": "local", "artifact_path": str(artifact_path)}

    subscription_id = os.getenv("AZURE_SUBSCRIPTION_ID")
    resource_group = os.getenv("AZURE_RESOURCE_GROUP")
    workspace_name = os.getenv("AZURE_ML_WORKSPACE")

    missing = [
        k for k, v in {
            "AZURE_SUBSCRIPTION_ID": subscription_id,
            "AZURE_RESOURCE_GROUP": resource_group,
            "AZURE_ML_WORKSPACE": workspace_name,
        }.items() if not v
    ]
    if missing:
        raise EnvironmentError(
            f"Missing required environment variables for azure_ml registry: {missing}"
        )

    ml_client = MLClient(
        credential=DefaultAzureCredential(),
        subscription_id=subscription_id,
        resource_group_name=resource_group,
        workspace_name=workspace_name,
    )

    model_entity = Model(
        path=str(artifact_path),
        name=model_name,
        description=f"Multimodal biometric fusion model exported as {export_format}",
        type=AssetTypes.CUSTOM_MODEL,
    )

    registered = ml_client.models.create_or_update(model_entity)
    log.info("Azure ML: registered model '%s' version %s", model_name, registered.version)

    return {
        "registry": "azure_ml",
        "model_name": model_name,
        "version": str(registered.version),
        "artifact_path": str(artifact_path),
        "export_format": export_format,
    }
