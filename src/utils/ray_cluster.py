"""
Ray cluster initialisation — local, remote address, or Azure-managed.

Modes (controlled by cfg.ray_cluster.mode):

    local       ray.init() on the current machine.
                Respects num_cpus, num_gpus, object_store_memory from config.

    remote      Connect to an already-running Ray cluster via a head-node address.
                Address comes from cfg.ray_cluster.address or the RAY_ADDRESS env var.
                Use this when the cluster is provisioned externally (e.g. via the
                Azure autoscaler YAML in infra/azure/aml_ray_job.yaml).

    azure_ml    Inside an Azure ML job that has the Ray runtime enabled, the
                scheduler sets RAY_ADDRESS automatically.  This mode reads that env
                var (falling back to "auto") so the job processes connect to the
                managed Ray head without extra configuration.

    kuberay     Equivalent to remote, but the address is the KubeRay head service
                exposed from an AKS cluster (e.g. ray://ray-head-svc:10001).

Usage in scripts/train.py (after Hydra resolves cfg):
    from src.utils.ray_cluster import init_ray
    init_ray(cfg.ray_cluster)
"""

from __future__ import annotations

import logging
import os

import ray
from omegaconf import DictConfig

log = logging.getLogger(__name__)

_SUPPORTED_MODES = ("local", "remote", "azure_ml", "kuberay")


def init_ray(cfg: DictConfig) -> None:
    """
    Initialise (or connect to) a Ray cluster based on the provided config node.

    Args:
        cfg: The ``ray_cluster`` config group node.  Expected fields vary by mode;
             see module docstring and configs/ray_cluster/*.yaml for details.

    If Ray is already initialised this is a no-op (safe to call multiple times).
    """
    if ray.is_initialized():
        log.debug("Ray already initialised — skipping init_ray()")
        return

    mode: str = str(getattr(cfg, "mode", "local")).lower()

    if mode not in _SUPPORTED_MODES:
        raise ValueError(
            f"Unknown ray_cluster.mode '{mode}'. "
            f"Supported modes: {_SUPPORTED_MODES}"
        )

    if mode == "local":
        _init_local(cfg)
    elif mode in ("remote", "kuberay"):
        _init_remote(cfg, mode)
    elif mode == "azure_ml":
        _init_azure_ml(cfg)


# ─────────────────────────────────────────────────────────────────────────────
# Mode implementations
# ─────────────────────────────────────────────────────────────────────────────

def _init_local(cfg: DictConfig) -> None:
    num_cpus = getattr(cfg, "num_cpus", None) or None
    num_gpus = getattr(cfg, "num_gpus", None)
    # Treat 0 gpus as None so Ray doesn't pin 0 GPU slots on GPU machines
    num_gpus = int(num_gpus) if num_gpus else None
    object_store_memory = getattr(cfg, "object_store_memory", None) or None

    ray.init(
        ignore_reinit_error=True,
        include_dashboard=bool(getattr(cfg, "dashboard", False)),
        num_cpus=num_cpus,
        num_gpus=num_gpus,
        object_store_memory=object_store_memory,
    )
    log.info(
        "Ray initialised (local) — CPUs: %s, GPUs: %s",
        num_cpus or "auto", num_gpus or 0,
    )


def _init_remote(cfg: DictConfig, mode: str) -> None:
    address = str(getattr(cfg, "address", "") or os.getenv("RAY_ADDRESS", ""))
    if not address:
        raise ValueError(
            f"ray_cluster.mode='{mode}' requires ray_cluster.address "
            "or the RAY_ADDRESS environment variable to be set."
        )

    ray.init(address=address, ignore_reinit_error=True)
    log.info("Ray connected to remote cluster (%s) at %s", mode, address)


def _init_azure_ml(cfg: DictConfig) -> None:
    """
    Inside an Azure ML job with Ray runtime enabled (ray_distribution block in
    the job YAML), AzureML injects RAY_ADDRESS automatically.
    See: https://learn.microsoft.com/azure/machine-learning/how-to-use-ray
    """
    address = os.getenv("RAY_ADDRESS", "auto")
    ray.init(address=address, ignore_reinit_error=True)
    log.info("Ray connected in Azure ML mode (address=%s)", address)
