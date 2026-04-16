"""
Ray cluster initialisation — local, remote address, Azure-managed, or KubeRay.

Modes (controlled by cfg.ray_cluster.mode):

    local       ray.init() on the current machine.
                Respects num_cpus, num_gpus, object_store_memory from config.
                Default mode — works on any machine without a Ray cluster.

    remote      Connect to an already-running Ray cluster via a head-node address.
                Address comes from cfg.ray_cluster.address or the RAY_ADDRESS env var.

    azure_ml    Inside an Azure ML job that has the Ray runtime enabled, the
                scheduler sets RAY_ADDRESS automatically.  This mode reads that env
                var (falling back to "auto") so the job processes connect to the
                managed Ray head without extra configuration.

    kuberay     Equivalent to remote, but the address is the KubeRay head service
                exposed from an AKS cluster (e.g. ray://ray-head-svc:10001).

Usage::

    from src.utils.ray_cluster import init_ray
    init_ray(cfg.ray_cluster)

Error handling:
    Connection failures in remote/azure_ml/kuberay modes are surfaced immediately
    with a clear message.  Local mode retries once if the object store memory
    request is too large (automatically halved).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import ray
from omegaconf import DictConfig

log = logging.getLogger(__name__)

_SUPPORTED_MODES = frozenset(("local", "remote", "azure_ml", "kuberay"))


def init_ray(cfg: DictConfig) -> None:
    """
    Initialise (or connect to) a Ray cluster based on the provided config node.

    Args:
        cfg: The ``ray_cluster`` config group node.  Expected fields vary by mode;
             see module docstring and configs/ray_cluster/*.yaml for details.

    If Ray is already initialised this is a no-op (safe to call multiple times).
    """
    if ray.is_initialized():
        log.debug("Ray already initialised — skipping init_ray().")
        return

    mode: str = str(getattr(cfg, "mode", "local")).lower()

    if mode not in _SUPPORTED_MODES:
        raise ValueError(
            f"Unknown ray_cluster.mode '{mode}'. "
            f"Supported modes: {sorted(_SUPPORTED_MODES)}"
        )

    log.info("Initialising Ray cluster | mode=%s", mode)

    if mode == "local":
        _init_local(cfg)
    elif mode in ("remote", "kuberay"):
        _init_remote(cfg, mode)
    elif mode == "azure_ml":
        _init_azure_ml(cfg)


def shutdown_ray() -> None:
    """Gracefully shut down Ray if it is running.  No-op otherwise."""
    if ray.is_initialized():
        ray.shutdown()
        log.info("Ray cluster shut down.")


# ---------------------------------------------------------------------------
# Mode implementations
# ---------------------------------------------------------------------------

def _init_local(cfg: DictConfig) -> None:
    num_cpus: Optional[int] = _optional_int(getattr(cfg, "num_cpus", None))
    num_gpus: Optional[int] = _optional_int(getattr(cfg, "num_gpus", None))
    object_store_memory: Optional[int] = _optional_int(getattr(cfg, "object_store_memory", None))
    dashboard: bool = bool(getattr(cfg, "dashboard", False))

    init_kwargs = dict(
        ignore_reinit_error=True,
        include_dashboard=dashboard,
        num_cpus=num_cpus,
        num_gpus=num_gpus,
        object_store_memory=object_store_memory,
    )

    try:
        ray.init(**init_kwargs)
    except Exception as exc:
        # Object store memory request might be too large — retry with half the value
        if object_store_memory and "object store" in str(exc).lower():
            halved = object_store_memory // 2
            log.warning(
                "Ray init failed with object_store_memory=%d (%s). "
                "Retrying with halved value %d.",
                object_store_memory, exc, halved,
            )
            init_kwargs["object_store_memory"] = halved
            ray.init(**init_kwargs)
        else:
            raise

    log.info(
        "Ray initialised (local) | CPUs=%s  GPUs=%s  object_store=%s",
        num_cpus or "auto",
        num_gpus if num_gpus is not None else 0,
        object_store_memory or "auto",
    )


def _init_remote(cfg: DictConfig, mode: str) -> None:
    address: str = str(getattr(cfg, "address", "") or os.getenv("RAY_ADDRESS", ""))
    if not address:
        raise ValueError(
            f"ray_cluster.mode='{mode}' requires ray_cluster.address "
            "or the RAY_ADDRESS environment variable to be set."
        )

    # Validate address format for KubeRay (must start with ray://)
    if mode == "kuberay" and not address.startswith("ray://"):
        log.warning(
            "KubeRay address '%s' does not start with 'ray://'. "
            "Connection may fail.",
            address,
        )

    _connect_with_retry(address, mode)


def _init_azure_ml(cfg: DictConfig) -> None:
    """
    Inside an Azure ML job with Ray runtime enabled, AzureML injects RAY_ADDRESS.
    See: https://learn.microsoft.com/azure/machine-learning/how-to-use-ray
    """
    address: str = os.getenv("RAY_ADDRESS", "auto")
    _connect_with_retry(address, "azure_ml")


def _connect_with_retry(address: str, mode: str, attempts: int = 3) -> None:
    """Connect to a remote Ray head with simple retry."""
    last_exc: Optional[Exception] = None
    for attempt in range(1, attempts + 1):
        try:
            ray.init(address=address, ignore_reinit_error=True)
            log.info("Ray connected | mode=%s  address=%s", mode, address)
            return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < attempts:
                wait_s = 5 * attempt
                log.warning(
                    "Ray connection attempt %d/%d failed (%s). "
                    "Retrying in %ds…",
                    attempt, attempts, exc, wait_s,
                )
                time.sleep(wait_s)

    raise RuntimeError(
        f"Could not connect to Ray cluster at '{address}' after {attempts} attempts."
    ) from last_exc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _optional_int(v) -> Optional[int]:
    if v is None or str(v).lower() in ("null", "none", ""):
        return None
    try:
        return int(v)
    except (TypeError, ValueError):
        return None
