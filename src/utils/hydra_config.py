"""Hydra configuration utilities + KeyVault integration."""

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf

from src.utils.keyvault_client import init_keyvault, keyvault_resolver
from src.utils.logger import setup_logging


def setup_hydra_logging():
    """Configure logging for Hydra runs."""
    setup_logging()

@hydra.main(version_base=None, config_path="configs", config_name="defaults", pre=True)
def hydra_entry():
    """Custom Hydra entry with KeyVault resolution."""
    pass  # Placeholder

def resolve_keyvault(cfg):
    """Post-Hydra config resolution."""
    init_keyvault(cfg)
    # Future: walk config tree resolving ${keyvault:...}
