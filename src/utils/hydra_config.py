"""Hydra configuration utilities + KeyVault integration."""

import hydra
from omegaconf import OmegaConf

def load_config(path="configs/defaults.yaml"):
    return OmegaConf.load(path)

@hydra.main(version_base=None, config_path="configs", config_name="defaults")
def hydra_entry():
    pass
