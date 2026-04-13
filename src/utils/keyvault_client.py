"""Azure KeyVault client for secure config resolution."""

from azure.identity import DefaultAzureCredential
from azure.keyvault.secrets import SecretClient
from typing import Optional, Dict, Any
import os

class KeyVaultResolver:
    """Resolve Hydra config interpolations from KeyVault."""
    
    def __init__(self, vault_url: Optional[str] = None):
        self.vault_url = vault_url or os.getenv("KEYVAULT_URL")
        self.credential = DefaultAzureCredential()
        self.client = SecretClient(vault_url=self.vault_url, credential=self.credential) if self.vault_url else None
    
    def get_secret(self, secret_name: str) -> str:
        """Fetch secret value."""
        if not self.client:
            raise ValueError("KeyVault URL not configured")
        secret = self.client.get_secret(secret_name)
        return secret.value
    
    def resolve_interpolation(self, value: str, cfg: Dict[str, Any]) -> str:
        """Resolve ${keyvault:secret_name} in config."""
        if not value.startswith("${keyvault:"):
            return value
        
        secret_name = value.split(":")[1].rstrip("}")
        try:
            return self.get_secret(secret_name)
        except Exception as e:
            print(f"KeyVault resolution failed: {e}. Using fallback.")
            return cfg.get("fallback", value)

# Global resolver (injected via Hydra)
keyvault_resolver = None

def init_keyvault(cfg):
    global keyvault_resolver
    keyvault_resolver = KeyVaultResolver(cfg.azure.keyvault_url)
