# Utils Module

## Purpose
Provide cross-cutting infrastructure helpers used by all pipeline stages.

## Modules
- `logger.py` — standardized logger setup and hydra logging alignment
- `hydra_config.py` — config utilities / composition helpers
- `keyvault_client.py` — Azure KeyVault client scaffold for secret retrieval

## Security Notes
- No secrets should be committed to repository.
- KeyVault scope/URI references belong in config.
- Runtime identity/auth managed through Azure identity chain.

## Extension Tasks
1. Add strict secret name validation.
2. Add cached secret retrieval and refresh strategy.
3. Add structured logging formatters (JSON) for cloud observability.
