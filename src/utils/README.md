# Utils

Cross-cutting infrastructure helpers shared by all pipeline stages.

## Modules

### `logger.py`

Configures a `biometrics` logger with a Rich console handler and a rotating
file handler (`outputs/logs/pipeline.log`).  
Exports a module-level `log` instance for convenient import across all stages.

```python
from src.utils.logger import log
log.info("message")
```

### `ray_cluster.py`

Initialises (or connects to) a Ray cluster based on `cfg.ray_cluster`.

| `mode`            | Behaviour                                                                                                |
| ----------------- | -------------------------------------------------------------------------------------------------------- |
| `local` (default) | `ray.init()` on the current machine. Retries with halved `object_store_memory` on OOM.                   |
| `remote`          | Connects to head node at `cfg.ray_cluster.address` or `RAY_ADDRESS` env var. Retries 3× with 5s backoff. |
| `azure_ml`        | Reads `RAY_ADDRESS` injected by Azure ML runtime. Same retry logic.                                      |
| `kuberay`         | Like `remote`; validates `ray://` address prefix.                                                        |

`shutdown_ray()` helper added for clean teardown at end of pipeline.

```python
from src.utils.ray_cluster import init_ray, shutdown_ray
init_ray(cfg.ray_cluster)
# ... pipeline ...
shutdown_ray()
```

### `keyvault_client.py`

Resolves `${keyvault:secret_name}` Hydra interpolations from Azure Key Vault
using `DefaultAzureCredential` (Managed Identity → Service Principal → CLI).

```python
from src.utils.keyvault_client import init_keyvault
init_keyvault(cfg)   # call once; sets global keyvault_resolver
```

Security: no secrets are ever committed to the repository; all secrets are
resolved at runtime from Key Vault or environment variables.

### `hydra_config.py`

Hydra and OmegaConf utility helpers (config resolution, type coercion).

## Retry Note

Retry logic for Azure and MLflow operations is implemented directly in each
stage module using `tenacity` (when installed) or a plain inline loop fallback.
The retry parameters are read from the root `cfg.retry` config node.
