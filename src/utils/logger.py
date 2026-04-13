"""Structured logging for MLOps pipeline."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from rich.logging import RichHandler


def setup_logging(level: str = "INFO", log_dir: str = "outputs/logs") -> logging.Logger:
    """Setup Rich + file logging and return project logger."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("biometrics")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False

    # Avoid duplicate handlers on repeated init (e.g., Hydra reruns)
    if logger.handlers:
        return logger

    rich_handler = RichHandler(
        rich_tracebacks=True,
        show_level=True,
        show_path=False,
        omit_repeated_times=True,
    )
    rich_handler.setLevel(logger.level)

    file_handler = logging.FileHandler(f"{log_dir}/pipeline.log")
    file_handler.setLevel(logger.level)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    )

    logger.addHandler(rich_handler)
    logger.addHandler(file_handler)
    return logger


def setup_hydra_logging(level: str = "INFO", log_dir: str = "outputs/logs") -> logging.Logger:
    """Hydra-compatible logging setup."""
    return setup_logging(level=level, log_dir=log_dir)


# Module-level logger for convenient imports: `from src.utils.logger import log`
log: logging.Logger = setup_logging()
