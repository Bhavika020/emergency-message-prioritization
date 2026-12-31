"""Shared configuration, logging, and reproducibility helpers."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML configuration file and validate its top-level structure."""
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open(encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    if not isinstance(config, dict):
        raise TypeError(f"Configuration must contain a YAML mapping: {config_path}")
    return config


def set_random_seed(seed: int) -> None:
    """Seed Python and NumPy for repeatable classical-model runs."""
    random.seed(seed)
    np.random.seed(seed)


def configure_logging() -> None:
    """Set a concise application-wide logging format."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
