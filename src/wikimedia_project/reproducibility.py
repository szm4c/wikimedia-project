"""Reproducibility helpers shared across notebooks and scripts."""
from __future__ import annotations

import logging
import random

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)


def set_all_seeds(seed: int) -> None:
    """Set Python, NumPy, and Torch seeds consistently."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    LOGGER.info("Set random seeds to %s", seed)
