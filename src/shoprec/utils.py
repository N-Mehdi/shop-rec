"""Small shared helpers: seeding and logging."""

import logging
import os
import random

import numpy as np


def set_seed(seed: int) -> None:
    """Fix the seeds of python, numpy and torch (when installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_logger(name: str) -> logging.Logger:
    """Return a logger with a compact format."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    return logging.getLogger(name)
