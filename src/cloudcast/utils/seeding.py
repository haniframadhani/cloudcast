"""Fixed-seed helpers for reproducible runs (AGENTS.md rule 5)."""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int, deterministic: bool = True) -> int:
    """Seed ``random``, NumPy and (when installed) PyTorch, then return the seed.

    ``deterministic=True`` makes cuDNN deterministic when a GPU is used. CPU
    results are reproducible; GPU kernels may still differ slightly, which is
    why the chosen device is logged in metrics.json.
    """
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
    except ImportError:
        return seed

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed
