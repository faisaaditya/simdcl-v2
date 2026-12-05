"""torch_state_guard (T-4): record and restore global torch state around a block.

Importable from tests because there is no tests/__init__.py and pytest prepends tests/ to sys.path.
"""

import random
from contextlib import contextmanager

import numpy as np
import torch


def _get_flags():
    return (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
    )


def _set_flags(values):
    (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
        torch.backends.cudnn.benchmark,
        torch.backends.cudnn.deterministic,
    ) = values


@contextmanager
def torch_state_guard():
    """Restore the four backend flags and the torch, random and numpy RNG states on exit."""
    flags = _get_flags()
    torch_rng = torch.get_rng_state()
    py_rng = random.getstate()
    np_rng = np.random.get_state()
    try:
        yield
    finally:
        _set_flags(flags)
        torch.set_rng_state(torch_rng)
        random.setstate(py_rng)
        np.random.set_state(np_rng)
