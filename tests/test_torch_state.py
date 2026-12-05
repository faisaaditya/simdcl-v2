"""torch_state_guard (T-4): no test may leak backend flags or RNG state into the next one."""

import random

import numpy as np
import pytest
import torch

from torch_state import torch_state_guard

SEED = 123


def _flags():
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


def test_guard_restores_backend_flags():
    """
    Given the four backend flags recorded
    When they are all flipped inside torch_state_guard()
    Then after the block they equal the recorded values.
    """
    # Arrange
    before = _flags()

    # Act
    with torch_state_guard():
        _set_flags(tuple(not v for v in before))
        assert _flags() != before

    # Assert
    assert _flags() == before


def _seed_all(seed):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def _draw():
    return torch.rand(1).item(), random.random(), np.random.rand()


def test_guard_restores_rng_state():
    """
    Given torch, random and numpy seeded and one draw from each recorded after reseeding
    When draws are made inside the guard
    Then the first draw after the block equals the recorded draw for all three generators.
    """
    # Arrange
    _seed_all(SEED)
    expected = _draw()
    _seed_all(SEED)

    # Act
    with torch_state_guard():
        _draw()
        _draw()

    # Assert
    assert _draw() == expected


def test_guard_restores_on_exception():
    """
    Given flags and RNG recorded
    When the block raises RuntimeError after changing both
    Then the exception propagates and flags and RNG are restored.
    """
    # Arrange
    before = _flags()
    _seed_all(SEED)
    expected = _draw()
    _seed_all(SEED)

    # Act
    with pytest.raises(RuntimeError):
        with torch_state_guard():
            _set_flags(tuple(not v for v in before))
            _draw()
            raise RuntimeError("boom")

    # Assert
    assert _flags() == before
    assert _draw() == expected
