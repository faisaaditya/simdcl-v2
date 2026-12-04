"""GOAA (gradient-optimized adversarial augmentation, notebook cell 11)."""

import pytest
import torch

from simdcl.contrastive import goaa

SEQ = [[0, 0, 1, 2, 3], [0, 4, 5, 6, 7], [1, 2, 3, 4, 5], [0, 0, 0, 8, 9]]
SEQ_AUG = [[0, 0, 1, 0, 3], [0, 4, 0, 6, 7], [1, 2, 3, 0, 5], [0, 0, 0, 8, 9]]
STEPS, LR, EPS = 1, 0.1, 0.5


@pytest.mark.parametrize("train_mode", [True, False], ids=["train", "eval"])
def test_goaa_preserves_training_mode(tiny_model, train_mode):
    # Arrange
    tiny_model.train(train_mode)

    # Act
    goaa(tiny_model, torch.tensor(SEQ), torch.tensor(SEQ_AUG), steps=STEPS, lr=LR, eps=EPS)

    # Assert
    assert tiny_model.training is train_mode


def test_goaa_restores_mode_on_error(tiny_model, monkeypatch):
    """
    Given a model in train mode whose encoder fails inside GOAA
    When goaa raises
    Then the error propagates and the model is back in train mode — otherwise one failed
    batch would silently disable dropout for the rest of training (B2).
    """
    # Arrange
    INJECTED_ERROR = "injected encoder failure"
    tiny_model.train()

    def fail(*args, **kwargs):
        raise RuntimeError(INJECTED_ERROR)

    monkeypatch.setattr(tiny_model, "encode_trm_from_emb", fail)

    # Act / Assert
    with pytest.raises(RuntimeError, match=INJECTED_ERROR):
        goaa(tiny_model, torch.tensor(SEQ), torch.tensor(SEQ_AUG), steps=STEPS, lr=LR, eps=EPS)
    assert tiny_model.training is True
