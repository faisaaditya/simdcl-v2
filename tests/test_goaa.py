"""GOAA (gradient-optimized adversarial augmentation, notebook cell 11)."""

import pytest
import torch

from simdcl.contrastive import debiased_info_nce, goaa, object_filtering
from simdcl.train import Trainer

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


PAD_ATOL_ENCODE = 1e-6
PAD_ATOL_GOAA = 1e-5


def test_encode_ignores_padding_embeddings(tiny_model):
    # Arrange
    tiny_model.eval()
    seq = torch.tensor([[0, 0, 1, 2, 3], [0, 4, 5, 6, 7]])
    gen = torch.Generator().manual_seed(0)
    emb = torch.randn(2, 5, tiny_model.item_emb.embedding_dim, generator=gen)
    noisy = emb.clone()
    pad = seq == 0
    noisy[pad] = torch.randn(int(pad.sum()), emb.size(-1), generator=gen)

    # Act
    out = tiny_model.encode_trm_from_emb(emb, seq)
    out_noisy = tiny_model.encode_trm_from_emb(noisy, seq)

    # Assert
    torch.testing.assert_close(out_noisy, out, atol=PAD_ATOL_ENCODE, rtol=0)


def test_goaa_ignores_padding(tiny_model):
    """
    Given the same seed and two different PAD embeddings (item_emb.weight[0])
    When goaa runs one step
    Then the optimized embeddings at non-PAD positions are identical — PAD (left padding and
    nd/mask holes) must not influence the CL view (S1: the legacy goaa ran model.trm without
    a padding mask).
    """
    # Arrange
    seq, seq_aug = torch.tensor(SEQ), torch.tensor(SEQ_AUG)
    real = seq_aug != 0

    def run():
        torch.manual_seed(0)
        return goaa(tiny_model, seq, seq_aug, steps=STEPS, lr=LR, eps=EPS)

    out_a = run()
    with torch.no_grad():
        tiny_model.item_emb.weight[0] = torch.randn(tiny_model.item_emb.embedding_dim) * 3

    # Act
    out_b = run()

    # Assert
    torch.testing.assert_close(out_b[real], out_a[real], atol=PAD_ATOL_GOAA, rtol=0)


CPU = torch.device("cpu")
CL_ATOL = 1e-5


def test_cl_aug_repr_uses_last_real_item(tiny_model, tiny_cfg):
    """
    Given no augmentation and a zero-step GOAA (adv_lr=0), so the CL view equals the input
    When Trainer.compute_cl_terms
    Then cl_trm equals the loss computed with the view's masked last-real-item representation
    (forward_trm) — the legacy code read model.trm(x)[:, -1] without a mask, i.e. a PAD
    position for right-padded/holed rows (S1).
    """
    # Arrange
    tiny_model.eval()
    cfg = tiny_cfg.with_overrides(da_methods=(), adv_steps=1, adv_lr=0.0)
    seq = torch.tensor([[1, 2, 3, 4, 0], [0, 1, 2, 3, 4], [0, 0, 5, 6, 7], [8, 9, 0, 10, 0]])
    trainer = Trainer(tiny_model, optimizer=None, scaler=None, cfg=cfg, device=CPU)
    _, trm, gnn = tiny_model(seq)
    aug = tiny_model.forward_trm(seq)
    kw = dict(phi=cfg.phi, adaptive=cfg.adaptive_phi, quantile=cfg.phi_quantile,
              pos_quantile=cfg.pos_quantile)
    a_pos, a_neg, _ = object_filtering(trm, aug, **kw)
    a_pos2, a_neg2, _ = object_filtering(aug, trm, **kw)
    expected = debiased_info_nce(trm, aug, tau=cfg.tau, alpha_pos=a_pos, alpha_neg=a_neg,
                                 alpha_pos2=a_pos2, alpha_neg2=a_neg2)

    # Act
    cl_trm, _ = trainer.compute_cl_terms(seq, trm, gnn)

    # Assert
    torch.testing.assert_close(cl_trm, expected, atol=CL_ATOL, rtol=0)


NOISE_SEED = 7


def _filtered_loss(cfg, z, z_aug):
    kw = dict(phi=cfg.phi, adaptive=cfg.adaptive_phi, quantile=cfg.phi_quantile,
              pos_quantile=cfg.pos_quantile)
    a_pos, a_neg, _ = object_filtering(z, z_aug, **kw)
    a_pos2, a_neg2, _ = object_filtering(z_aug, z, **kw)
    return debiased_info_nce(z, z_aug, tau=cfg.tau, alpha_pos=a_pos, alpha_neg=a_neg,
                             alpha_pos2=a_pos2, alpha_neg2=a_neg2)


def test_cl_terms_without_goaa(tiny_model, tiny_cfg):
    """
    Given use_gradient_opt=False, no augmentation and the model in eval mode
    When Trainer.compute_cl_terms
    Then cl_trm equals the filtered debiased InfoNCE against model(seq)'s TRM output — the
    non-GOAA branch encodes the view with the plain forward (T-3).
    """
    # Arrange
    tiny_model.eval()
    cfg = tiny_cfg.with_overrides(da_methods=(), use_gradient_opt=False)
    seq = torch.tensor(SEQ)
    trainer = Trainer(tiny_model, optimizer=None, scaler=None, cfg=cfg, device=CPU)
    _, trm, gnn = tiny_model(seq)
    expected = _filtered_loss(cfg, trm, tiny_model(seq)[1])

    # Act
    cl_trm, _ = trainer.compute_cl_terms(seq, trm, gnn)

    # Assert
    torch.testing.assert_close(cl_trm, expected, atol=CL_ATOL, rtol=0)


def test_cl_terms_gaussian_noise_deterministic(tiny_model, tiny_cfg):
    """
    Given da_methods=("gn",), use_gradient_opt=False, the model in eval mode (dropout would
    otherwise consume torch RNG before the noise draws) and a fixed torch seed
    When Trainer.compute_cl_terms
    Then both terms equal the losses recomputed after reseeding and adding
    noise_ratio * randn_like(r) * noise_base to the TRM then the GNN representation (T-3).
    """
    # Arrange
    tiny_model.eval()
    cfg = tiny_cfg.with_overrides(da_methods=("gn",), use_gradient_opt=False)
    seq = torch.tensor(SEQ)
    trainer = Trainer(tiny_model, optimizer=None, scaler=None, cfg=cfg, device=CPU)
    _, trm, gnn = tiny_model(seq)

    # Act
    torch.manual_seed(NOISE_SEED)
    cl_trm, cl_gnn = trainer.compute_cl_terms(seq, trm, gnn)

    # Assert
    torch.manual_seed(NOISE_SEED)
    _, trm_aug, gnn_aug = tiny_model(seq)
    trm_aug = trm_aug + cfg.noise_ratio * torch.randn_like(trm_aug) * cfg.noise_base
    gnn_aug = gnn_aug + cfg.noise_ratio * torch.randn_like(gnn_aug) * cfg.noise_base
    torch.testing.assert_close(cl_trm, _filtered_loss(cfg, trm, trm_aug), atol=CL_ATOL, rtol=0)
    torch.testing.assert_close(cl_gnn, _filtered_loss(cfg, gnn, gnn_aug), atol=CL_ATOL, rtol=0)
