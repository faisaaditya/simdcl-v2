"""Debiased InfoNCE and object filtering (AQF, notebook cell 11; B3 / PLAN D4, D9)."""

import math

import pytest
import torch
import torch.nn.functional as F

from simdcl.contrastive import adaptive_phi, debiased_info_nce, object_filtering

TAU = 0.2
BATCH = 8
DIM = 16
SEEDS = range(5)
ATOL = 1e-5
PHI = 0.85
PHI_QUANTILE = 0.7
POS_QUANTILE = 0.1


def naive_reference(z_i, z_j, tau, alpha_pos=None, alpha_neg=None, alpha_pos2=None, alpha_neg2=None):
    """Loop version of the PLAN 'Step 5 — B3' formula, one anchor at a time."""
    B = z_i.size(0)
    z = F.normalize(torch.cat([z_i, z_j]), dim=1).double()
    e = torch.exp((z @ z.t()) / tau)
    a_neg = [alpha_neg, alpha_neg2]
    a_pos = torch.ones(2 * B, dtype=torch.float64)
    if alpha_pos is not None:
        a_pos = torch.cat([alpha_pos, alpha_pos2]).double()
    losses = []
    for i in range(2 * B):
        view = i // B
        p = i + B if view == 0 else i - B
        denom = e[i, p]
        for k in range(2 * B):
            if k in (i, p):
                continue
            if k // B == view:
                denom = denom + e[i, k]  # intra-view negative: weight 1
            else:
                w = 1.0 if a_neg[view] is None else float(a_neg[view][k % B])
                denom = denom + w * e[i, k]  # cross-view negative: weight alpha_neg
        losses.append(-torch.log(e[i, p] / denom))
    losses = torch.stack(losses)
    return (a_pos * losses).sum() / max(1.0, float(a_pos.sum()))


def random_alphas(B, gen):
    return {k: torch.randint(0, 2, (B,), generator=gen).float()
            for k in ("alpha_pos", "alpha_neg", "alpha_pos2", "alpha_neg2")}


@pytest.mark.parametrize("alpha_mode", ["none", "random"])
@pytest.mark.parametrize("seed", SEEDS)
def test_matches_naive_reference(seed, alpha_mode):
    # Arrange
    gen = torch.Generator().manual_seed(seed)
    z_i = torch.randn(BATCH, DIM, generator=gen)
    z_j = torch.randn(BATCH, DIM, generator=gen)
    alphas = random_alphas(BATCH, gen) if alpha_mode == "random" else {}

    # Act
    loss = debiased_info_nce(z_i, z_j, tau=TAU, **alphas)

    # Assert
    expected = naive_reference(z_i, z_j, TAU, **alphas)
    assert loss.item() == pytest.approx(expected.item(), abs=ATOL)


def alphas_with_neg_zero(B, gen, alpha_case):
    alphas = random_alphas(B, gen)
    if alpha_case == "neg_all_zero":
        alphas["alpha_neg"] = torch.zeros(B)
        alphas["alpha_neg2"] = torch.zeros(B)
    return alphas


@pytest.mark.parametrize("alpha_case", ["random", "neg_all_zero"])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("batch", [2, 8, 32])
def test_cl_loss_nonnegative(batch, seed, alpha_case):
    # Arrange
    gen = torch.Generator().manual_seed(seed)
    z_i = torch.randn(batch, DIM, generator=gen)
    z_j = torch.randn(batch, DIM, generator=gen)
    alphas = alphas_with_neg_zero(batch, gen, alpha_case)

    # Act
    loss = debiased_info_nce(z_i, z_j, tau=TAU, **alphas)

    # Assert
    assert loss.item() >= 0.0


def test_loss_zero_only_for_single_pair():
    """
    Given one pair (B=1) with alpha_neg = alpha_neg2 = [0], so the positive is the only candidate
    When debiased_info_nce
    Then the loss is 0 — the legacy code gave about -27 because alpha_neg removed the positive
    from the denominator (B3).
    """
    # Arrange
    gen = torch.Generator().manual_seed(0)
    z_i, z_j = torch.randn(1, DIM, generator=gen), torch.randn(1, DIM, generator=gen)
    no_neg = torch.zeros(1)

    # Act
    loss = debiased_info_nce(z_i, z_j, tau=TAU, alpha_neg=no_neg, alpha_neg2=no_neg)

    # Assert
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_loss_positive_for_larger_batch():
    # Arrange
    gen = torch.Generator().manual_seed(0)
    z_i = torch.randn(BATCH, DIM, generator=gen)
    z_j = torch.randn(BATCH, DIM, generator=gen)
    no_neg = torch.zeros(BATCH)

    # Act
    loss = debiased_info_nce(z_i, z_j, tau=TAU, alpha_neg=no_neg, alpha_neg2=no_neg)

    # Assert: intra-view negatives remain in the denominator
    assert loss.item() > 0.0


def test_positive_always_in_denominator():
    """
    Given alpha_neg = alpha_neg2 = 0 (every cross-view negative filtered) and alpha_pos None
    When debiased_info_nce
    Then each anchor's denominator is e^{s+/t} + its intra-view negatives — SPEC B3: the legacy
    code left e^{s+/t} out of the denominator.
    """
    # Arrange
    gen = torch.Generator().manual_seed(0)
    z_i = torch.randn(BATCH, DIM, generator=gen)
    z_j = torch.randn(BATCH, DIM, generator=gen)
    no_neg = torch.zeros(BATCH)
    expected = 0.0
    for anchors, positives in ((z_i, z_j), (z_j, z_i)):
        a = F.normalize(anchors, dim=1)
        p = F.normalize(positives, dim=1)
        for i in range(BATCH):
            pos_exp = math.exp((a[i] @ p[i]).item() / TAU)
            intra = sum(math.exp((a[i] @ a[k]).item() / TAU) for k in range(BATCH) if k != i)
            expected += -math.log(pos_exp / (pos_exp + intra))
    expected /= 2 * BATCH

    # Act
    loss = debiased_info_nce(z_i, z_j, tau=TAU, alpha_neg=no_neg, alpha_neg2=no_neg)

    # Assert
    assert loss.item() == pytest.approx(expected, abs=ATOL)


def test_alpha_pos_changes_loss():
    # Arrange
    gen = torch.Generator().manual_seed(0)
    z_i = torch.randn(BATCH, DIM, generator=gen)
    z_j = torch.randn(BATCH, DIM, generator=gen)
    all_on = torch.ones(BATCH)
    first_half_off = torch.ones(BATCH)
    first_half_off[: BATCH // 2] = 0.0

    # Act
    loss_all = debiased_info_nce(z_i, z_j, tau=TAU, alpha_pos=all_on, alpha_pos2=all_on)
    loss_half = debiased_info_nce(z_i, z_j, tau=TAU, alpha_pos=first_half_off, alpha_pos2=first_half_off)

    # Assert
    assert loss_all.item() != pytest.approx(loss_half.item(), abs=ATOL)


def test_no_active_anchor_returns_zero():
    # Arrange
    gen = torch.Generator().manual_seed(0)
    z_i = torch.randn(BATCH, DIM, generator=gen, requires_grad=True)
    z_j = torch.randn(BATCH, DIM, generator=gen, requires_grad=True)
    none_active = torch.zeros(BATCH)

    # Act
    loss = debiased_info_nce(z_i, z_j, tau=TAU, alpha_pos=none_active, alpha_pos2=none_active)
    loss.backward()

    # Assert
    assert loss.item() == 0.0
    assert loss.requires_grad


def test_object_filtering_pos_uses_own_positive():
    """
    Given augmented rows equal to the originals except row 3, which is orthogonal to orig[3]
    When object_filtering with pos_quantile=0.1
    Then only anchor 3 loses its positive — a false positive is a property of the
    (anchor, positive) pair cos(z_i, z~_i), not of the anchor's average similarity (PLAN D4).
    """
    # Arrange
    FALSE_POSITIVE_ROW = 3
    gen = torch.Generator().manual_seed(0)
    orig = torch.randn(BATCH, DIM, generator=gen)
    aug = orig.clone()
    v = torch.randn(DIM, generator=gen)
    o = orig[FALSE_POSITIVE_ROW]
    aug[FALSE_POSITIVE_ROW] = v - (v @ o) / (o @ o) * o  # orthogonal to orig[3]
    expected = torch.ones(BATCH)
    expected[FALSE_POSITIVE_ROW] = 0.0

    # Act
    alpha_pos, _, _ = object_filtering(orig, aug, phi=PHI, adaptive=True,
                                       quantile=PHI_QUANTILE, pos_quantile=POS_QUANTILE)

    # Assert
    assert torch.equal(alpha_pos, expected)


def test_adaptive_phi_false_only_changes_negatives():
    # Arrange
    gen = torch.Generator().manual_seed(0)
    orig = torch.randn(BATCH, DIM, generator=gen)
    aug = orig + 0.5 * torch.randn(BATCH, DIM, generator=gen)
    avg_sim = (F.normalize(aug, dim=1) @ F.normalize(orig, dim=1).t()).mean(dim=1)
    kw = dict(phi=PHI, quantile=PHI_QUANTILE, pos_quantile=POS_QUANTILE)

    # Act
    alpha_pos, alpha_neg, thr = object_filtering(orig, aug, adaptive=False, **kw)
    alpha_pos_adaptive, _, _ = object_filtering(orig, aug, adaptive=True, **kw)

    # Assert: only the negative threshold switches to phi (PLAN D9)
    assert thr == PHI
    assert torch.equal(alpha_neg, (avg_sim < PHI).float())
    assert torch.equal(alpha_pos, alpha_pos_adaptive)


def test_adaptive_phi_handles_half_precision_input():
    """
    Given similarities in fp16, as produced by a matmul under CUDA autocast
    When adaptive_phi
    Then it returns the real quantile, not base_phi — B6: torch.quantile rejects fp16, and the
    old catch-all fallback silently turned adaptive phi into a fixed phi=0.85 on every AMP run.
    """
    # Arrange
    gen = torch.Generator().manual_seed(0)
    sims = torch.rand(256, generator=gen).half()
    expected = torch.quantile(sims.float(), PHI_QUANTILE).item()

    # Act
    thr = adaptive_phi(sims, base_phi=PHI, quantile=PHI_QUANTILE)

    # Assert
    assert thr == pytest.approx(expected)
    assert thr != PHI


def test_adaptive_phi_raises_on_invalid_quantile():
    # Arrange
    INVALID_QUANTILE = 1.5
    sims = torch.rand(BATCH, generator=torch.Generator().manual_seed(0))

    # Act / Assert: errors propagate instead of silently returning base_phi (B6)
    with pytest.raises(RuntimeError):
        adaptive_phi(sims, base_phi=PHI, quantile=INVALID_QUANTILE)


@pytest.mark.parametrize("sims", [torch.empty(0), torch.full((BATCH,), float("nan"))], ids=["empty", "all_nan"])
def test_adaptive_phi_falls_back_on_empty_or_non_finite(sims):
    # Act
    thr = adaptive_phi(sims, base_phi=PHI, quantile=PHI_QUANTILE)

    # Assert
    assert thr == PHI


@pytest.mark.parametrize("name", ["alpha_neg", "alpha_neg2", "alpha_pos", "alpha_pos2"])
def test_one_sided_alpha_raises(name):
    """
    Given only one weight of an alpha pair
    When debiased_info_nce
    Then ValueError names the pair — the one-sided weight used to be ignored silently (T-8).
    """
    # Arrange
    gen = torch.Generator().manual_seed(0)
    z_i = torch.randn(BATCH, DIM, generator=gen)
    z_j = torch.randn(BATCH, DIM, generator=gen)
    pair = name.rstrip("2")

    # Act / Assert
    with pytest.raises(ValueError, match=f"{pair} and {pair}2 must be given together"):
        debiased_info_nce(z_i, z_j, tau=TAU, **{name: torch.ones(BATCH)})


@pytest.mark.parametrize("pairs", ["both", "absent"])
def test_complete_or_absent_pairs_accepted(pairs):
    # Arrange
    gen = torch.Generator().manual_seed(0)
    z_i = torch.randn(BATCH, DIM, generator=gen)
    z_j = torch.randn(BATCH, DIM, generator=gen)
    alphas = random_alphas(BATCH, gen) if pairs == "both" else {}

    # Act
    loss = debiased_info_nce(z_i, z_j, tau=TAU, **alphas)

    # Assert
    assert math.isfinite(loss.item())
    assert loss.item() == pytest.approx(naive_reference(z_i, z_j, TAU, **alphas).item(), abs=ATOL)
