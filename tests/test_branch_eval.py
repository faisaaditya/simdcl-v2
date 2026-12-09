"""Phase C2 branch_eval: per-branch representations and statistics (PLAN D13, D14)."""

import math

import pandas as pd
import pytest
import torch

from simdcl.branch_eval import (
    branch_repr,
    check_concat_order,
    combine_weight_norms,
    representation_stats,
)
from simdcl.models import SimDCLDualView

N_ITEMS = 41  # tiny_model: 40 items + PAD
D_MODEL = 16  # tiny_cfg.d_model
CPU = torch.device("cpu")
TRM_BLOCK_VALUE = 1.0
GNN_BLOCK_VALUE = 2.0
LEFT_PADDED_BATCH = [[0, 0, 3, 4, 5], [5, 6, 5, 7, 8], [0, 0, 0, 0, 9]]


def test_fused_mode_bit_identical_to_forward(tiny_model):
    """
    Given tiny_model in eval mode on CPU
    When branch_repr runs in fused mode
    Then it is bitwise equal to forward()[0] — fused reproduces the trained model's own scores.
    """
    # Arrange
    tiny_model.eval()
    seq = torch.tensor(LEFT_PADDED_BATCH)

    # Act
    with torch.no_grad():
        fused = branch_repr(tiny_model, seq, "fused")
        reference = tiny_model.forward(seq)[0]

    # Assert
    assert torch.equal(fused, reference)


ATOL = 1e-5


def test_zero_modes_match_manual(tiny_model):
    """
    Given tiny_model's branch outputs z_trm, z_gnn
    When branch_repr runs in zero_gnn / zero_trm mode
    Then the result is relu(combine(cat[z_trm, 0])) / relu(combine(cat[0, z_gnn])) — the other
    branch's slot of the trained combine layer gets zeros, the bias stays.
    """
    # Arrange
    tiny_model.eval()
    seq = torch.tensor(LEFT_PADDED_BATCH)

    # Act
    with torch.no_grad():
        _, z_trm, z_gnn = tiny_model.forward(seq)
        zero_gnn = branch_repr(tiny_model, seq, "zero_gnn")
        zero_trm = branch_repr(tiny_model, seq, "zero_trm")
        combine = tiny_model.combine
        expected_zero_gnn = torch.relu(combine(torch.cat([z_trm, torch.zeros_like(z_gnn)], dim=1)))
        expected_zero_trm = torch.relu(combine(torch.cat([torch.zeros_like(z_trm), z_gnn], dim=1)))

    # Assert
    assert torch.allclose(zero_gnn, expected_zero_gnn, atol=ATOL)
    assert torch.allclose(zero_trm, expected_zero_trm, atol=ATOL)


def test_direct_modes_return_branch_outputs(tiny_model):
    """
    Given tiny_model's branch outputs z_trm, z_gnn
    When branch_repr runs in trm_direct / gnn_direct mode
    Then it returns that branch's output unchanged — scored against the item embeddings as-is,
    bypassing the combine layer.
    """
    # Arrange
    tiny_model.eval()
    seq = torch.tensor(LEFT_PADDED_BATCH)

    # Act
    with torch.no_grad():
        _, z_trm, z_gnn = tiny_model.forward(seq)
        trm_direct = branch_repr(tiny_model, seq, "trm_direct")
        gnn_direct = branch_repr(tiny_model, seq, "gnn_direct")

    # Assert
    assert torch.equal(trm_direct, z_trm)
    assert torch.equal(gnn_direct, z_gnn)


SINGLE_BRANCH_OVERRIDES = {
    "trm_only": {"variant": "trm_only", "cl_weight": 0, "lambda_gnn": 0},
    "gnn_only": {"variant": "gnn_only", "cl_weight": 0, "lambda_trm": 0},
    "simdcl_single": {"variant": "simdcl_single", "lambda_trm": 1.0, "lambda_gnn": 0},
}


@pytest.mark.parametrize("variant", list(SINGLE_BRANCH_OVERRIDES))
def test_branch_repr_rejects_single_branch_variants(tiny_cfg, variant):
    """
    Given a model with only one branch
    When branch_repr is called
    Then ValueError naming the variant — branch diagnosis needs both branches and a combine layer.
    """
    # Arrange
    torch.manual_seed(0)
    model = SimDCLDualView(n_items=N_ITEMS, cfg=tiny_cfg.with_overrides(**SINGLE_BRANCH_OVERRIDES[variant])).eval()

    # Act / Assert
    with pytest.raises(ValueError, match=variant):
        branch_repr(model, torch.tensor(LEFT_PADDED_BATCH), "fused")


def test_branch_repr_rejects_unknown_mode(tiny_model):
    """
    Given tiny_model
    When branch_repr gets a mode outside MODES
    Then ValueError naming the mode — a typo must not silently fall back to fused.
    """
    # Act / Assert
    with pytest.raises(ValueError, match="no_such_mode"):
        branch_repr(tiny_model, torch.tensor(LEFT_PADDED_BATCH), "no_such_mode")


def _set_block_weights(model, trm_value=TRM_BLOCK_VALUE, gnn_value=GNN_BLOCK_VALUE):
    """combine.weight = [trm_value · 1 | gnn_value · 1], bias 0: distinct blocks with known norms."""
    with torch.no_grad():
        model.combine.weight[:, :D_MODEL] = trm_value
        model.combine.weight[:, D_MODEL:] = gnn_value
        model.combine.bias.zero_()


def test_combine_weight_norms_manual(tiny_model):
    """
    Given combine weights set to 1 in the TRM block and 2 in the GNN block (d x d each)
    When combine_weight_norms
    Then the Frobenius norms are d and 2d — W[:, :d] is the TRM block, W[:, d:] the GNN block.
    """
    # Arrange
    _set_block_weights(tiny_model)

    # Act
    norms = combine_weight_norms(tiny_model)

    # Assert
    assert norms == pytest.approx({"w_combine_trm": TRM_BLOCK_VALUE * D_MODEL,
                                   "w_combine_gnn": GNN_BLOCK_VALUE * D_MODEL})


STATS_HISTORIES = {  # user -> full history; the last item is the test target
    0: [3, 4, 5],
    1: [1, 2, 3, 4, 5, 6, 7, 8],
    2: [9, 10],
    3: [11],  # one interaction: no input, not counted
}
STATS_INPUTS = [  # hist[-(L+1):-1], left-padded to seq_len = 5, for users 0-2
    [0, 0, 0, 3, 4],
    [3, 4, 5, 6, 7],
    [0, 0, 0, 0, 9],
]
STATS_KEYS = {"norm_trm", "norm_gnn", "cos_trm_gnn", "contrib_trm", "contrib_gnn"}


def _stats_frames(histories):
    history = pd.DataFrame([(u, i) for u, items in histories.items() for i in items], columns=["user_idx", "item_idx"])
    split = pd.DataFrame([(u, items[-1]) for u, items in histories.items()], columns=["user_idx", "item_idx"])
    return split, history


def test_representation_stats_manual(tiny_model, tiny_cfg):
    """
    Given distinct combine blocks (identical blocks would make the concat-order check fail falsely)
    and four test users, one with a single interaction
    When representation_stats
    Then norm_*, cos_trm_gnn and contrib_* (block output norms without bias) are the means over the
    three users that have an input, computed by hand from forward's branch outputs.
    """
    # Arrange
    _set_block_weights(tiny_model)
    tiny_model.eval()
    split, history = _stats_frames(STATS_HISTORIES)
    with torch.no_grad():
        _, z_trm, z_gnn = tiny_model.forward(torch.tensor(STATS_INPUTS))
        W = tiny_model.combine.weight
        expected = {
            "norm_trm": z_trm.norm(dim=1).mean().item(),
            "norm_gnn": z_gnn.norm(dim=1).mean().item(),
            "cos_trm_gnn": torch.cosine_similarity(z_trm, z_gnn, dim=1).mean().item(),
            "contrib_trm": (z_trm @ W[:, :D_MODEL].T).norm(dim=1).mean().item(),
            "contrib_gnn": (z_gnn @ W[:, D_MODEL:].T).norm(dim=1).mean().item(),
        }

    # Act
    stats = representation_stats(tiny_model, split, history, tiny_cfg, CPU)

    # Assert
    assert set(stats) == STATS_KEYS
    assert all(math.isfinite(v) for v in stats.values())
    assert stats == pytest.approx(expected, abs=ATOL)


def test_concat_order_check_passes_on_real_model(tiny_model):
    """
    Given tiny_model with its initialized (xavier) combine layer
    When check_concat_order probes fuse
    Then it does not raise — the discriminative check holds on a real, non-degenerate layer.
    """
    # Act / Assert
    check_concat_order(tiny_model)


STAT_FUNCTIONS = {
    "combine_weight_norms": lambda model, cfg: combine_weight_norms(model),
    "representation_stats": lambda model, cfg: representation_stats(model, *_stats_frames(STATS_HISTORIES), cfg, CPU),
}


@pytest.mark.parametrize("stat_function", list(STAT_FUNCTIONS))
def test_concat_order_assertion_fires(tiny_model, tiny_cfg, monkeypatch, stat_function):
    """
    Given fuse patched to concatenate [z_gnn, z_trm]
    When a statistic that splits the combine weight into W[:, :d] / W[:, d:] is computed
    Then AssertionError "combine concat order changed" — otherwise the TRM and GNN columns would be
    silently swapped.
    """
    # Arrange
    def swapped_fuse(z_trm, z_gnn):
        return torch.relu(tiny_model.combine(torch.cat([z_gnn, z_trm], dim=1)))

    monkeypatch.setattr(tiny_model, "fuse", swapped_fuse)

    # Act / Assert
    with pytest.raises(AssertionError, match="combine concat order changed"):
        STAT_FUNCTIONS[stat_function](tiny_model, tiny_cfg)
