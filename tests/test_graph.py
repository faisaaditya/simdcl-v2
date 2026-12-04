"""SR-GNN session graph: alias, A_in (incoming, transposed) and A_out (B1)."""

import numpy as np
import pytest
import torch

from simdcl.graph import batch_graph, session_graph

L = 5
SHORT_LEFT_PADDED = (0, 0, 1, 2, 3)
REPEATED = (1, 2, 1, 3, 3)
FULL_UNIQUE = (1, 2, 3, 4, 5)
LAST = L - 1
# [0,0,1,2,3] -> nodes [1,2,3], transitions 1->2, 2->3
EXPECTED_A_IN = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]  # row i = incoming neighbours of node i
EXPECTED_A_OUT = [[0, 1, 0], [0, 0, 1], [0, 0, 0]]  # row i = outgoing neighbours of node i


@pytest.mark.parametrize("seq", [SHORT_LEFT_PADDED, REPEATED, FULL_UNIQUE], ids=["short", "repeated", "full"])
def test_last_item_receives_messages(seq):
    # Act
    alias, A, _ = session_graph(seq)

    # Assert — the last item's node has incoming neighbours
    assert A[alias[LAST], :L].sum() > 0


@pytest.mark.parametrize(
    "seq", [SHORT_LEFT_PADDED, REPEATED, FULL_UNIQUE, (0, 0, 0, 0, 7)], ids=["short", "repeated", "full", "single"]
)
def test_alias_maps_positions_to_nodes(seq):
    # Arrange
    nnode = len(set(seq) - {0})

    # Act
    alias, _, nodes = session_graph(seq)

    # Assert
    assert all(nodes[alias[p]] == seq[p] for p in range(L))
    assert all(alias[p] == nnode for p in range(L) if seq[p] == 0)
    if nnode < L:
        assert nodes[nnode] == 0


def test_alias_is_identity_for_full_unique_sequence():
    # Act
    alias, _, _ = session_graph(FULL_UNIQUE)

    # Assert
    assert alias.tolist() == list(range(L))


def test_a_in_is_incoming_normalized():
    # Act
    _, A, _ = session_graph(SHORT_LEFT_PADDED)

    # Assert
    np.testing.assert_array_equal(A[:3, :3], EXPECTED_A_IN)
    np.testing.assert_array_equal(A[:3, L:L + 3], EXPECTED_A_OUT)


def test_single_node_without_transition_has_no_edges():
    # Act
    _, A, _ = session_graph((0, 0, 0, 0, 5))

    # Assert
    assert not A.any()


def test_single_node():
    """
    Given one item repeated twice ([0,0,0,5,5])
    When the session graph is built
    Then the node has a self-loop in A_in and A_out — as in SR-GNN; the notebook returned
    A = 0 for <= 1 unique item (D10).
    """
    # Arrange
    SELF_LOOP_WEIGHT = 1.0

    # Act
    _, A, _ = session_graph((0, 0, 0, 5, 5))

    # Assert
    assert A[0, 0] == SELF_LOOP_WEIGHT
    assert A[0, L] == SELF_LOOP_WEIGHT


def test_all_pad_graph():
    # Act
    alias, A, nodes = session_graph((0,) * L)

    # Assert
    assert not alias.any()
    assert not nodes.any()
    assert not A.any()


def test_gnn_output_depends_on_neighbors(tiny_model):
    # Arrange
    tiny_model.eval()
    seq = torch.tensor([[0, 0, 1, 2, 3]])
    neighbour_changed = torch.tensor([[0, 0, 1, 7, 3]])  # same last item, different predecessor

    # Act
    with torch.no_grad():
        out = tiny_model.forward_gnn(seq)
        out_changed = tiny_model.forward_gnn(neighbour_changed)

    # Assert
    assert not torch.allclose(out, out_changed)


def test_batch_graph_shapes_and_device():
    # Arrange
    seq = torch.tensor([SHORT_LEFT_PADDED, REPEATED, FULL_UNIQUE])
    batch = seq.size(0)

    # Act
    alias, A, nodes = batch_graph(seq)

    # Assert
    assert alias.shape == (batch, L) and alias.dtype == torch.long
    assert A.shape == (batch, L, 2 * L) and A.dtype == torch.float32
    assert nodes.shape == (batch, L) and nodes.dtype == torch.long
    assert {t.device for t in (alias, A, nodes)} == {seq.device}
