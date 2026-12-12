"""SR-GNN session graph: alias, A_in (incoming, transposed) and A_out (B1); phase E: the vectorized
torch backend batch_graph_torch must be bit-identical to session_graph (PLAN D1)."""

import itertools
import os

import numpy as np
import pytest
import torch

from simdcl.graph import batch_graph, batch_graph_torch, session_graph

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


# ---- phase E (E3, PLAN D1): batch_graph_torch is bit-identical to session_graph ----



def _cuda_tests_enabled(opted_in: bool, cuda_available: bool) -> bool:
    """CUDA tests run only when opted in; opting in without CUDA is an error, not a silent skip
    (an all-skipped run exits 0 and would read like a passed CUDA proof; review M5)."""
    if opted_in and not cuda_available:
        raise RuntimeError("SIMDCL_CUDA_TESTS=1 but CUDA is not available")
    return opted_in


CUDA_TESTS = _cuda_tests_enabled(opted_in=os.environ.get("SIMDCL_CUDA_TESTS") == "1",
                                 cuda_available=torch.cuda.is_available())
CUDA_SKIP = pytest.mark.skipif(not CUDA_TESTS, reason="CUDA run only with SIMDCL_CUDA_TESTS=1 (pytest stays CPU)")
DEVICES = [pytest.param("cpu", id="cpu"), pytest.param("cuda", id="cuda", marks=CUDA_SKIP)]
PROP_L = 20  # = Config.seq_len
PROP_N = 50_000  # SPEC-PHASE-E E3: at least 50,000 sequences
PROP_SEED = 0
CHUNK = 1024
BIG_VOCAB = 500
SMALL_VOCAB = 4
HOLE_RATE = 0.2
MIN_PER_CATEGORY = 1000
CATEGORIES = ("full", "left_padding", "pad_holes", "repeats", "all_pad", "single_item", "single_repeated")
CATEGORY_P = (0.2, 0.2, 0.2, 0.2, 0.05, 0.05, 0.1)


def _random_sequences(n=PROP_N, L=PROP_L, seed=PROP_SEED):
    """n sequences [n, L] int64 (0 = PAD) and their category labels, covering left padding, PAD holes
    (nd/mask), repeated items, all-PAD, a single item, a single repeated item and full sequences."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(len(CATEGORIES), size=n, p=CATEGORY_P)
    seqs = np.zeros((n, L), dtype=np.int64)
    for i, c in enumerate(labels):
        name = CATEGORIES[c]
        length = rng.integers(1, L) if name in ("left_padding", "pad_holes", "repeats") else L
        if name == "full":
            row = rng.integers(1, BIG_VOCAB, L)
        elif name in ("left_padding", "pad_holes"):
            row = np.concatenate([np.zeros(L - length, dtype=np.int64), rng.integers(1, BIG_VOCAB, length)])
        elif name == "repeats":
            row = np.concatenate([np.zeros(L - length, dtype=np.int64), rng.integers(1, SMALL_VOCAB + 1, length)])
        elif name == "all_pad":
            row = np.zeros(L, dtype=np.int64)
        elif name == "single_item":
            row = np.zeros(L, dtype=np.int64)
            row[rng.integers(0, L)] = rng.integers(1, BIG_VOCAB)
        else:  # single_repeated: one item 2..L times (always in the last two slots), PAD elsewhere
            item = rng.integers(1, BIG_VOCAB)
            row = np.where(rng.random(L) < 0.5, item, 0)
            row[-2:] = item
        if name in ("pad_holes", "repeats"):
            row = np.where(rng.random(L) < HOLE_RATE, 0, row)
        seqs[i] = row
    return seqs, np.asarray(CATEGORIES)[labels]


def _reference(seqs: np.ndarray, device) -> tuple:
    """session_graph per row, without its lru_cache (__wrapped__: 50,000 test entries must not stay
    cached for the session), stacked like batch_graph."""
    graphs = [session_graph.__wrapped__(tuple(row)) for row in seqs.tolist()]
    return tuple(torch.from_numpy(np.stack(part)).to(device) for part in zip(*graphs))


def _graphs_differ(expected, actual) -> str:
    """'' if alias / A / nodes are bit-identical (A compared as int32 bit patterns, so -0.0 != +0.0)
    with dtypes int64 / float32 / int64 and the same device; else what differs."""
    names = ("alias", "A", "nodes")
    dtypes = (torch.int64, torch.float32, torch.int64)
    if len(actual) != len(names):  # zip would stop at the shorter tuple (review L13)
        return f"{len(actual)} outputs, expected {len(names)}"
    for name, dtype, exp, act in zip(names, dtypes, expected, actual, strict=True):
        if act.dtype != dtype or act.device != exp.device or act.shape != exp.shape:
            return f"{name}: {act.dtype}/{act.device}/{tuple(act.shape)}"
        if dtype == torch.float32:
            exp, act = exp.view(torch.int32), act.view(torch.int32)
        if not torch.equal(exp, act):
            return f"{name}: values differ"
    return ""


@pytest.mark.parametrize("device", DEVICES)
def test_torch_backend_bitwise_equal_property(device):
    """
    Given 50,000 random sequences covering left padding, PAD holes, repeats, all-PAD, single items
    and full sequences
    When session_graph (per row) and batch_graph_torch build their graphs
    Then alias, A and nodes are bit-identical, chunk by chunk — the torch backend may only replace
    the python one if every output bit is the same (SPEC-PHASE-E E3).
    """
    # Arrange
    seqs, _ = _random_sequences()

    for start in range(0, PROP_N, CHUNK):
        chunk = seqs[start:start + CHUNK]
        expected = _reference(chunk, device)

        # Act
        actual = batch_graph_torch(torch.from_numpy(chunk).to(device))

        # Assert
        assert _graphs_differ(expected, actual) == "", f"chunk at {start}"


def _features(seqs: np.ndarray) -> dict[str, np.ndarray]:
    """Per-row structural features, read from the sequences themselves (not from the labels)."""
    nonpad = seqs != 0
    n_nonpad = nonpad.sum(1)
    after_item = np.maximum.accumulate(nonpad, axis=1)
    n_unique = np.array([len(set(row[row != 0].tolist())) for row in seqs])
    return {"full": n_nonpad == seqs.shape[1],
            "left_padding": (n_nonpad > 0) & (n_nonpad < seqs.shape[1]) & ~(after_item & ~nonpad).any(1),
            "pad_holes": (after_item & ~nonpad).any(1),
            "repeats": n_unique < n_nonpad,
            "all_pad": n_nonpad == 0,
            "single_item": n_nonpad == 1,
            "single_repeated": (n_unique == 1) & (n_nonpad >= 2)}


def test_random_sequences_cover_categories():
    # Act
    seqs, _ = _random_sequences()

    # Assert
    counts = {name: int(mask.sum()) for name, mask in _features(seqs).items()}
    assert all(n >= MIN_PER_CATEGORY for n in counts.values()), counts


DIV_MAX = PROP_L  # counts and sums in a graph of length L are integers in [0, L]


@pytest.mark.parametrize("device", DEVICES)
def test_division_table_bitwise(device):
    """
    Given every numerator a in [0, L] and denominator b in [1, L] (L = 20)
    When a / b is computed in float32 by numpy and by torch, both torch operands on the device
    Then the bit patterns are identical — every A entry is one such division, so this covers the
    double-rounding cases random samples can miss; a CPU-scalar divisor would let CUDA use a
    reciprocal multiply instead (plan review).
    """
    # Arrange
    a, b = np.meshgrid(np.arange(DIV_MAX + 1, dtype=np.float32), np.arange(1, DIV_MAX + 1, dtype=np.float32))
    expected = torch.from_numpy(a / b).view(torch.int32)

    # Act
    actual = torch.from_numpy(a).to(device) / torch.from_numpy(b).to(device)

    # Assert
    assert actual.dtype == torch.float32
    assert torch.equal(actual.cpu().view(torch.int32), expected)


@pytest.mark.parametrize("device", [pytest.param("cuda", id="cuda", marks=CUDA_SKIP)])
def test_torch_backend_bitwise_equal_under_autocast(device):
    """
    Given one chunk of the property sequences
    When batch_graph_torch runs inside torch.autocast("cuda"), as forward_gnn does during AMP training
    Then the graph is bit-identical to session_graph — autocast must not move any graph op to fp16.
    """
    # Arrange
    seqs, _ = _random_sequences()
    chunk = seqs[:CHUNK]
    expected = _reference(chunk, device)

    # Act
    with torch.autocast(device_type="cuda"):
        actual = batch_graph_torch(torch.from_numpy(chunk).to(device))

    # Assert
    assert _graphs_differ(expected, actual) == ""


EDGE_CASES = [(0, 0, 0, 0, 0), (0, 0, 0, 0, 5), (0, 0, 0, 5, 5), (1, 2, 3, 4, 5), (5, 0, 5, 0, 0)]


@pytest.mark.parametrize("seq", EDGE_CASES, ids=["all_pad", "single_item", "single_repeated", "full_unique",
                                                 "repeated_across_holes"])
def test_torch_backend_edge_cases(seq):
    # Arrange
    expected = _reference(np.array([seq]), "cpu")

    # Act
    actual = batch_graph_torch(torch.tensor([seq]))

    # Assert
    assert _graphs_differ(expected, actual) == ""
    assert torch.isfinite(actual[1]).all()


MUTANT_N = 5000  # of the property sequences; every mutant must be caught on these


def _mutant_session_graph(seq, mutation: str):
    """session_graph rewritten with one injected bug (mutation check of the comparator); "none" must
    reproduce session_graph exactly, so a caught mutant is caught for its bug, not for the rewrite."""
    L = len(seq)
    unique = list(dict.fromkeys(it for it in seq if it != 0))
    if mutation == "sorted_nodes":
        unique = sorted(unique)
    nnode = len(unique)
    node_of = {item: i for i, item in enumerate(unique)}
    nodes = np.zeros(L, dtype=np.int64)
    nodes[:nnode] = unique
    pad_alias = 0 if mutation == "pad_alias_zero" else nnode
    alias = np.array([node_of[it] if it != 0 else pad_alias for it in seq], dtype=np.int64)
    if mutation == "no_hole_links":
        pairs = [(u, v) for u, v in zip(seq[:-1], seq[1:]) if u != 0 and v != 0]
    else:
        no_pad = [it for it in seq if it != 0]
        pairs = list(zip(no_pad[:-1], no_pad[1:]))
    uA = np.zeros((nnode, nnode), dtype=np.float32)
    for u, v in pairs:
        uA[node_of[u], node_of[v]] += 1.0
    if mutation == "binary_edges":
        uA = np.minimum(uA, 1.0)
    sum_in, sum_out = uA.sum(axis=0), uA.sum(axis=1)
    if mutation != "no_zero_guard":
        sum_in[sum_in == 0] = 1
        sum_out[sum_out == 0] = 1
    A = np.zeros((L, 2 * L), dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        A[:nnode, :nnode] = (uA / sum_in).T
        A[:nnode, L:L + nnode] = uA / sum_out[:, None]
    return alias, A, nodes


def _mutant_batch(seqs: np.ndarray, mutation: str) -> tuple:
    graphs = [_mutant_session_graph(tuple(row), mutation) for row in seqs.tolist()]
    return tuple(torch.from_numpy(np.stack(part)) for part in zip(*graphs))


def test_mutant_harness_without_mutation_matches_reference():
    # Arrange
    seqs = _random_sequences()[0][:MUTANT_N]

    # Act
    unmutated = _mutant_batch(seqs, "none")

    # Assert
    assert _graphs_differ(_reference(seqs, "cpu"), unmutated) == ""


@pytest.mark.parametrize("mutation", ["pad_alias_zero", "binary_edges", "no_hole_links", "sorted_nodes",
                                      "no_zero_guard"])
def test_mutants_are_caught(mutation):
    """
    Given session_graph with one injected bug
    When its graphs for the property sequences are compared with the reference
    Then the comparator reports a difference — the property test can only prove bit identity if it
    would catch each of these plausible bugs (SPEC-PHASE-E E3 mutation check; CPU only, the
    comparator does not depend on the device).
    """
    # Arrange
    seqs = _random_sequences()[0][:MUTANT_N]

    # Act
    mutant = _mutant_batch(seqs, mutation)

    # Assert
    assert _graphs_differ(_reference(seqs, "cpu"), mutant) != ""


@pytest.mark.parametrize("backend", ["python", "torch"])
def test_batch_graph_dispatch_matches_reference(backend):
    # Arrange
    seqs = _random_sequences()[0][:CHUNK]

    # Act
    actual = batch_graph(torch.from_numpy(seqs), backend=backend)

    # Assert
    assert _graphs_differ(_reference(seqs, "cpu"), actual) == ""


def test_batch_graph_unknown_backend_rejected():
    # Act / Assert
    with pytest.raises(ValueError, match="graph_backend.*'numpy'"):
        batch_graph(torch.tensor([SHORT_LEFT_PADDED]), backend="numpy")


def test_cuda_opt_in_without_cuda_fails_loudly():
    """
    Given SIMDCL_CUDA_TESTS=1 on a machine where CUDA is unavailable
    When the CUDA gate is evaluated
    Then RuntimeError — otherwise the three CUDA tests are skipped and pytest exits 0, which reads
    like a passed CUDA proof (phase E review M5).
    """
    # Act / Assert
    with pytest.raises(RuntimeError, match="SIMDCL_CUDA_TESTS=1"):
        _cuda_tests_enabled(opted_in=True, cuda_available=False)


@pytest.mark.parametrize("opted_in, cuda_available, expected", [
    (False, False, False), (False, True, False), (True, True, True),
], ids=["off_no_cuda", "off_with_cuda", "on_with_cuda"])
def test_cuda_gate_runs_cuda_tests_only_when_opted_in(opted_in, cuda_available, expected):
    # Act / Assert
    assert _cuda_tests_enabled(opted_in=opted_in, cuda_available=cuda_available) is expected


def test_comparator_reports_missing_outputs():
    """
    Given an implementation that returns fewer than the three outputs (alias, A, nodes)
    When _graphs_differ compares it with the reference
    Then the difference is reported — zip would otherwise stop at the shorter tuple and call two
    matching outputs bit-identical (phase E review L13).
    """
    # Arrange
    seqs = np.array([SHORT_LEFT_PADDED], dtype=np.int64)
    expected = _reference(seqs, "cpu")

    # Act
    diff = _graphs_differ(expected, expected[:2])

    # Assert
    assert diff != ""


SMALL_WIDTHS = range(1, 7)  # 4**6 = 4,096 sequences at the widest
TINY_VOCAB = 4  # PAD 0 plus items 1-3: every pattern of holes, repeats and self-loops


@pytest.mark.parametrize("width", SMALL_WIDTHS)
def test_torch_backend_bitwise_equal_exhaustive_small_widths(width):
    """
    Given every sequence of the given width (1-6) over PAD and three items
    When batch_graph_torch builds the batch graph
    Then it is bit-identical to session_graph — widths 1 and 2 hit boundaries the L=20 property
    test never reaches: no transitions at all (pos[:-1] empty) and the first_pos clamp at L-1
    (phase E review M6).
    """
    # Arrange
    seqs = np.array(list(itertools.product(range(TINY_VOCAB), repeat=width)), dtype=np.int64)

    # Act
    actual = batch_graph_torch(torch.from_numpy(seqs))

    # Assert
    assert _graphs_differ(_reference(seqs, "cpu"), actual) == ""
