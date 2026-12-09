"""Legacy (notebook) B1/B4 code paths: verbatim port in simdcl.legacy vs the notebook itself (phase C2 P3, D9).

The notebook functions are looked up by name in every code cell of legacy/fullcodeskripso.ipynb
and executed as extracted FunctionDef nodes only (never whole cells, which also load data), so the
comparison is independent of the port.
"""

import ast
import json
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
import torch

from simdcl.graph import session_graph
from simdcl.legacy import legacy_build_session_graph, legacy_last_nonzero, legacy_session_graph
from simdcl.models import last_nonzero

NOTEBOOK = Path(__file__).resolve().parents[1] / "legacy" / "fullcodeskripso.ipynb"
IPYTHON_MAGIC_PREFIXES = ("!", "%")


def _strip_magic(source: str) -> str:
    return "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(IPYTHON_MAGIC_PREFIXES))


def _notebook_function(name: str, nb_path: Path = NOTEBOOK) -> ast.FunctionDef:
    """The FunctionDef called `name` (methods included) from the notebook's code cells.

    IPython magic lines (`!pip`, `%time`) are dropped before parsing; cells that still fail to parse
    are listed in the "not found" error. Cell numbers are 0-based indices into nb["cells"].
    Several identical definitions (cells 5 and 8 both define last_nonzero) resolve to one; differing
    ones raise LookupError naming the cells.
    """
    cells = json.loads(Path(nb_path).read_text())["cells"]
    found: dict[str, list[int]] = {}
    nodes: dict[str, ast.FunctionDef] = {}
    unparsable = []
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "code":
            continue
        try:
            tree = ast.parse(_strip_magic("".join(cell["source"])))
        except SyntaxError:
            unparsable.append(index)
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == name:
                source = ast.unparse(node)
                found.setdefault(source, []).append(index)
                nodes.setdefault(source, node)
    if not found:
        raise LookupError(f"{name}: not found in {nb_path}; cells that failed to parse: {unparsable}")
    if len(found) > 1:
        raise LookupError(f"{name}: differing definitions in cells {sorted(sum(found.values(), []))}")
    return next(iter(nodes.values()))


def _notebook_callable(name: str):
    """Execute only the extracted FunctionDef (decorators dropped) with np / torch / lru_cache in scope."""
    node = _notebook_function(name)
    node.decorator_list = []
    namespace = {"np": np, "torch": torch, "lru_cache": lru_cache}
    exec(compile(ast.Module(body=[node], type_ignores=[]), f"<notebook:{name}>", "exec"), namespace)
    return namespace[name]


def _write_notebook(path: Path, *cell_sources: str) -> Path:
    cells = [{"cell_type": "code", "source": source, "metadata": {}, "outputs": [], "execution_count": None}
             for source in cell_sources]
    path.write_text(json.dumps({"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}))
    return path


MISSING_NAME = "no_such_function"
UNPARSABLE_CELL = "def (:\n"
UNPARSABLE_INDEX = 1


def test_notebook_lookup_fails_when_missing(tmp_path):
    """
    Given a notebook whose cell 1 does not parse even after magic lines are dropped
    When a function name that is defined nowhere is looked up
    Then LookupError says "not found" and lists cell 1, so a target hidden in a broken cell is not
    silently reported as absent (phase C2 D9).
    """
    # Arrange
    nb = _write_notebook(tmp_path / "nb.ipynb", "x = 1\n", UNPARSABLE_CELL)

    # Act / Assert
    with pytest.raises(LookupError, match=rf"not found.*\[{UNPARSABLE_INDEX}\]"):
        _notebook_function(MISSING_NAME, nb)


def test_notebook_lookup_fails_on_differing_duplicates(tmp_path):
    # Arrange
    nb = _write_notebook(tmp_path / "nb.ipynb", "def f():\n    return 1\n", "def f():\n    return 2\n")

    # Act / Assert
    with pytest.raises(LookupError, match=r"differing definitions in cells \[0, 1\]"):
        _notebook_function("f", nb)


def test_notebook_lookup_accepts_identical_duplicates():
    """
    Given the repo notebook, where cells 5 and 8 both define last_nonzero
    When last_nonzero is looked up
    Then one definition is returned — the duplicate data-loading cell must not block the port check.
    """
    # Act
    node = _notebook_function("last_nonzero")

    # Assert
    assert node.name == "last_nonzero"


def test_notebook_lookup_strips_ipython_magic(tmp_path):
    # Arrange
    nb = _write_notebook(tmp_path / "nb.ipynb", "!pip install x\n%time y = 1\ndef g():\n    return 3\n")

    # Act
    node = _notebook_function("g", nb)

    # Assert
    assert node.name == "g"


LEGACY_FUNCTIONS = ("last_nonzero", "_cached_graph", "build_session_graph")


@pytest.mark.parametrize("name", LEGACY_FUNCTIONS)
def test_real_notebook_resolves_all_legacy_functions(name):
    """
    Given the repo notebook (cells 1 and 18 contain `!pip` lines that are not Python)
    When each legacy function is looked up by name
    Then it resolves — the IPython magic lines must not stop the parser (plan review finding).
    """
    # Act
    node = _notebook_function(name)

    # Assert
    assert node.name == name


SEQ_FIXTURES = {
    "left_pad": [0, 0, 5, 6],
    "hole": [5, 0, 6, 0],
    "repeat": [5, 6, 5, 7],
    "single": [0, 0, 0, 5],
    "all_pad": [0, 0, 0, 0],
    "full": [5, 6, 7, 8],
}
HIDDEN_DIM = 3
HIDDEN_SEED = 0


def _hidden(batch: int, length: int):
    return torch.randn(batch, length, HIDDEN_DIM, generator=torch.Generator().manual_seed(HIDDEN_SEED))


@pytest.mark.parametrize("seq", list(SEQ_FIXTURES.values()), ids=list(SEQ_FIXTURES))
def test_legacy_last_nonzero_matches_notebook(seq):
    # Arrange
    seq_t = torch.tensor([seq])
    hidden = _hidden(1, len(seq))

    # Act
    ported = legacy_last_nonzero(hidden, seq_t)

    # Assert
    assert torch.equal(ported, _notebook_callable("last_nonzero")(hidden, seq_t))


@pytest.mark.parametrize("seq", list(SEQ_FIXTURES.values()), ids=list(SEQ_FIXTURES))
def test_legacy_session_graph_matches_notebook(seq):
    # Act
    ported = legacy_session_graph(tuple(seq))

    # Assert
    assert np.array_equal(ported, _notebook_callable("_cached_graph")(tuple(seq)))


def test_legacy_build_session_graph_matches_notebook():
    """
    Given a batch of all fixture sequences
    When the notebook's build_session_graph runs with a stub self whose _cached_graph is the
    notebook's own (not simdcl.legacy's)
    Then legacy_build_session_graph returns the same tensor — the comparison never goes through
    the port (phase C2 D9).
    """
    # Arrange
    batch = torch.tensor(list(SEQ_FIXTURES.values()))
    notebook_self = types.SimpleNamespace(_cached_graph=_notebook_callable("_cached_graph"))

    # Act
    ported = legacy_build_session_graph(batch)

    # Assert
    assert torch.equal(ported, _notebook_callable("build_session_graph")(notebook_self, batch))


@pytest.mark.parametrize("seq", [SEQ_FIXTURES["left_pad"], SEQ_FIXTURES["hole"]], ids=["left_pad", "hole"])
def test_legacy_last_nonzero_differs_from_fixed(seq):
    """
    Given a left-padded sequence or one with a PAD hole
    When legacy_last_nonzero and the fixed last_nonzero read the same hidden states
    Then they pick different positions — the legacy flag really reproduces B4 (mutation check).
    """
    # Arrange
    seq_t = torch.tensor([seq])
    hidden = _hidden(1, len(seq))

    # Act / Assert
    assert not torch.equal(legacy_last_nonzero(hidden, seq_t), last_nonzero(hidden, seq_t))


@pytest.mark.parametrize("seq", [SEQ_FIXTURES["left_pad"], SEQ_FIXTURES["repeat"]], ids=["left_pad", "repeat"])
def test_legacy_session_graph_differs_from_fixed(seq):
    """
    Given a left-padded sequence or one with a repeated item
    When the legacy and fixed session graphs are built
    Then their adjacency matrices differ — the legacy flag really reproduces B1 (mutation check).
    """
    # Act
    _, fixed_A, _ = session_graph(tuple(seq))

    # Assert
    assert not np.array_equal(legacy_session_graph(tuple(seq)), fixed_A)
