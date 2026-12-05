"""CL weight schedule cl_lambda (B5), early stopping (notebook cell 13), Trainer CL branch
selection (phase B PLAN D4)."""

import pytest
import torch

import simdcl.train
from simdcl.models import SimDCLDualView
from simdcl.train import EarlyStopping, Trainer, cl_lambda

TOTAL = 30
WARMUP = 2
BASE = 0.1  # cl_weight, PLAN D6
AFTER_WARMUP = range(WARMUP + 1, TOTAL + 1)


@pytest.mark.parametrize("epoch", range(WARMUP + 1))
def test_cl_lambda_warmup_unchanged(epoch):
    # Act
    lam = cl_lambda(epoch, TOTAL, base=BASE, warmup=WARMUP)

    # Assert
    assert lam == pytest.approx(BASE * epoch / WARMUP)


@pytest.mark.parametrize("epoch", AFTER_WARMUP)
def test_cl_lambda_never_exceeds_base_after_warmup(epoch):
    """
    Given an epoch after warm-up
    When cl_lambda
    Then it is strictly below base — strict on purpose: the legacy rising schedule reaches
    exactly base at epoch = total and would pass with <= (B5).
    """
    # Act
    lam = cl_lambda(epoch, TOTAL, base=BASE, warmup=WARMUP)

    # Assert
    assert lam < BASE


def test_cl_lambda_decreases_monotonically_after_warmup():
    """
    Given epochs warmup..total
    When cl_lambda is evaluated for each
    Then every value is strictly smaller than the previous one — thesis §3.11 specifies
    warm-up + cosine *decay*; the legacy schedule rose again after warm-up (B5).
    """
    # Act
    lams = [cl_lambda(e, TOTAL, base=BASE, warmup=WARMUP) for e in range(WARMUP, TOTAL + 1)]

    # Assert
    assert all(later < earlier for earlier, later in zip(lams, lams[1:]))


def test_cl_lambda_reaches_zero_at_last_epoch():
    # Act
    lam = cl_lambda(TOTAL, TOTAL, base=BASE, warmup=WARMUP)

    # Assert
    assert lam == pytest.approx(0.0, abs=1e-12)


ALL_EPOCHS = range(TOTAL + 1)


def test_cl_lambda_decay_is_default():
    """
    Given epochs 0..total
    When cl_lambda is called without schedule and with schedule="decay"
    Then the values are identical — the default must stay the phase A (B5-fixed) schedule.
    """
    # Act
    default = [cl_lambda(e, TOTAL, BASE, WARMUP) for e in ALL_EPOCHS]
    decay = [cl_lambda(e, TOTAL, BASE, WARMUP, schedule="decay") for e in ALL_EPOCHS]

    # Assert
    assert default == decay


LEGACY_RISE = "legacy_rise"


def test_cl_lambda_legacy_rise():
    """
    Given schedule="legacy_rise"
    When cl_lambda is evaluated for epochs 0..total
    Then warm-up equals the default, values strictly rise after warm-up and reach base at
    epoch == total — the notebook's base·(1−cos(πx))/2 (cell 13), kept as an option to measure
    the B5 effect in phase C.
    """
    # Act
    legacy = [cl_lambda(e, TOTAL, BASE, WARMUP, schedule=LEGACY_RISE) for e in ALL_EPOCHS]
    default = [cl_lambda(e, TOTAL, BASE, WARMUP) for e in ALL_EPOCHS]

    # Assert
    assert legacy[: WARMUP + 1] == default[: WARMUP + 1]
    after = legacy[WARMUP + 1:]
    assert all(later > earlier for earlier, later in zip(after, after[1:]))
    assert legacy[TOTAL] == pytest.approx(BASE)


UNKNOWN_SCHEDULE = "x"


@pytest.mark.parametrize("epoch", [0, TOTAL], ids=["warmup", "after_warmup"])
def test_cl_lambda_unknown_schedule_raises(epoch):
    """
    Given an unknown schedule name
    When cl_lambda is called during or after warm-up
    Then ValueError — an unknown name silently falling back to "decay" is the same bug class as
    the B6 silent fallback (added after T3 review).
    """
    # Act / Assert
    with pytest.raises(ValueError, match="schedule"):
        cl_lambda(epoch, TOTAL, BASE, WARMUP, schedule=UNKNOWN_SCHEDULE)


PATIENCE = 2


def test_early_stopping_triggers_after_patience():
    # Arrange
    es = EarlyStopping(patience=PATIENCE)

    # Act
    flags = [es(score) for score in (0.1, 0.1, 0.1)]

    # Assert: first score sets best, then PATIENCE non-improving scores stop training
    assert flags == [False, False, True]


def test_early_stopping_resets_on_improvement():
    # Arrange
    es = EarlyStopping(patience=PATIENCE)

    # Act
    flags = [es(score) for score in (0.1, 0.1, 0.2, 0.2)]

    # Assert
    assert flags == [False, False, False, False]


CPU = torch.device("cpu")
N_ITEMS = 41
STEP_SEQ = [[0, 0, 1, 2, 3], [0, 4, 5, 6, 7], [1, 2, 3, 4, 5], [0, 0, 0, 8, 9],
            [0, 0, 10, 11, 12], [0, 13, 14, 15, 16], [17, 18, 19, 20, 21], [0, 0, 0, 22, 23]]
STEP_TGT = [4, 8, 6, 10, 13, 17, 22, 24]
FIRST_EPOCH = 1
PRESETS = {
    "trm_only": {"variant": "trm_only", "cl_weight": 0, "lambda_gnn": 0},
    "gnn_only": {"variant": "gnn_only", "cl_weight": 0, "lambda_trm": 0},
    "simdcl_single": {"variant": "simdcl_single", "lambda_trm": 1.0, "lambda_gnn": 0},
    "dualview_no_cl": {"cl_weight": 0},
    "cl_gnn_only": {"lambda_trm": 0, "lambda_gnn": 1.0},
}


@pytest.fixture
def call_counts(monkeypatch):
    """Counts calls of the augment and goaa functions the Trainer uses (behavior unchanged)."""
    counts = {"augment": 0, "goaa": 0}
    for name in counts:
        original = getattr(simdcl.train, name)

        def counting(*args, _name=name, _original=original, **kwargs):
            counts[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(simdcl.train, name, counting)
    return counts


def _train_step(cfg, epoch=FIRST_EPOCH):
    torch.manual_seed(0)
    model = SimDCLDualView(n_items=N_ITEMS, cfg=cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    trainer = Trainer(model, optimizer, scaler, cfg, CPU)
    return trainer.train_step(torch.tensor(STEP_SEQ), torch.tensor(STEP_TGT), epoch)


@pytest.mark.parametrize("preset", ["trm_only", "gnn_only", "dualview_no_cl"])
def test_no_cl_configs_skip_augment_and_goaa(tiny_cfg, call_counts, preset):
    """
    Given a config whose static CL weights are all zero (trm_only, gnn_only, dualview_full with
    cl_weight=0)
    When one train_step runs
    Then neither augment nor GOAA is called and both CL terms are 0 — the work would be
    multiplied by 0 anyway, and single-branch variants have no second branch to encode (D4).
    """
    # Act
    out = _train_step(tiny_cfg.with_overrides(**PRESETS[preset]))

    # Assert
    assert call_counts == {"augment": 0, "goaa": 0}
    assert out["cl_trm"] == 0.0
    assert out["cl_gnn"] == 0.0


ONE_CALL = 1


def test_cl_gnn_only_skips_goaa(tiny_cfg, call_counts):
    """
    Given dualview_full with lambda_trm=0, lambda_gnn=1 (cl_gnn_only ablation)
    When one train_step runs
    Then augment is called once, GOAA never (it only serves the TRM view) and cl_gnn > 0 (D4).
    """
    # Act
    out = _train_step(tiny_cfg.with_overrides(**PRESETS["cl_gnn_only"]))

    # Assert
    assert call_counts == {"augment": ONE_CALL, "goaa": 0}
    assert out["cl_gnn"] > 0.0


def test_skip_uses_static_weight_not_epoch_lambda(tiny_cfg, call_counts):
    """
    Given dualview_full defaults with 30 epochs (warm-up 2)
    When train_step runs at epoch 30, where the decaying λ_CL is 0 (B5)
    Then GOAA is still called — the skip decision uses the static weights only, so the RNG
    stream does not change at the last epoch (D4).
    """
    # Arrange
    cfg = tiny_cfg.with_overrides(epochs=TOTAL)

    # Act
    out = _train_step(cfg, epoch=TOTAL)

    # Assert
    assert out["lambda_cl"] == 0.0  # setup check: epoch 30 really has λ_CL = 0
    assert call_counts["goaa"] == ONE_CALL


def test_simdcl_single_trains_trm_cl_only(tiny_cfg, call_counts):
    # Act
    out = _train_step(tiny_cfg.with_overrides(**PRESETS["simdcl_single"]))

    # Assert
    assert call_counts["goaa"] == ONE_CALL
    assert out["cl_trm"] > 0.0
    assert out["cl_gnn"] == 0.0
