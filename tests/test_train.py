"""CL weight schedule cl_lambda (B5) and early stopping (notebook cell 13)."""

import pytest

from simdcl.train import EarlyStopping, cl_lambda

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
