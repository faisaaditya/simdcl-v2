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
