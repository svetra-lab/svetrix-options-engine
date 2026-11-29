import math

import numpy as np
import pytest

from svetrix_options_engine import black76 as b
from svetrix_options_engine.forward import forward_from_parity

T, R = 7 / 365, 0.065
STRIKES = np.arange(24000.0, 26001.0, 50.0)


def chain(forward, sigma=0.15):
    calls = b.price(forward, STRIKES, T, sigma, R, "CE")
    puts = b.price(forward, STRIKES, T, sigma, R, "PE")
    return calls, puts


@pytest.mark.parametrize("forward", [24380.0, 25012.5, 25607.3])
def test_recovers_the_forward_from_clean_prices(forward):
    calls, puts = chain(forward)
    est = forward_from_parity(STRIKES, calls, puts, T, R)
    assert est.forward == pytest.approx(forward, abs=1e-6) and est.spread < 1e-6 and est.used == 5


def test_one_bad_quote_does_not_move_the_median():
    calls, puts = chain(25000.0)
    near = int(np.argmin(np.abs(calls - puts)))
    calls[near] *= 1.5  # a wildly wrong call price at the most central strike
    est = forward_from_parity(STRIKES, calls, puts, T, R, nearest=5)
    assert abs(est.forward - 25000.0) < 60.0  # still sensible, and it did not use one value


def test_strikes_without_both_prices_are_ignored():
    calls, puts = chain(25000.0)
    calls[10] = np.nan
    puts[20] = 0.0
    est = forward_from_parity(STRIKES, calls, puts, T, R)
    assert est.forward == pytest.approx(25000.0, abs=1e-6)


def test_input_validation():
    calls, puts = chain(25000.0)
    with pytest.raises(ValueError):
        forward_from_parity(STRIKES, calls[:-1], puts, T, R)
    with pytest.raises(ValueError):
        forward_from_parity(STRIKES, np.zeros_like(calls), puts, T, R)
    with pytest.raises(ValueError):
        forward_from_parity(STRIKES, calls, puts, -1.0, R)
    assert math.isfinite(forward_from_parity(STRIKES, calls, puts, 0.0, R).forward)
