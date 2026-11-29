import math
import time

import numpy as np
import pytest

from svetrix_options_engine import black76 as b
from svetrix_options_engine.implied_vol import implied_vol

F, T, R = 25000.0, 7 / 365, 0.065


@pytest.mark.parametrize("cp", ["CE", "PE"])
@pytest.mark.parametrize("sigma", [0.05, 0.12, 0.15, 0.30, 0.80, 2.0])
@pytest.mark.parametrize("moneyness", [0.9, 0.97, 1.0, 1.03, 1.1])
def test_round_trip(cp, sigma, moneyness):
    k = F * moneyness
    p = b.price(F, k, T, sigma, R, cp)
    intrinsic = math.exp(-R * T) * max((F - k) * (1 if cp == "CE" else -1), 0.0)
    if p - intrinsic < 1e-3 or b.vega(F, k, T, sigma, R, cp) < 1e-3:
        pytest.skip("price carries almost no information about volatility here")
    assert implied_vol(p, F, k, T, R, cp) == pytest.approx(sigma, abs=1e-8)


def test_a_whole_chain_solves_at_once():
    strikes = np.arange(23000.0, 27001.0, 50.0)
    sigmas = 0.14 + 0.00002 * (strikes - F) ** 2 / 100
    prices = b.price(F, strikes, T, sigmas, R, "CE")
    out = implied_vol(prices, F, strikes, T, R, "CE")
    mask = b.vega(F, strikes, T, sigmas, R, "CE") > 1e-3
    assert np.allclose(out[mask], sigmas[mask], atol=1e-8)


def test_no_solution_gives_nan_not_a_guess():
    k = 25000.0
    df = math.exp(-R * T)
    assert math.isnan(implied_vol(0.0, F, k, T, R, "CE"))  # no value at all
    assert math.isnan(implied_vol(df * F, F, k, T, R, "CE"))  # at the upper bound
    assert math.isnan(implied_vol(df * F * 1.01, F, k, T, R, "CE"))  # above it
    assert math.isnan(implied_vol(df * k * 1.01, F, k, T, R, "PE"))  # above the put bound
    assert math.isnan(implied_vol(df * (F - 24000.0), F, 24000.0, T, R, "CE"))  # exactly intrinsic
    assert math.isnan(implied_vol(10.0, F, 24000.0, T, R, "CE"))  # below intrinsic
    assert math.isnan(implied_vol(100.0, F, k, 0.0, R, "CE"))  # no time left
    assert math.isnan(implied_vol(float("nan"), F, k, T, R, "CE"))
    assert math.isnan(implied_vol(1e12 * 0 + 1e-12, F, 30000.0, T, R, "CE"))  # no usable time value


def test_volatility_above_the_cap_is_not_reported():
    p = b.price(F, 25000.0, T, 7.0, R, "CE")
    assert math.isnan(implied_vol(p, F, 25000.0, T, R, "CE", vol_hi=5.0))
    assert implied_vol(p, F, 25000.0, T, R, "CE", vol_hi=10.0) == pytest.approx(7.0, abs=1e-8)


def test_mixed_array_marks_only_the_bad_entries():
    prices = np.array([b.price(F, 25000.0, T, 0.2, R, "CE"), 0.0, 100.0])
    out = implied_vol(prices, F, 25000.0, T, R, "CE")
    assert out[0] == pytest.approx(0.2, abs=1e-9) and math.isnan(out[1]) and np.isfinite(out[2])


def test_speed_and_accuracy_on_a_large_random_set():
    rng = np.random.default_rng(7)
    n = 100_000
    f = rng.uniform(20000, 30000, n)
    k = f * rng.uniform(0.9, 1.1, n)
    t = rng.uniform(60 / 525600, 0.5, n)
    s = rng.uniform(0.05, 1.2, n)
    cp = rng.choice([1.0, -1.0], n)
    p = b.price(f, k, t, s, R, cp)
    start = time.perf_counter()
    iv = implied_vol(p, f, k, t, R, cp)
    elapsed = time.perf_counter() - start
    good = np.isfinite(iv)
    assert good.mean() > 0.98 and elapsed < 5.0
    well_conditioned = good & (b.vega(f, k, t, s, R, cp) > 1.0)
    assert np.abs(iv[well_conditioned] - s[well_conditioned]).max() < 1e-7
    reproduced = b.price(f[good], k[good], t[good], iv[good], R, cp[good])
    assert np.allclose(reproduced, p[good], rtol=1e-9, atol=1e-9)
