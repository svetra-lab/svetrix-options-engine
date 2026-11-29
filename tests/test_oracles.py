"""Our Black-76 against two independent libraries: vollib (py_vollib's successor) and QuantLib."""

import warnings

import numpy as np
import pytest
import QuantLib as ql
from vollib.black import black as vol_black
from vollib.black.greeks.analytical import delta as vol_delta
from vollib.black.greeks.analytical import gamma as vol_gamma
from vollib.black.greeks.analytical import rho as vol_rho
from vollib.black.greeks.analytical import theta as vol_theta
from vollib.black.greeks.analytical import vega as vol_vega
from vollib.black.implied_volatility import implied_volatility as vol_iv

from svetrix_options_engine import black76 as b
from svetrix_options_engine.implied_vol import implied_vol


def grid():
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(300):
        f = float(rng.uniform(15000, 30000))
        k = float(f * rng.uniform(0.85, 1.15))
        t = float(rng.uniform(0.001, 1.0))
        s = float(rng.uniform(0.05, 0.9))
        r = float(rng.uniform(0.0, 0.1))
        flag = "c" if rng.random() < 0.5 else "p"
        rows.append((f, k, t, s, r, flag))
    return rows


GRID = grid()


@pytest.mark.parametrize(("f", "k", "t", "s", "r", "flag"), GRID[:150])
def test_price_matches_vollib(f, k, t, s, r, flag):
    ours = b.price(f, k, t, s, r, flag)
    theirs = vol_black(flag, f, k, t, r, s)
    assert ours == pytest.approx(theirs, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize(("f", "k", "t", "s", "r", "flag"), GRID[:150])
def test_greeks_match_vollib_after_unit_conversion(f, k, t, s, r, flag):
    g = b.greeks(f, k, t, s, r, flag)
    assert g.delta == pytest.approx(vol_delta(flag, f, k, t, r, s), rel=1e-8, abs=1e-12)
    assert g.gamma == pytest.approx(vol_gamma(flag, f, k, t, r, s), rel=1e-8, abs=1e-14)
    assert g.vega / 100 == pytest.approx(vol_vega(flag, f, k, t, r, s), rel=1e-8, abs=1e-10)
    assert g.theta / 365 == pytest.approx(vol_theta(flag, f, k, t, r, s), rel=1e-7, abs=1e-8)
    assert g.rho / 100 == pytest.approx(vol_rho(flag, f, k, t, r, s), rel=1e-8, abs=1e-10)


@pytest.mark.parametrize(("f", "k", "t", "s", "r", "flag"), GRID[150:])
def test_price_matches_quantlib(f, k, t, s, r, flag):
    kind = ql.Option.Call if flag == "c" else ql.Option.Put
    discount = float(np.exp(-r * t))
    theirs = ql.blackFormula(kind, k, f, s * np.sqrt(t), discount)
    assert b.price(f, k, t, s, r, flag) == pytest.approx(theirs, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize(("f", "k", "t", "s", "r", "flag"), GRID[150:])
def test_implied_vol_matches_vollib_where_well_conditioned(f, k, t, s, r, flag):
    price = b.price(f, k, t, s, r, flag)
    if b.vega(f, k, t, s, r, "c" if flag == "c" else "p") < 1.0:
        pytest.skip("price insensitive to volatility here")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        theirs = vol_iv(price, f, k, r, t, flag)
    assert implied_vol(price, f, k, t, r, flag) == pytest.approx(theirs, abs=1e-7)
    assert implied_vol(price, f, k, t, r, flag) == pytest.approx(s, abs=1e-7)
