import math

import numpy as np
import pytest

from svetrix_options_engine import black76 as b

F, K, T, S, R = 25000.0, 25000.0, 0.02, 0.15, 0.065


def test_known_answer_at_the_money():
    # Hand check: d1 = 0.5 * 0.15 * sqrt(0.02) = 0.010607, price = df * F * (2N(d1) - 1).
    d1 = 0.5 * S * math.sqrt(T)
    n = 0.5 * (1 + math.erf(d1 / math.sqrt(2)))
    expected = math.exp(-R * T) * F * (2 * n - 1)
    assert b.price(F, K, T, S, R, "CE") == pytest.approx(expected, rel=1e-13)
    assert b.price(F, K, T, S, R, "PE") == pytest.approx(expected, rel=1e-13)  # ATM forward: equal


@pytest.mark.parametrize("strike", [23000, 24500, 25000, 25500, 27000])
def test_put_call_parity(strike):
    c = b.price(F, strike, T, S, R, "CE")
    p = b.price(F, strike, T, S, R, "PE")
    assert c - p == pytest.approx(math.exp(-R * T) * (F - strike), abs=1e-9)


def test_price_increases_with_volatility_and_stays_within_bounds():
    vols = np.linspace(0.01, 1.5, 50)
    calls = b.price(F, 25500.0, T, vols, R, "CE")
    assert np.all(np.diff(calls) > 0)
    df = math.exp(-R * T)
    assert np.all(calls >= df * max(F - 25500.0, 0.0)) and np.all(calls < df * F)


def test_calls_fall_and_puts_rise_with_strike():
    strikes = np.arange(24000.0, 26000.0, 50.0)
    assert np.all(np.diff(b.price(F, strikes, T, S, R, "CE")) < 0)
    assert np.all(np.diff(b.price(F, strikes, T, S, R, "PE")) > 0)


def test_zero_time_or_zero_vol_is_discounted_intrinsic():
    assert b.price(26000.0, K, 0.0, S, R, "CE") == pytest.approx(1000.0)
    assert b.price(24000.0, K, 0.0, S, R, "CE") == 0.0
    assert b.price(24000.0, K, 0.0, S, R, "PE") == pytest.approx(1000.0)
    df = math.exp(-R * T)
    assert b.price(26000.0, K, T, 0.0, R, "CE") == pytest.approx(df * 1000.0)


def test_greeks_match_finite_differences():
    hv, ht, hr = 1e-5, 1e-6, 1e-6
    g = b.greeks(F, 25200.0, T, S, R, "CE")
    up = b.price(F + 1.0, 25200.0, T, S, R, "CE")
    dn = b.price(F - 1.0, 25200.0, T, S, R, "CE")
    assert g.delta == pytest.approx((up - dn) / 2.0, rel=1e-6)
    d_up = b.greeks(F + 1.0, 25200.0, T, S, R, "CE").delta
    d_dn = b.greeks(F - 1.0, 25200.0, T, S, R, "CE").delta
    assert g.gamma == pytest.approx((d_up - d_dn) / 2.0, rel=1e-5)
    vup = b.price(F, 25200.0, T, S + hv, R, "CE")
    vdn = b.price(F, 25200.0, T, S - hv, R, "CE")
    assert g.vega == pytest.approx((vup - vdn) / (2 * hv), rel=1e-6)
    t_up = b.price(F, 25200.0, T + ht, S, R, "CE")
    t_dn = b.price(F, 25200.0, T - ht, S, R, "CE")
    assert g.theta == pytest.approx(-(t_up - t_dn) / (2 * ht), rel=1e-5)
    r_up = b.price(F, 25200.0, T, S, R + hr, "CE")
    r_dn = b.price(F, 25200.0, T, S, R - hr, "CE")
    assert g.rho == pytest.approx((r_up - r_dn) / (2 * hr), rel=1e-5)


def test_greek_signs_and_symmetry():
    c = b.greeks(F, 25200.0, T, S, R, "CE")
    p = b.greeks(F, 25200.0, T, S, R, "PE")
    assert 0 < c.delta < 1 and -1 < p.delta < 0
    assert c.delta - p.delta == pytest.approx(math.exp(-R * T), rel=1e-12)  # call minus put delta
    assert c.gamma == pytest.approx(p.gamma) and c.vega == pytest.approx(p.vega)
    assert c.gamma > 0 and c.vega > 0


def test_greeks_at_the_limits_are_finite():
    g = b.greeks(26000.0, K, 0.0, S, R, "CE")
    assert g.delta == pytest.approx(1.0) and g.gamma == 0 and g.vega == 0
    g = b.greeks(24000.0, K, 0.0, S, R, "CE")
    assert g.delta == 0.0
    g = b.greeks(24000.0, K, 0.0, S, R, "PE")
    assert g.delta == pytest.approx(-1.0)


def test_arrays_broadcast_and_scalars_return_floats():
    strikes = np.array([24900.0, 25000.0, 25100.0])
    out = b.price(F, strikes, T, S, R, np.array(["CE", "PE", "CE"]))
    assert out.shape == (3,)
    assert isinstance(b.price(F, K, T, S, R, "CE"), float)
    assert b.price(F, strikes[:, None], T, np.array([0.1, 0.2]), R, 1).shape == (3, 2)


@pytest.mark.parametrize(
    "bad",
    [
        dict(F=-1.0),
        dict(F=0.0),
        dict(K=-5.0),
        dict(T=-0.1),
        dict(sigma=-0.1),
        dict(F=float("nan")),
        dict(T=float("inf")),
        dict(r=float("nan")),
    ],
)
def test_invalid_inputs_raise(bad):
    args = dict(F=F, K=K, T=T, sigma=S, r=R) | bad
    with pytest.raises(ValueError):
        b.price(args["F"], args["K"], args["T"], args["sigma"], args["r"], "CE")


@pytest.mark.parametrize("bad", ["X", "CALLS", 2, 0, "ce2"])
def test_invalid_option_types_raise(bad):
    with pytest.raises(ValueError):
        b.price(F, K, T, S, R, bad)


@pytest.mark.parametrize("label", ["c", "C", "CE", "call", "CALL"])
def test_call_labels(label):
    assert b.price(F, K, T, S, R, label) == b.price(F, K, T, S, R, 1)


@pytest.mark.parametrize("label", ["p", "P", "PE", "put", "PUT"])
def test_put_labels(label):
    assert b.price(F, K, T, S, R, label) == b.price(F, K, T, S, R, -1)
