"""Black-76 pricing and Greeks for European options on a forward.

Conventions (ADR-009):
- ``F`` is the forward price, ``K`` the strike, ``T`` the time to expiry in years, ``sigma`` the
  volatility as a fraction (0.15 means 15 percent) and ``r`` the continuously compounded discount
  rate. ``cp`` is +1 for a call and -1 for a put (or ``"CE"``, ``"PE"``, ``"c"``, ``"p"``).
- Prices are discounted: ``exp(-rT)`` multiplies the undiscounted Black formula.
- Greeks are raw analytic values with the forward held fixed: ``vega`` is per 1.00 of volatility,
  ``theta`` per year, ``rho`` per 1.00 of rate, ``delta`` is the forward delta
  ``exp(-rT) * cp * N(cp * d1)``. For desk units use ``vega / 100`` per volatility point and
  ``theta / 365`` per calendar day.
- Every function accepts scalars or NumPy arrays and broadcasts. Scalars in, floats out.
- Invalid inputs raise ``ValueError``. At ``T == 0`` or ``sigma == 0`` the option is worth its
  discounted intrinsic value and the Greeks are the limiting values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr

_SQRT_2PI = np.sqrt(2.0 * np.pi)


def to_cp(option: ArrayLike | str) -> NDArray[np.float64]:
    """Turn option-type labels or signs into an array of +1.0 (call) and -1.0 (put)."""
    arr = np.asarray(option)
    if arr.dtype.kind in "US" or arr.dtype == object:
        upper = np.char.upper(arr.astype(str))
        calls = np.isin(upper, ("C", "CE", "CALL"))
        puts = np.isin(upper, ("P", "PE", "PUT"))
        if not np.all(calls | puts):
            raise ValueError("option type must be C, CE, CALL, P, PE or PUT")
        return np.where(calls, 1.0, -1.0)
    signs = arr.astype(float)
    if not np.all((signs == 1.0) | (signs == -1.0)):
        raise ValueError("cp must be +1 (call) or -1 (put)")
    return signs


def _prepare(F, K, T, sigma, r, cp):
    arrays = [np.asarray(x, dtype=float) for x in (F, K, T, sigma, r)]
    f, k, t, s, rate = np.broadcast_arrays(*arrays)
    sign = np.broadcast_to(to_cp(cp), f.shape)
    if not (np.all(np.isfinite(f)) and np.all(np.isfinite(k)) and np.all(np.isfinite(t))):
        raise ValueError("F, K and T must be finite")
    if not (np.all(np.isfinite(s)) and np.all(np.isfinite(rate))):
        raise ValueError("sigma and r must be finite")
    if np.any(f <= 0) or np.any(k <= 0):
        raise ValueError("F and K must be positive")
    if np.any(t < 0) or np.any(s < 0):
        raise ValueError("T and sigma must not be negative")
    return f, k, t, s, rate, sign


def _out(x: NDArray[np.float64]):
    return float(x) if x.ndim == 0 else x


def _d1_d2(f, k, t, s):
    sd = s * np.sqrt(t)
    live = sd > 0.0
    safe = np.where(live, sd, 1.0)
    d1 = np.where(live, (np.log(f / k) + 0.5 * sd * sd) / safe, 0.0)
    return d1, d1 - sd, sd, live


def price(F, K, T, sigma, r, cp):
    """Discounted Black-76 option price."""
    f, k, t, s, rate, sign = _prepare(F, K, T, sigma, r, cp)
    df = np.exp(-rate * t)
    d1, d2, _, live = _d1_d2(f, k, t, s)
    value = df * sign * (f * ndtr(sign * d1) - k * ndtr(sign * d2))
    intrinsic = df * np.maximum(sign * (f - k), 0.0)
    return _out(np.where(live, value, intrinsic))


@dataclass(frozen=True)
class Greeks:
    delta: float | NDArray[np.float64]
    gamma: float | NDArray[np.float64]
    vega: float | NDArray[np.float64]
    theta: float | NDArray[np.float64]
    rho: float | NDArray[np.float64]


def greeks(F, K, T, sigma, r, cp) -> Greeks:
    """All Greeks at once. Units are in the module docstring."""
    f, k, t, s, rate, sign = _prepare(F, K, T, sigma, r, cp)
    df = np.exp(-rate * t)
    d1, d2, sd, live = _d1_d2(f, k, t, s)
    pdf = np.exp(-0.5 * d1 * d1) / _SQRT_2PI
    sqrt_t = np.sqrt(t)
    safe_sd = np.where(live, sd, 1.0)
    safe_sqrt_t = np.where(sqrt_t > 0, sqrt_t, 1.0)

    live_delta = df * sign * ndtr(sign * d1)
    dead_delta = df * sign * (sign * (f - k) > 0)
    delta = np.where(live, live_delta, dead_delta)
    gamma = np.where(live, df * pdf / (f * safe_sd), 0.0)
    vega = np.where(live, f * df * pdf * sqrt_t, 0.0)

    value = df * sign * (f * ndtr(sign * d1) - k * ndtr(sign * d2))
    intrinsic = df * np.maximum(sign * (f - k), 0.0)
    pv = np.where(live, value, intrinsic)
    theta = np.where(live, rate * pv - f * df * pdf * s / (2.0 * safe_sqrt_t), rate * pv)
    rho = -t * pv
    return Greeks(_out(delta), _out(gamma), _out(vega), _out(theta), _out(rho))


def delta(F, K, T, sigma, r, cp):
    return greeks(F, K, T, sigma, r, cp).delta


def gamma(F, K, T, sigma, r, cp):
    return greeks(F, K, T, sigma, r, cp).gamma


def vega(F, K, T, sigma, r, cp):
    return greeks(F, K, T, sigma, r, cp).vega


def theta(F, K, T, sigma, r, cp):
    return greeks(F, K, T, sigma, r, cp).theta


def rho(F, K, T, sigma, r, cp):
    return greeks(F, K, T, sigma, r, cp).rho
