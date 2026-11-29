"""Implied volatility for Black-76, vectorised, with no guessing.

A safeguarded Newton solver: Newton steps on vega, kept inside a bracket that shrinks every
iteration, with bisection whenever a Newton step would leave the bracket. A whole option chain
solves in one call.

Where no volatility exists, the answer is ``nan``, never a made-up number. That covers a price
below discounted intrinsic value, at or above the upper bound (``exp(-rT) * F`` for a call and
``exp(-rT) * K`` for a put), a price with no time value, zero time to expiry, and a price that
would need a volatility above ``vol_hi``.
"""

from __future__ import annotations

import numpy as np

from svetrix_options_engine.black76 import _out, _prepare, price, vega


def implied_vol(
    option_price,
    F,
    K,
    T,
    r,
    cp,
    *,
    tol: float = 1e-12,
    max_iter: int = 100,
    vol_lo: float = 1e-6,
    vol_hi: float = 5.0,
    min_time_value: float = 1e-9,
):
    """Implied volatility as a fraction (0.15 is 15 percent), or ``nan`` where none exists.

    ``min_time_value`` is the smallest time value, as a fraction of the discounted forward, for
    which a volatility is reported. Below it the price carries no usable information about
    volatility (any tiny volatility reproduces it), so the answer is ``nan``.
    """
    f, k, t, _, rate, sign = _prepare(F, K, T, 0.0, r, cp)
    target, f, k, t, rate, sign = np.broadcast_arrays(
        np.asarray(option_price, dtype=float), f, k, t, rate, sign
    )
    target = target.astype(float)
    result = np.full(f.shape, np.nan)

    df = np.exp(-rate * t)
    intrinsic = df * np.maximum(sign * (f - k), 0.0)
    upper = df * np.where(sign > 0, f, k)
    finite = np.isfinite(target)
    ok = finite & (t > 0) & (target - intrinsic > min_time_value * df * f) & (target < upper)
    if not np.any(ok):
        return _out(result)

    idx = np.flatnonzero(ok.ravel())
    ff, kk, tt, rr, ss, tg = (a.ravel()[idx] for a in (f, k, t, rate, sign, target))
    lo = np.full(idx.shape, vol_lo)
    hi = np.full(idx.shape, vol_hi)
    # The target must lie between the prices at the two ends of the bracket.
    reachable = (tg >= price(ff, kk, tt, lo, rr, ss)) & (tg <= price(ff, kk, tt, hi, rr, ss))
    sigma = np.clip(
        np.sqrt(2.0 * np.pi / tt) * (tg / np.maximum(np.exp(-rr * tt) * ff, 1e-300)),
        0.05,
        2.0,
    )
    active = reachable.copy()
    solved = np.zeros(idx.shape, dtype=bool)
    for _ in range(max_iter):
        if not np.any(active):
            break
        a = np.flatnonzero(active)
        s_a = sigma[a]
        p = price(ff[a], kk[a], tt[a], s_a, rr[a], ss[a])
        diff = p - tg[a]
        done = np.abs(diff) <= tol * np.maximum(tg[a], 1e-12)
        solved[a[done]] = True
        keep = ~done
        a, s_a, diff = a[keep], s_a[keep], diff[keep]
        active[np.flatnonzero(active)[done]] = False
        if a.size == 0:
            break
        too_high = diff > 0
        hi[a] = np.where(too_high, s_a, hi[a])
        lo[a] = np.where(too_high, lo[a], s_a)
        v = vega(ff[a], kk[a], tt[a], s_a, rr[a], ss[a])
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            newton = s_a - diff / v
        inside = (v > 1e-14) & np.isfinite(newton) & (newton > lo[a]) & (newton < hi[a])
        sigma[a] = np.where(inside, newton, 0.5 * (lo[a] + hi[a]))
    # Accept a final bisection answer that is within tolerance of the target.
    final = price(ff, kk, tt, sigma, rr, ss)
    good = reachable & (np.abs(final - tg) <= 1e-9 * np.maximum(tg, 1e-9) + 1e-12)
    out = np.where(good, sigma, np.nan)
    flat = result.ravel()
    flat[idx] = out
    return _out(flat.reshape(f.shape))
