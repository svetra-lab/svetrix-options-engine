"""The forward price implied by call and put prices (put-call parity).

For a call and a put with the same strike and expiry, ``C - P = exp(-rT) * (F - K)``, so each
strike gives ``F = K + exp(rT) * (C - P)``. The estimate is most reliable at strikes where call
and put prices are close, near the money, so the function takes the median over the strikes with
the smallest ``|C - P|``. That is robust to one bad quote. No I/O, no spot price needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ForwardEstimate:
    forward: float
    used: int  # strikes the median was taken over
    spread: float  # max minus min of those estimates, in index points


def forward_from_parity(
    strikes, call_prices, put_prices, T: float, r: float, *, nearest: int = 5
) -> ForwardEstimate:
    k = np.asarray(strikes, dtype=float)
    c = np.asarray(call_prices, dtype=float)
    p = np.asarray(put_prices, dtype=float)
    if not (k.shape == c.shape == p.shape) or k.ndim != 1:
        raise ValueError("strikes, call_prices and put_prices must be 1-D arrays of one length")
    if T < 0 or not np.isfinite(T) or not np.isfinite(r):
        raise ValueError("T must be non-negative and r finite")
    good = np.isfinite(k) & np.isfinite(c) & np.isfinite(p) & (k > 0) & (c > 0) & (p > 0)
    if not np.any(good):
        raise ValueError("no strike has both a positive call price and a positive put price")
    k, c, p = k[good], c[good], p[good]
    estimates = k + np.exp(r * T) * (c - p)
    order = np.argsort(np.abs(c - p))[: max(1, nearest)]
    chosen = estimates[order]
    return ForwardEstimate(
        forward=float(np.median(chosen)),
        used=int(chosen.size),
        spread=float(chosen.max() - chosen.min()),
    )
