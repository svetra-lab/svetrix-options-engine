"""Time to expiry in calendar minutes, the way NSE's India VIX method does it.

Year fraction = minutes until expiry / 525,600 (365 days of 1,440 minutes). Index options expire
at 15:30 IST on the expiry date. Weekends and holidays count, because the clock keeps running for
option decay in this convention (Finding, NSE's India VIX white paper). The expiry date itself
comes from the exchange's contract list, never from a weekday rule, because holidays shift it.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone

MINUTES_PER_YEAR = 525_600
IST = timezone(timedelta(hours=5, minutes=30))
EXPIRY_TIME = time(15, 30)


def expiry_datetime(expiry: date, at: time = EXPIRY_TIME) -> datetime:
    """The moment an option expires, as an IST-aware datetime."""
    return datetime.combine(expiry, at, tzinfo=IST)


def years_to_expiry(now: datetime, expiry: date, at: time = EXPIRY_TIME) -> float:
    """Years from ``now`` (timezone-aware) to expiry, never negative."""
    if now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    minutes = (expiry_datetime(expiry, at) - now).total_seconds() / 60.0
    return max(0.0, minutes) / MINUTES_PER_YEAR
