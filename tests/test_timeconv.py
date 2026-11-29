from datetime import UTC, date, datetime

import pytest

from svetrix_options_engine.timeconv import (
    IST,
    MINUTES_PER_YEAR,
    expiry_datetime,
    years_to_expiry,
)


def test_one_trading_day_before_expiry():
    # Monday 09:15 to Tuesday 15:30 is 30 hours 15 minutes.
    now = datetime(2026, 11, 30, 9, 15, tzinfo=IST)
    minutes = 30 * 60 + 15
    assert years_to_expiry(now, date(2026, 12, 1)) == pytest.approx(minutes / MINUTES_PER_YEAR)


def test_weekends_and_holidays_count():
    now = datetime(2026, 12, 4, 15, 30, tzinfo=IST)  # Friday close
    expected = 4 * 1440 / MINUTES_PER_YEAR  # to Tuesday 15:30
    assert years_to_expiry(now, date(2026, 12, 8)) == pytest.approx(expected)


def test_a_utc_time_is_converted():
    now = datetime(2026, 11, 30, 3, 45, tzinfo=UTC)  # 09:15 IST
    assert years_to_expiry(now, date(2026, 12, 1)) == pytest.approx(
        (30 * 60 + 15) / MINUTES_PER_YEAR
    )


def test_at_and_after_expiry_is_zero():
    assert years_to_expiry(expiry_datetime(date(2026, 12, 1)), date(2026, 12, 1)) == 0.0
    late = datetime(2026, 12, 1, 16, 0, tzinfo=IST)
    assert years_to_expiry(late, date(2026, 12, 1)) == 0.0


def test_naive_times_are_refused():
    with pytest.raises(ValueError):
        years_to_expiry(datetime(2026, 11, 30, 9, 15), date(2026, 12, 1))


def test_a_year_is_525600_minutes():
    assert MINUTES_PER_YEAR == 365 * 24 * 60
