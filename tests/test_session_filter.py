import pytest
from unittest.mock import patch
from datetime import datetime
import pytz
from core.session_filter import SessionFilter

UTC = pytz.utc
sf  = SessionFilter()


def _mock_now(hour, minute, weekday=1):
    """weekday: 0=Mon … 4=Fri  5=Sat  6=Sun"""
    dt = datetime(2024, 6, 3 + weekday, hour, minute, 0, tzinfo=UTC)
    return dt


class TestSessionFilter:

    def test_weekend_blocked(self):
        with patch("core.session_filter.datetime") as m:
            m.now.return_value = _mock_now(12, 0, weekday=5)  # Saturday
            ok, reason = sf.is_tradeable("US30")
        assert ok is False
        assert "Weekend" in reason

    def test_friday_late_blocked(self):
        with patch("core.session_filter.datetime") as m:
            m.now.return_value = _mock_now(19, 30, weekday=4)
            ok, reason = sf.is_tradeable("US30")
        assert ok is False

    def test_prime_hours_ok(self):
        with patch("core.session_filter.datetime") as m:
            m.now.return_value = _mock_now(15, 0, weekday=1)  # Tuesday 15:00
            ok, reason = sf.is_tradeable("US30")
        assert ok is True

    def test_outside_hours_blocked(self):
        with patch("core.session_filter.datetime") as m:
            m.now.return_value = _mock_now(2, 0, weekday=1)
            ok, reason = sf.is_tradeable("US30")
        assert ok is False

    def test_session_quality_returns_string(self):
        with patch("core.session_filter.datetime") as m:
            m.now.return_value = _mock_now(14, 0, weekday=1)
            q = sf.session_quality()
        assert q in ("PRIME","OVERLAP","LONDON","NY_AFTERNOON","OFF")

    def test_best_scalp_window_bool(self):
        with patch("core.session_filter.datetime") as m:
            m.now.return_value = _mock_now(14, 0, weekday=1)
            result = sf.best_scalp_window()
        assert isinstance(result, bool)
