import pytest
from unittest.mock import MagicMock
from risk.risk_manager import RiskManager
from datetime import date


def mock_conn(balance=10000.0, equity=10000.0):
    c = MagicMock()
    c.get_balance.return_value = balance
    c.get_equity.return_value  = equity
    i = MagicMock()
    i.digits=2; i.point=0.01
    i.trade_tick_value=1.0; i.trade_tick_size=0.01
    i.volume_min=0.01; i.volume_max=100.0; i.volume_step=0.01
    c.get_symbol_info.return_value = i
    c.get_open_positions.return_value = []
    c.count_all_positions.return_value = 0
    c.count_positions.return_value     = 0
    return c


class TestRiskManager:

    def test_daily_limit_ok(self):
        rm = RiskManager(mock_conn())
        assert rm.check_daily_limit() is True

    def test_daily_limit_halt(self):
        rm = RiskManager(mock_conn(10000, 9400))
        rm._start_eq = 10000.0
        rm._today    = date.today()
        assert rm.check_daily_limit() is False
        assert rm.is_halted() is True

    def test_not_halted_initially(self):
        rm = RiskManager(mock_conn())
        assert rm.is_halted() is False

    def test_can_trade_true(self):
        rm = RiskManager(mock_conn())
        assert rm.can_trade("US30") is True

    def test_sl_tp_buy(self):
        rm = RiskManager(mock_conn())
        sl, tp = rm.sl_tp("US30", "BUY", 35000.0, 100.0, "SCALP")
        assert sl < 35000.0
        assert tp > 35000.0

    def test_sl_tp_sell(self):
        rm = RiskManager(mock_conn())
        sl, tp = rm.sl_tp("US30", "SELL", 35000.0, 100.0, "SCALP")
        assert sl > 35000.0
        assert tp < 35000.0

    def test_tp_larger_than_sl_dist(self):
        rm = RiskManager(mock_conn())
        sl, tp = rm.sl_tp("US30", "BUY", 35000.0, 100.0, "SCALP")
        assert (tp - 35000.0) > (35000.0 - sl)

    def test_swing_wider_than_scalp(self):
        rm = RiskManager(mock_conn())
        sl_sc, tp_sc = rm.sl_tp("US30", "BUY", 35000.0, 100.0, "SCALP")
        sl_sw, tp_sw = rm.sl_tp("US30", "BUY", 35000.0, 100.0, "SWING")
        assert (35000.0 - sl_sw) > (35000.0 - sl_sc)

    def test_lot_positive(self):
        rm = RiskManager(mock_conn())
        lot = rm.lot_size("US30", 50.0)
        assert lot >= 0.01

    def test_lot_zero_sl_returns_min(self):
        rm = RiskManager(mock_conn())
        assert rm.lot_size("US30", 0) == 0.01
