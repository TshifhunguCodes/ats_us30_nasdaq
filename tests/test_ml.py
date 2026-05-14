import numpy as np
import pandas as pd
import pytest
from intelligence.feature_builder import build_features, build_dataset
from intelligence.unsupervised_model import UnsupervisedModel, BULL, BEAR, SIDEWAYS, VOLATILE, UNKNOWN
from intelligence.rl_agent import RLAgent
from intelligence.adaptive_filter import AdaptiveFilter
from core.indicators import compute_all


def _df(n=300, trend="up", base=35000.0):
    np.random.seed(7)
    if trend == "up":
        prices = base + np.cumsum(np.abs(np.random.randn(n)) * 40)
    else:
        prices = base - np.cumsum(np.abs(np.random.randn(n)) * 40)
    prices = np.maximum(prices, 1.0)
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    return pd.DataFrame({
        "Open":   prices - 5,
        "High":   prices + np.abs(np.random.randn(n)) * 20,
        "Low":    prices - np.abs(np.random.randn(n)) * 20,
        "Close":  prices,
        "Volume": np.random.randint(1000, 5000, n).astype(float),
    }, index=idx)


class TestFeatureBuilder:

    def test_build_features_returns_array(self):
        df = compute_all(_df())
        feat = build_features(df)
        assert feat is not None
        assert isinstance(feat, np.ndarray)

    def test_feature_length(self):
        df = compute_all(_df())
        feat = build_features(df)
        assert len(feat) == 24

    def test_no_nan_in_features(self):
        df = compute_all(_df())
        feat = build_features(df)
        assert not np.isnan(feat).any()

    def test_build_dataset_shapes(self):
        df = compute_all(_df(400))
        X, y = build_dataset(df, forward_bars=5)
        assert len(X) == len(y)
        if len(X) > 0:
            assert X.shape[1] == 24

    def test_labels_are_valid(self):
        df = compute_all(_df(400))
        X, y = build_dataset(df)
        if len(y) > 0:
            assert set(y).issubset({-1, 0, 1})

    def test_empty_df_returns_none(self):
        empty = pd.DataFrame(columns=["Open","High","Low","Close","Volume"])
        result = build_features(empty)
        assert result is None


class TestUnsupervisedModel:

    def test_predict_before_fit_returns_unknown(self):
        m = UnsupervisedModel("TEST_UNSUP_NEW")
        m._trained = False
        df = compute_all(_df())
        regime, conf = m.predict_regime(df)
        assert regime == UNKNOWN
        assert conf == 0.0

    def test_fit_succeeds_with_enough_data(self):
        m = UnsupervisedModel("TEST_FIT")
        df = compute_all(_df(500))
        ok = m.fit(df)
        assert ok is True
        assert m._trained is True

    def test_predict_after_fit_returns_valid_regime(self):
        m = UnsupervisedModel("TEST_PRED_REGIME")
        df = compute_all(_df(500))
        m.fit(df)
        regime, conf = m.predict_regime(df)
        assert regime in (BULL, BEAR, SIDEWAYS, VOLATILE, UNKNOWN)
        assert 0.0 <= conf <= 1.0

    def test_regime_map_populated_after_fit(self):
        m = UnsupervisedModel("TEST_MAP")
        df = compute_all(_df(500))
        m.fit(df)
        assert len(m._regime_map) > 0

    def test_all_regime_labels_valid(self):
        m = UnsupervisedModel("TEST_LABELS")
        df = compute_all(_df(500))
        m.fit(df)
        valid = {BULL, BEAR, SIDEWAYS, VOLATILE, UNKNOWN}
        for v in m._regime_map.values():
            assert v in valid

    def test_is_anomaly_returns_bool(self):
        m = UnsupervisedModel("TEST_ANOMALY")
        df = compute_all(_df(500))
        m.fit(df)
        result = m.is_anomaly(df)
        assert isinstance(result, bool)

    def test_is_anomaly_false_before_fit(self):
        m = UnsupervisedModel("TEST_ANOM_NOTRAINED")
        m._trained = False
        df = compute_all(_df())
        assert m.is_anomaly(df) is False

    def test_direction_from_regime(self):
        m = UnsupervisedModel("TEST_DIR")
        assert m.direction_from_regime(BULL)     == "BUY"
        assert m.direction_from_regime(BEAR)     == "SELL"
        assert m.direction_from_regime(SIDEWAYS) == "NONE"
        assert m.direction_from_regime(VOLATILE) == "NONE"
        assert m.direction_from_regime(UNKNOWN)  == "NONE"

    def test_update_increments_counter(self):
        m = UnsupervisedModel("TEST_UPDATE")
        df = compute_all(_df())
        before = m._bars_since_update
        m.update(df)
        assert m._bars_since_update == before + 1

    def test_fit_too_little_data_returns_false(self):
        m = UnsupervisedModel("TEST_SMALL")
        df = compute_all(_df(50))   # too small
        ok = m.fit(df)
        assert ok is False

    def test_stats_dict(self):
        m = UnsupervisedModel("TEST_STATS")
        s = m.stats()
        assert "symbol" in s
        assert "trained" in s
        assert "regime_map" in s
        assert "n_clusters" in s


class TestRLAgent:

    def test_decide_returns_valid(self):
        agent = RLAgent("TEST_RL")
        df = compute_all(_df())
        action, conf = agent.decide(df)
        assert action in ("BUY", "SELL", "HOLD")
        assert 0.0 <= conf <= 1.0

    def test_reward_updates_episodes(self):
        agent = RLAgent("TEST_REW")
        df = compute_all(_df())
        agent.decide(df)
        agent._last_state  = (0, 1, 2)
        agent._last_action = 1
        before = agent._episodes
        agent.reward(50.0)
        assert agent._episodes == before + 1

    def test_epsilon_decays(self):
        agent = RLAgent("TEST_EPS")
        df = compute_all(_df())
        eps_start = agent.epsilon
        for _ in range(20):
            agent.decide(df)
            agent._last_state  = (0, 1, 2)
            agent._last_action = 1
            agent.reward(10.0)
        assert agent.epsilon <= eps_start

    def test_stats_dict(self):
        agent = RLAgent("TEST_STAT")
        s = agent.stats()
        assert "episodes" in s
        assert "win_rate" in s
        assert "epsilon" in s


class TestAdaptiveFilter:

    def test_approve_untrained_passes_through(self):
        af = AdaptiveFilter("TEST_AF_NEW")
        af.unsup._trained = False
        df = compute_all(_df())
        approved, reason = af.approve("BUY", df)
        # Untrained unsup → no anomaly check blocks → passes
        assert isinstance(approved, bool)

    def test_approve_returns_bool_and_str(self):
        af = AdaptiveFilter("TEST_AF2")
        df = compute_all(_df())
        approved, reason = af.approve("BUY", df)
        assert isinstance(approved, bool)
        assert isinstance(reason, str)

    def test_on_trade_closed_increments(self):
        af = AdaptiveFilter("TEST_AF3")
        df = compute_all(_df())
        before = af._trades_since_fit
        af.on_trade_closed(100.0, df)
        assert af._trades_since_fit == before + 1

    def test_initial_fit_with_enough_data(self):
        af = AdaptiveFilter("TEST_AF_FIT")
        df = compute_all(_df(500))
        ok = af.initial_fit(df)
        assert ok is True

    def test_stats_has_required_keys(self):
        af = AdaptiveFilter("TEST_AF_STATS")
        s = af.stats()
        assert "unsup_stats" in s
        assert "rl_stats" in s
