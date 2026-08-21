"""Tests for TradingEnvironment (ADR-037)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from envs.trading_env import (
    ACTION_BUY,
    ACTION_HOLD,
    EnvironmentConfig,
    TradingEnvironment,
    compute_reward,
)

_REQUIRED_COLS = [
    "close",
    "ret_1",
    "ret_5",
    "ret_20",
    "vol_realized_20",
    "vol_z_60",
    "rsi_14",
    "macd_signal",
    "atr_14",
    "bb_pct",
    "volume_z_20",
    "ob_imbalance",
    "spread_bps",
    "funding_z_60",
    "session_rth",
    "regime_prob_0",
    "regime_prob_1",
    "regime_prob_2",
    "regime_prob_3",
    "regime_prob_4",
    "regime_stability",
    "vol_regime",
]


def _make_synthetic_data(n_bars: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_bars, freq="1D", tz="UTC")
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.01, size=n_bars))
    df = pd.DataFrame(index=idx)
    df["close"] = close
    for col in _REQUIRED_COLS:
        if col == "close":
            continue
        if col.startswith("regime_prob"):
            df[col] = 0.2
        elif col == "session_rth":
            df[col] = 1.0
        else:
            df[col] = rng.normal(0.0, 0.5, size=n_bars)
    return df


@pytest.fixture
def env() -> TradingEnvironment:
    data = _make_synthetic_data()
    config = EnvironmentConfig(episode_length=50)
    return TradingEnvironment(data, config=config, seed=0)


class TestTradingEnvironment:
    def test_reset_returns_valid_obs(self, env: TradingEnvironment) -> None:
        obs, info = env.reset(seed=1)
        assert obs.shape == (42,)
        assert obs.dtype == np.float32
        assert not np.any(np.isnan(obs))
        assert not np.any(np.isinf(obs))
        assert info == {}

    def test_step_hold_no_pnl(self, env: TradingEnvironment) -> None:
        env.reset(seed=2)
        total_pnl = 0.0
        for _ in range(10):
            _, reward, _, _, info = env.step(ACTION_HOLD)
            total_pnl += info["pnl_realized"]
            assert env._position == 0
        assert abs(total_pnl) < 1e-6
        assert abs(reward) < 0.1  # last step reward bounded

    def test_step_buy_changes_position(self, env: TradingEnvironment) -> None:
        env.reset(seed=3)
        env.step(ACTION_BUY)
        assert env._position == 1

    def test_reward_no_nan(self, env: TradingEnvironment) -> None:
        env.reset(seed=4)
        rng = np.random.default_rng(4)
        for _ in range(100):
            action = int(rng.integers(0, 3))
            _, reward, terminated, _, _ = env.step(action)
            assert not np.isnan(reward)
            if terminated:
                break

    def test_episode_length(self) -> None:
        data = _make_synthetic_data()
        ep_len = 30
        config = EnvironmentConfig(episode_length=ep_len)
        env = TradingEnvironment(data, config=config, seed=5)
        env.reset(seed=5)
        done_at: int | None = None
        for step in range(1, ep_len + 5):
            _, _, terminated, truncated, _ = env.step(ACTION_HOLD)
            if terminated or truncated:
                done_at = step
                break
        assert done_at == ep_len

    def test_obs_clipped(self, env: TradingEnvironment) -> None:
        obs, _ = env.reset(seed=6)
        assert np.all(obs >= -3.0)
        assert np.all(obs <= 3.0)
        for _ in range(20):
            obs, _, terminated, _, _ = env.step(ACTION_HOLD)
            assert np.all(obs >= -3.0)
            assert np.all(obs <= 3.0)
            if terminated:
                break

    def test_mtm_drawdown_tracks_open_position(self) -> None:
        """MTM drawdown must reflect open position MTM, not only realized closes."""
        data = _make_synthetic_data(n_bars=100, seed=99)
        # Force a falling market so an open long produces negative MTM equity.
        data["close"] = np.linspace(100.0, 80.0, len(data))
        config = EnvironmentConfig(episode_length=20, reward_mode="mtm")
        env = TradingEnvironment(data, config=config, seed=0)
        env.reset(seed=0)
        # Enter long
        env.step(ACTION_BUY)
        assert env._position == 1
        # Hold while price falls → equity_mtm must drop below peak
        for _ in range(5):
            env.step(ACTION_HOLD)
        assert env._equity_mtm < env._peak_equity_mtm, (
            "equity_mtm should track the open long's mark-to-market loss"
        )
        assert env._equity_mtm < 1.0

    def test_daily_pnl_slot_is_zero_for_parity(self, env: TradingEnvironment) -> None:
        """obs daily_pnl slot must be 0.0 (train/serve parity with agent)."""
        obs, _ = env.reset(seed=7)
        # Portfolio block starts at index 22 (15 market + 7 regime)
        # daily_pnl is the 4th portfolio slot → index 25
        assert obs[25] == 0.0
        env.step(ACTION_BUY)
        obs, _, _, _, _ = env.step(ACTION_HOLD)
        assert obs[25] == 0.0

    def test_info_exposes_equity_mtm(self, env: TradingEnvironment) -> None:
        env.reset(seed=8)
        _, _, _, _, info = env.step(ACTION_HOLD)
        assert "equity_mtm" in info
        assert info["equity_mtm"] == pytest.approx(1.0)


class TestComputeReward:
    def test_pure_function_finite(self) -> None:
        r = compute_reward(
            pnl_realized=0.0,
            equity=1.0,
            drawdown=0.0,
            vol_realized=0.1,
            vol_target=0.1,
            delta_position=0.0,
            price=100.0,
            fee_bps=5.0,
            holding_bars=0,
        )
        assert not np.isnan(r)
