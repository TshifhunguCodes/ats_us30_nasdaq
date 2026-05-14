# ═══════════════════════════════════════════════════════════════════
#  intelligence/rl_agent.py
#
#  Q-Learning Reinforcement Learning agent — fully offline, no GPU.
#  State  : discretised feature vector from the chart
#  Actions: 0=HOLD  1=BUY  2=SELL
#  Reward : +profit when trade wins, -loss when trade loses,
#           small negative for HOLD in trending market (opportunity cost)
#
#  The agent learns purely from experience:
#    • It tries actions (with exploration)
#    • Receives reward from actual trade outcomes
#    • Updates its Q-table
#    • Over time it prefers actions with highest expected reward
#    • Epsilon decays so it exploits more as it learns
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
import os, pickle
import numpy as np
from typing import Tuple

from intelligence.feature_builder import build_features
from config.settings import (MODEL_DIR, RL_LEARNING_RATE, RL_DISCOUNT,
                              RL_EPSILON, RL_EPSILON_MIN, RL_EPSILON_DECAY)
from utils.logger import get_logger

log = get_logger("RLAgent")
os.makedirs(MODEL_DIR, exist_ok=True)

ACTIONS = {0: "HOLD", 1: "BUY", 2: "SELL"}
N_BINS  = 5   # discretisation bins per feature


class RLAgent:
    """
    Tabular Q-learning agent with discretised state space.
    Works offline with no external libraries beyond numpy.
    Persists Q-table to disk between sessions.
    """

    def __init__(self, symbol: str, n_features: int = 24):
        self.symbol      = symbol
        self.n_features  = n_features
        self.epsilon     = RL_EPSILON
        self.lr          = RL_LEARNING_RATE
        self.gamma       = RL_DISCOUNT
        self._q          = {}        # state_key → [q_hold, q_buy, q_sell]
        self._last_state = None
        self._last_action= None
        self._episodes   = 0
        self._wins       = 0
        self._path       = os.path.join(MODEL_DIR, f"{symbol}_rl.pkl")
        self._load()

    # ── Public API ────────────────────────────────────────────────

    def decide(self, df) -> Tuple[str, float]:
        """
        Given a DataFrame, return (action_str, confidence).
        Uses epsilon-greedy: explore randomly sometimes, exploit Q-table otherwise.
        """
        feat = build_features(df)
        if feat is None:
            return "HOLD", 0.0

        state = self._discretise(feat)
        self._last_state = state

        # Epsilon-greedy exploration
        if np.random.random() < self.epsilon:
            action_idx = np.random.randint(0, 3)
        else:
            q_vals     = self._get_q(state)
            action_idx = int(np.argmax(q_vals))

        self._last_action = action_idx
        action = ACTIONS[action_idx]

        q_vals = self._get_q(state)
        confidence = float(np.max(q_vals))
        # Normalise to 0-1 range (Q values can be negative)
        confidence = 1 / (1 + np.exp(-confidence))

        log.debug(f"[{self.symbol}] RL decide: {action} | ε={self.epsilon:.3f} "
                  f"Q={q_vals}")
        return action, confidence

    def reward(self, pnl: float, was_trending: bool = True):
        """
        Call this after a trade closes with the actual P&L.
        Updates Q-table with the outcome.
        """
        if self._last_state is None or self._last_action is None:
            return

        # Shape reward
        if self._last_action == 0:   # HOLD
            r = -0.1 if was_trending else 0.05
        else:
            r = np.clip(pnl / 100.0, -2.0, 2.0)   # scale PnL to reward

        # Q-update: Q(s,a) ← Q(s,a) + lr × (r + γ × max Q(s') - Q(s,a))
        q_vals    = self._get_q(self._last_state)
        old_q     = q_vals[self._last_action]
        # We don't have s' here (episodic), so use r as terminal reward
        new_q     = old_q + self.lr * (r - old_q)
        q_vals[self._last_action] = new_q
        self._q[self._last_state] = q_vals

        self._episodes += 1
        if pnl > 0:
            self._wins += 1

        # Decay epsilon
        self.epsilon = max(RL_EPSILON_MIN,
                           self.epsilon * RL_EPSILON_DECAY)

        log.debug(f"[{self.symbol}] RL update | action={ACTIONS[self._last_action]} "
                  f"pnl={pnl:.2f} r={r:.3f} Q:{old_q:.3f}→{new_q:.3f} "
                  f"ε={self.epsilon:.4f}")

        # Periodic save
        if self._episodes % 10 == 0:
            self._save()

        self._last_state  = None
        self._last_action = None

    def stats(self) -> dict:
        wr = self._wins / self._episodes * 100 if self._episodes else 0
        return {
            "episodes": self._episodes,
            "win_rate": round(wr, 1),
            "epsilon":  round(self.epsilon, 4),
            "q_states": len(self._q),
        }

    # ── State discretisation ──────────────────────────────────────

    def _discretise(self, feat: np.ndarray) -> tuple:
        """Convert continuous features to discrete bins → hashable state key."""
        binned = np.digitize(
            feat,
            bins=np.linspace(-3, 3, N_BINS - 1)
        )
        return tuple(binned.tolist())

    # ── Q-table helpers ───────────────────────────────────────────

    def _get_q(self, state: tuple) -> list:
        if state not in self._q:
            self._q[state] = [0.0, 0.0, 0.0]
        return self._q[state]

    # ── Persistence ───────────────────────────────────────────────

    def _save(self):
        try:
            data = {
                "q":        self._q,
                "epsilon":  self.epsilon,
                "episodes": self._episodes,
                "wins":     self._wins,
            }
            with open(self._path, "wb") as f:
                pickle.dump(data, f)
        except Exception as e:
            log.warning(f"RL save failed: {e}")

    def _load(self):
        try:
            if os.path.exists(self._path):
                with open(self._path, "rb") as f:
                    data = pickle.load(f)
                self._q        = data.get("q", {})
                self.epsilon   = data.get("epsilon", RL_EPSILON)
                self._episodes = data.get("episodes", 0)
                self._wins     = data.get("wins", 0)
                log.info(f"[{self.symbol}] RL loaded | "
                         f"episodes={self._episodes} states={len(self._q)} "
                         f"ε={self.epsilon:.4f}")
        except Exception as e:
            log.warning(f"RL load failed [{self.symbol}]: {e}")
