# ═══════════════════════════════════════════════════════════════════
#  intelligence/unsupervised_model.py
#
#  TRUE UNSUPERVISED LEARNING — no labels, no human input.
#
#  How it works:
#  ─────────────────────────────────────────────────────────────────
#  1. CLUSTERING (K-Means)
#     The model watches raw chart feature vectors and automatically
#     groups them into market "regimes":
#       • Strong bull trend   • Weak bull / consolidation
#       • Strong bear trend   • Volatile / uncertain
#       • Range / chop
#     It discovers these patterns ON ITS OWN with no labels.
#
#  2. REGIME MAPPING
#     After clustering, each cluster is self-labelled by examining
#     the dominant indicator direction inside it (no human needed).
#     e.g. if cluster 2 has avg RSI > 60 and EMA_fast > EMA_slow
#     → it gets auto-mapped to "BULL"
#
#  3. ANOMALY DETECTION (Isolation Forest)
#     Detects "unusual" bars — spike candles, flash crashes, news
#     events — and vetoes trading during anomalous conditions.
#
#  4. CONTINUOUS SELF-IMPROVEMENT
#     Model re-clusters every N bars using the latest data.
#     Regime boundaries shift automatically as market conditions
#     evolve. No retraining trigger needed from outside.
#
#  All offline. No API. No GPU. Pure numpy + scikit-learn.
# ═══════════════════════════════════════════════════════════════════
from __future__ import annotations
import os
import pickle
import numpy as np
import pandas as pd
from typing import Tuple, Optional, Dict
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA

from intelligence.feature_builder import build_features, build_dataset
from config.settings import MODEL_DIR
from utils.logger import get_logger

log = get_logger("UnsupervisedModel")
os.makedirs(MODEL_DIR, exist_ok=True)

# Regime labels (auto-assigned — not hard-coded)
BULL       = "BULL"
BEAR       = "BEAR"
SIDEWAYS   = "SIDEWAYS"
VOLATILE   = "VOLATILE"
UNKNOWN    = "UNKNOWN"

N_CLUSTERS     = 6     # number of market regimes to discover
ANOMALY_CONTAM = 0.05  # 5% of bars treated as anomalies


class UnsupervisedModel:
    """
    Fully unsupervised market regime classifier + anomaly detector.
    Learns and adapts on its own — zero labels required.
    """

    def __init__(self, symbol: str):
        self.symbol        = symbol
        self._scaler       = StandardScaler()
        self._kmeans:  Optional[KMeans]         = None
        self._iso:     Optional[IsolationForest] = None
        self._pca:     Optional[PCA]             = None
        self._regime_map:  Dict[int, str]        = {}   # cluster_id → regime
        self._trained      = False
        self._n_trained    = 0
        self._bars_since_update = 0
        self._update_every = 100   # re-cluster every 100 new bars

        # Paths
        self._path = os.path.join(MODEL_DIR, f"{symbol}_unsup.pkl")
        self._load()

    # ── Public API ────────────────────────────────────────────────

    def predict_regime(self, df: pd.DataFrame) -> Tuple[str, float]:
        """
        Returns (regime: str, confidence: float 0-1).
        regime: BULL / BEAR / SIDEWAYS / VOLATILE / UNKNOWN
        """
        if not self._trained:
            return UNKNOWN, 0.0

        feat = build_features(df)
        if feat is None:
            return UNKNOWN, 0.0

        try:
            x      = self._scaler.transform(feat.reshape(1, -1))
            cid    = int(self._kmeans.predict(x)[0])
            regime = self._regime_map.get(cid, UNKNOWN)

            # Confidence = inverse of normalised distance to cluster centre
            centre    = self._kmeans.cluster_centers_[cid]
            dist      = float(np.linalg.norm(x - centre))
            # Normalise: closer = higher confidence
            confidence = float(np.exp(-dist / 3.0))
            confidence = np.clip(confidence, 0.0, 1.0)

            return regime, confidence

        except Exception as e:
            log.warning(f"Regime predict error [{self.symbol}]: {e}")
            return UNKNOWN, 0.0

    def is_anomaly(self, df: pd.DataFrame) -> bool:
        """
        Returns True if current bar looks anomalous (news spike,
        flash crash, erratic price action).
        The system should skip trading during anomalies.
        """
        if not self._trained or self._iso is None:
            return False

        feat = build_features(df)
        if feat is None:
            return False

        try:
            x      = self._scaler.transform(feat.reshape(1, -1))
            result = self._iso.predict(x)[0]
            return bool(result == -1)   # IsolationForest: -1 = anomaly
        except Exception:
            return False

    def direction_from_regime(self, regime: str) -> str:
        """Convert regime label to a trade direction suggestion."""
        if regime == BULL:     return "BUY"
        if regime == BEAR:     return "SELL"
        return "NONE"

    def fit(self, df: pd.DataFrame) -> bool:
        """
        Unsupervised fit on raw OHLCV DataFrame.
        No labels. Discovers market regimes automatically.
        """
        log.info(f"[{self.symbol}] Unsupervised fit on {len(df)} bars…")

        # Build feature matrix (no labels used)
        X = self._build_feature_matrix(df)
        if X is None or len(X) < N_CLUSTERS * 10:
            log.warning(f"[{self.symbol}] Not enough data to cluster ({len(X) if X is not None else 0} samples)")
            return False

        # ── Scale ─────────────────────────────────────────────────
        self._scaler.fit(X)
        Xs = self._scaler.transform(X)

        # ── PCA for visualisation (2D) — optional internal use ────
        self._pca = PCA(n_components=min(2, Xs.shape[1]))
        self._pca.fit(Xs)

        # ── K-Means clustering ────────────────────────────────────
        self._kmeans = KMeans(
            n_clusters  = N_CLUSTERS,
            n_init      = 20,
            max_iter    = 500,
            random_state= 42,
        )
        labels = self._kmeans.fit_predict(Xs)

        # ── Auto-label clusters by indicator direction ────────────
        self._regime_map = self._auto_label_clusters(df, labels)

        # ── Isolation Forest for anomaly detection ────────────────
        self._iso = IsolationForest(
            n_estimators       = 200,
            contamination      = ANOMALY_CONTAM,
            random_state       = 42,
        )
        self._iso.fit(Xs)

        self._trained   = True
        self._n_trained = len(X)
        self._bars_since_update = 0

        log.info(f"[{self.symbol}] Unsupervised fit complete | "
                 f"clusters={N_CLUSTERS} | regime_map={self._regime_map}")
        self._save()
        return True

    def update(self, df: pd.DataFrame):
        """
        Call this with the latest bars. Model re-clusters automatically
        every `_update_every` new bars — completely self-driven.
        """
        self._bars_since_update += 1
        if self._bars_since_update >= self._update_every:
            log.info(f"[{self.symbol}] Auto-update triggered after "
                     f"{self._bars_since_update} bars")
            self.fit(df)

    def stats(self) -> dict:
        return {
            "symbol":         self.symbol,
            "trained":        self._trained,
            "n_trained":      self._n_trained,
            "n_clusters":     N_CLUSTERS,
            "regime_map":     self._regime_map,
            "bars_since_upd": self._bars_since_update,
            "update_every":   self._update_every,
        }

    # ── Internal: auto-label clusters ────────────────────────────

    def _auto_label_clusters(self, df: pd.DataFrame,
                              labels: np.ndarray) -> Dict[int, str]:
        """
        For each cluster, compute mean indicator values of member bars.
        Assign a regime label based on which indicators dominate.
        This is fully automatic — no human labels ever needed.
        """
        regime_map = {}
        df_work    = df.copy().reset_index(drop=True)

        # Use only the rows that have features (same length as labels)
        n = min(len(labels), len(df_work))
        df_work = df_work.iloc[:n].copy()
        df_work["_cluster"] = labels[:n]

        # Columns we need — use safe fallback if missing
        def col(name, fallback=50.0):
            return df_work[name].fillna(fallback) if name in df_work.columns else pd.Series([fallback]*n)

        for cid in range(N_CLUSTERS):
            mask = df_work["_cluster"] == cid
            if mask.sum() == 0:
                regime_map[cid] = UNKNOWN
                continue

            subset  = df_work[mask]
            n_rows  = len(subset)

            # Average indicator values for this cluster
            avg_rsi      = float(col("rsi")[mask].mean())
            avg_adx      = float(col("adx", 0)[mask].mean())
            avg_atr_norm = float((col("atr", 1)[mask] / col("Close", 1)[mask]).mean())

            # EMA stack direction
            bull_ema = 0
            bear_ema = 0
            if "ema8" in df_work and "ema21" in df_work:
                bull_ema = int((subset["ema8"] > subset["ema21"]).sum())
                bear_ema = int((subset["ema8"] < subset["ema21"]).sum())

            # MACD histogram direction
            bull_macd = 0
            bear_macd = 0
            if "macd_hist" in df_work:
                bull_macd = int((subset["macd_hist"] > 0).sum())
                bear_macd = int((subset["macd_hist"] < 0).sum())

            # Vote
            bull_votes = (
                (1 if avg_rsi > 55 else 0) +
                (1 if bull_ema > bear_ema else 0) +
                (1 if bull_macd > bear_macd else 0)
            )
            bear_votes = (
                (1 if avg_rsi < 45 else 0) +
                (1 if bear_ema > bull_ema else 0) +
                (1 if bear_macd > bull_macd else 0)
            )

            # Volatile: high ATR relative to price
            is_volatile = avg_atr_norm > 0.015

            # Sideways: low ADX
            is_sideways = avg_adx < 20

            if is_volatile:
                regime_map[cid] = VOLATILE
            elif is_sideways:
                regime_map[cid] = SIDEWAYS
            elif bull_votes >= 2:
                regime_map[cid] = BULL
            elif bear_votes >= 2:
                regime_map[cid] = BEAR
            else:
                regime_map[cid] = SIDEWAYS

        return regime_map

    # ── Feature matrix builder ────────────────────────────────────

    def _build_feature_matrix(self, df: pd.DataFrame) -> Optional[np.ndarray]:
        """Build (N, F) feature matrix from all bars in df."""
        rows = []
        for i in range(60, len(df)):
            feat = build_features(df.iloc[:i+1])
            if feat is not None and not np.isnan(feat).any():
                rows.append(feat)
        if not rows:
            return None
        return np.array(rows, dtype=np.float32)

    # ── Persistence ───────────────────────────────────────────────

    def _save(self):
        try:
            data = {
                "scaler":      self._scaler,
                "kmeans":      self._kmeans,
                "iso":         self._iso,
                "pca":         self._pca,
                "regime_map":  self._regime_map,
                "n_trained":   self._n_trained,
            }
            with open(self._path, "wb") as f:
                pickle.dump(data, f)
            log.info(f"[{self.symbol}] Unsupervised model saved.")
        except Exception as e:
            log.warning(f"Unsupervised save failed [{self.symbol}]: {e}")

    def _load(self):
        try:
            if os.path.exists(self._path):
                with open(self._path, "rb") as f:
                    data = pickle.load(f)
                self._scaler     = data["scaler"]
                self._kmeans     = data["kmeans"]
                self._iso        = data["iso"]
                self._pca        = data.get("pca")
                self._regime_map = data["regime_map"]
                self._n_trained  = data.get("n_trained", 0)
                self._trained    = True
                log.info(f"[{self.symbol}] Unsupervised model loaded | "
                         f"regimes={self._regime_map}")
        except Exception as e:
            log.warning(f"Unsupervised load failed [{self.symbol}]: {e}")
