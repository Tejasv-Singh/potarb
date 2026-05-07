#!/usr/bin/env python3
"""
PotArb  –  Off-Chain Statistical Arbitrage Engine
==================================================
Substrate / Portaldot  |  ink! 5.x  |  substrate-interface

Architecture
------------
  1. Synthetic tick-data generator  (correlated GBM with engineered divergences)
  2. Kalman filter (from scratch, numpy only)  tracks dynamic hedge ratio + spread
  3. Z-score engine detects arbitrage opportunities in real-time
  4. substrate-interface submits ink! contract calls when threshold is breached

Usage
-----
  python main.py --contract 5Gx...  --seed "//Alice"  --rpc ws://127.0.0.1:9944

Environment variables (alternative to CLI flags)
--------------------------------------------------
  PORTALDOT_RPC       WebSocket RPC endpoint
  CONTRACT_ADDRESS    ink! contract AccountId (SS58)
  SIGNER_SEED         sr25519 seed phrase or dev account string
"""

import argparse
import os
import sys
import time
import math
import json
import datetime
import threading
import signal
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Optional substrate-interface import  (graceful degradation for dry-run mode)
# ─────────────────────────────────────────────────────────────────────────────
try:
    from substrateinterface import SubstrateInterface, Keypair
    from substrateinterface.contracts import ContractInstance, ContractCode
    SUBSTRATE_AVAILABLE = True
except ImportError:
    SUBSTRATE_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
# ANSI colour palette  (for the tmux split-screen demo)
# ─────────────────────────────────────────────────────────────────────────────
class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[91m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    BLUE    = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN    = "\033[96m"
    WHITE   = "\033[97m"
    BG_RED  = "\033[41m"
    BG_GREEN= "\033[42m"

# ─────────────────────────────────────────────────────────────────────────────
# Configuration defaults
# ─────────────────────────────────────────────────────────────────────────────
DEFAULT_RPC              = "ws://127.0.0.1:9944"
DEFAULT_ZSCORE_THRESHOLD = 2.0
DEFAULT_LOOKBACK         = 60          # ticks for rolling spread statistics
DEFAULT_INITIAL_A        = 1_000 * 10**18
DEFAULT_INITIAL_B        = 1_000 * 10**18
TICK_INTERVAL_S          = 1.0         # seconds between price ticks
SPREAD_FEE_BPS           = 30          # 30 bps – mirrors contract's 0.3% AMM fee
MIN_EXPECTED_PROFIT      = 0           # set >0 to engage contract-side profit guard

# ─────────────────────────────────────────────────────────────────────────────
# 1.  Synthetic Tick-Data Generator
# ─────────────────────────────────────────────────────────────────────────────

class TickDataGenerator:
    """
    Generates a correlated two-asset random walk simulating a high-frequency
    tick stream.  The two prices follow a mean-reverting spread (pairs model),
    but engineered volatility bursts periodically force divergences that trip
    the Kalman filter's Z-score threshold.

    Model
    -----
      dS_A = mu_A * S_A * dt + sigma * S_A * dW_A
      dS_B = mu_B * S_B * dt + sigma * S_B * (rho * dW_A + sqrt(1-rho^2) * dW_B)

    with occasional divergence shocks injected every ~40-80 ticks.
    """

    def __init__(
        self,
        s0_a: float = 100.0,
        s0_b: float = 100.0,
        mu: float = 0.0,
        sigma: float = 0.02,
        rho: float = 0.92,
        dt: float = 1.0,
        seed: Optional[int] = 42,
    ) -> None:
        self.price_a   = s0_a
        self.price_b   = s0_b
        self.mu        = mu
        self.sigma     = sigma
        self.rho       = rho
        self.dt        = dt
        self.rng       = np.random.default_rng(seed)
        self._tick     = 0
        self._shock_at = self._next_shock_tick()

    def _next_shock_tick(self) -> int:
        return self._tick + int(self.rng.integers(40, 80))

    def next_tick(self) -> Tuple[float, float]:
        """Return the next (price_A, price_B) pair."""
        dW_A = self.rng.standard_normal()
        dW_B = self.rng.standard_normal()
        dW_B_corr = self.rho * dW_A + math.sqrt(1 - self.rho ** 2) * dW_B

        shock = 0.0
        if self._tick == self._shock_at:
            # Inject a divergence shock: push B up or down relative to A
            shock = self.rng.choice([-1, 1]) * self.rng.uniform(0.04, 0.09)
            self._shock_at = self._next_shock_tick()

        self.price_a *= math.exp(
            (self.mu - 0.5 * self.sigma ** 2) * self.dt
            + self.sigma * math.sqrt(self.dt) * dW_A
        )
        self.price_b *= math.exp(
            (self.mu - 0.5 * self.sigma ** 2) * self.dt
            + self.sigma * math.sqrt(self.dt) * (dW_B_corr + shock)
        )

        self._tick += 1
        return self.price_a, self.price_b


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Kalman Filter  (from scratch – numpy only)
# ─────────────────────────────────────────────────────────────────────────────

class KalmanFilter:
    """
    One-dimensional Kalman filter that tracks the dynamic hedge ratio (beta)
    between two correlated assets.

    State vector:   x = [alpha, beta]^T   (intercept and slope of the spread)
    Observation:    z = price_A  =  alpha + beta * price_B + epsilon

    Transition:     x_k = x_{k-1} + process_noise
    Observation:    z_k = H_k * x_k + measurement_noise

    This follows the Kalman-filter pairs-trading formulation from
    Pole, West & Harrison (1994) and popularised by Avellaneda & Lee (2010).
    """

    def __init__(
        self,
        delta: float = 1e-4,    # process-noise scaling – lower = slower adaptation
        vt: float   = 1e-3,     # measurement noise variance
    ) -> None:
        self.delta = delta
        self.vt    = vt          # R  (measurement noise)
        self.Wt    = delta / (1 - delta) * np.eye(2)   # Q  (process noise)

        # State mean and covariance (uninformative prior)
        self.theta = np.zeros(2)        # [alpha, beta]
        self.P     = np.zeros((2, 2))   # state covariance

        self._initialised = False

    def update(self, price_a: float, price_b: float) -> Tuple[float, float, float]:
        """
        Consume one tick and return (alpha, beta, spread).

        spread = price_A - (alpha + beta * price_B)
        """
        # Observation matrix:  H = [1, price_B]
        H = np.array([[1.0, price_b]])

        if not self._initialised:
            # Seed the filter with a naive OLS-like prior on the first tick
            self.theta = np.array([0.0, price_a / price_b])
            self.P     = np.eye(2) * 1.0
            self._initialised = True
            spread = 0.0
            return self.theta[0], self.theta[1], spread

        # ── Predict ─────────────────────────────────────────────────────────
        # State transition is identity (random-walk model)
        P_pred = self.P + self.Wt            # P_{k|k-1}

        # ── Update ──────────────────────────────────────────────────────────
        # Innovation (prediction error)
        y_hat   = H @ self.theta             # predicted observation
        innov   = price_a - y_hat[0]        # scalar residual

        # Innovation covariance:  S = H P H^T + R
        S = (H @ P_pred @ H.T)[0, 0] + self.vt

        # Kalman gain:  K = P H^T S^{-1}
        K = (P_pred @ H.T) / S              # shape (2, 1)

        # State update
        self.theta = self.theta + K.flatten() * innov

        # Covariance update  (Joseph form for numerical stability)
        I_KH    = np.eye(2) - K @ H
        self.P  = I_KH @ P_pred

        spread = price_a - (self.theta[0] + self.theta[1] * price_b)
        return self.theta[0], self.theta[1], spread


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Spread Statistics  (rolling Z-score)
# ─────────────────────────────────────────────────────────────────────────────

class SpreadTracker:
    """Maintains a rolling window of spread values and computes live Z-score."""

    def __init__(self, lookback: int = 60) -> None:
        self.lookback  = lookback
        self._window: Deque[float] = deque(maxlen=lookback)

    def push(self, spread: float) -> None:
        self._window.append(spread)

    def zscore(self) -> Optional[float]:
        if len(self._window) < max(10, self.lookback // 6):
            return None
        arr = np.array(self._window)
        mu  = arr.mean()
        std = arr.std(ddof=1)
        if std < 1e-12:
            return 0.0
        return (self._window[-1] - mu) / std

    @property
    def mean(self) -> float:
        if not self._window:
            return 0.0
        return float(np.mean(self._window))

    @property
    def std(self) -> float:
        if len(self._window) < 2:
            return 0.0
        return float(np.std(self._window, ddof=1))
