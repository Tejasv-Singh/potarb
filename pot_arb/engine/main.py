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
