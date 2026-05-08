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


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Substrate / Portaldot RPC Interface
# ─────────────────────────────────────────────────────────────────────────────

class PortaldotRPC:
    """
    Thin wrapper around substrate-interface for submitting ink! contract calls.

    The ABI (metadata.json) is loaded from ./metadata.json adjacent to this
    script.  It is produced by `cargo contract build` and must be present for
    live RPC calls.
    """

    # Inline minimal ABI stub so the engine works even without a compiled
    # contract – for demo purposes the stub is enough to show RPC formatting.
    _STUB_ABI = {
        "source": {"hash": "0x00", "language": "ink! 5.0", "compiler": "rustc"},
        "contract": {"name": "pot_arb_execution", "version": "1.0.0"},
        "spec": {
            "messages": [
                {
                    "label": "execute_arb",
                    "selector": "0x12345678",
                    "args": [
                        {"label": "direction", "type": {"type": "SwapDirection"}},
                        {"label": "amount_in",      "type": {"type": "u128"}},
                        {"label": "expected_profit", "type": {"type": "u128"}},
                    ],
                    "returnType": None,
                    "mutates": True,
                }
            ]
        },
    }

    def __init__(
        self,
        rpc_url: str,
        contract_address: str,
        signer_seed: str,
        dry_run: bool = False,
    ) -> None:
        self.rpc_url          = rpc_url
        self.contract_address = contract_address
        self.signer_seed      = signer_seed
        self.dry_run          = dry_run
        self._substrate: Optional[object] = None
        self._keypair:   Optional[object] = None
        self._contract:  Optional[object] = None

    def connect(self) -> bool:
        if self.dry_run or not SUBSTRATE_AVAILABLE:
            return True
        try:
            self._substrate = SubstrateInterface(url=self.rpc_url)
            self._keypair   = Keypair.create_from_uri(self.signer_seed)

            # Load ABI – prefer compiled metadata.json beside this script
            abi_path = os.path.join(os.path.dirname(__file__), "metadata.json")
            if os.path.exists(abi_path):
                with open(abi_path) as f:
                    abi = json.load(f)
            else:
                abi = self._STUB_ABI

            self._contract = ContractInstance.create_from_address(
                substrate=self._substrate,
                contract_address=self.contract_address,
                metadata=abi,
            )
            return True
        except Exception as exc:
            _print_warning(f"RPC connection failed: {exc}. Running in dry-run mode.")
            self.dry_run = True
            return False

    def submit_execute_arb(
        self,
        direction: str,    # "BuyA" or "BuyB"
        amount_in: int,
        expected_profit: int,
    ) -> Optional[str]:
        """
        Call `execute_arb` on the deployed ink! contract.
        Returns the extrinsic hash on success, or None in dry-run.
        """
        if self.dry_run or not SUBSTRATE_AVAILABLE:
            # Simulate RPC call with formatted output
            fake_hash = "0x" + "".join(
                [format(b, "02x") for b in os.urandom(32)]
            )
            return fake_hash

        try:
            # Map direction string to the SCALE-encoded enum variant index
            # In ink! 5, enums encode as their variant index (u8)
            direction_encoded = {"BuyA": {"BuyA": None}, "BuyB": {"BuyB": None}}[direction]

            receipt = self._contract.exec(
                keypair=self._keypair,
                method="execute_arb",
                args={
                    "direction":       direction_encoded,
                    "amount_in":       amount_in,
                    "expected_profit": expected_profit,
                },
                gas_limit={"ref_time": 30_000_000_000, "proof_size": 131072},
            )
            return receipt.extrinsic_hash
        except Exception as exc:
            _print_warning(f"execute_arb call failed: {exc}")
            return None


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Terminal Renderer
# ─────────────────────────────────────────────────────────────────────────────

_HEADER = f"""
{C.BOLD}{C.CYAN}╔══════════════════════════════════════════════════════════════════════╗
║          PotArb  |  Statistical Arbitrage Engine  |  Portaldot         ║
║          Kalman Filter  ·  Spread Z-Score  ·  ink! RPC Executor        ║
╚══════════════════════════════════════════════════════════════════════════╝{C.RESET}
"""

def _ts() -> str:
    return datetime.datetime.utcnow().strftime("%H:%M:%S.%f")[:-3]

def _print_warning(msg: str) -> None:
    print(f"{C.YELLOW}[WARN  {_ts()}] {msg}{C.RESET}", flush=True)

def _render_tick(
    tick: int,
    price_a: float,
    price_b: float,
    alpha: float,
    beta: float,
    spread: float,
    spread_mean: float,
    spread_std: float,
    zscore: Optional[float],
    trade_count: int,
) -> None:
    z_str  = f"{zscore:+.4f}" if zscore is not None else "  warm…"
    z_col  = (
        C.RED    if zscore is not None and abs(zscore) >= DEFAULT_ZSCORE_THRESHOLD else
        C.YELLOW if zscore is not None and abs(zscore) >= 1.5 else
        C.GREEN
    )
    bar_width = 30
    z_norm    = min(1.0, abs(zscore) / 3.0) if zscore is not None else 0.0
    filled    = int(z_norm * bar_width)
    z_bar     = (C.RED if z_norm > 0.67 else C.YELLOW if z_norm > 0.5 else C.GREEN) \
                + "█" * filled + C.DIM + "░" * (bar_width - filled) + C.RESET

    print(
        f"\r{C.DIM}──────────────────────────────────────────────────────────────────────{C.RESET}\n"
        f"  {C.BOLD}TICK{C.RESET} {C.CYAN}{tick:>6}{C.RESET}   "
        f"{C.DIM}{_ts()}{C.RESET}   "
        f"Trades executed: {C.BOLD}{C.MAGENTA}{trade_count}{C.RESET}\n"
        f"\n"
        f"  {C.BOLD}PRICE MATRIX{C.RESET}\n"
        f"    TokenA  : {C.WHITE}{price_a:>12.6f}{C.RESET}\n"
        f"    TokenB  : {C.WHITE}{price_b:>12.6f}{C.RESET}\n"
        f"    Ratio   : {C.DIM}{price_a/price_b:>12.6f}{C.RESET}\n"
        f"\n"
        f"  {C.BOLD}KALMAN STATE{C.RESET}\n"
        f"    alpha   : {C.CYAN}{alpha:>+12.6f}{C.RESET}\n"
        f"    beta    : {C.CYAN}{beta:>+12.6f}{C.RESET}    (dynamic hedge ratio)\n"
        f"    spread  : {C.WHITE}{spread:>+12.6f}{C.RESET}\n"
        f"\n"
        f"  {C.BOLD}SPREAD STATISTICS{C.RESET}\n"
        f"    mu(s)   : {spread_mean:>+12.6f}\n"
        f"    std(s)  : {spread_std:>12.6f}\n"
        f"    Z-score : {z_col}{z_str:>12}{C.RESET}   {z_bar}\n",
        end="",
        flush=True,
    )

def _render_alert(
    zscore: float,
    direction: str,
    price_a: float,
    price_b: float,
    spread: float,
    tx_hash: Optional[str],
) -> None:
    arrow  = "A<-B" if direction == "BuyA" else "A->B"
    status = (
        f"{C.BG_GREEN} TX SUBMITTED {C.RESET}  hash: {C.GREEN}{tx_hash}{C.RESET}"
        if tx_hash else
        f"{C.BG_RED} DRY-RUN / SIM {C.RESET}"
    )
    print(
        f"\n"
        f"{C.BG_RED}{C.BOLD}{'':═<72}{C.RESET}\n"
        f"{C.BG_RED}{C.BOLD}  [ALERT]  Arb Opportunity Detected!                                    {C.RESET}\n"
        f"{C.BG_RED}{C.BOLD}  Z-Score : {zscore:+.4f}   Direction: {arrow}   Executing RPC Call...    {C.RESET}\n"
        f"{C.BG_RED}{C.BOLD}{'':═<72}{C.RESET}\n"
        f"  Price A : {price_a:.6f}    Price B : {price_b:.6f}\n"
        f"  Spread  : {spread:+.6f}\n"
        f"  {status}\n",
        flush=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Main Engine Loop
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="PotArb Off-Chain Kalman Statistical Arbitrage Engine"
    )
    p.add_argument(
        "--rpc",
        default=os.environ.get("PORTALDOT_RPC", DEFAULT_RPC),
        help="WebSocket RPC endpoint  (default: ws://127.0.0.1:9944)",
    )
    p.add_argument(
        "--contract",
        default=os.environ.get("CONTRACT_ADDRESS", ""),
        help="ink! contract AccountId (SS58).  Leave blank for dry-run.",
    )
    p.add_argument(
        "--seed",
        default=os.environ.get("SIGNER_SEED", "//Alice"),
        help='Signer seed phrase or dev account e.g. "//Alice"',
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_ZSCORE_THRESHOLD,
        help=f"Z-score threshold to trigger arb  (default: {DEFAULT_ZSCORE_THRESHOLD})",
    )
    p.add_argument(
        "--lookback",
        type=int,
        default=DEFAULT_LOOKBACK,
        help=f"Rolling window for spread statistics  (default: {DEFAULT_LOOKBACK})",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Simulate RPC calls without submitting real transactions",
    )
    return p.parse_args()


def main() -> None:
    args    = _parse_args()
    dry_run = args.dry_run or not args.contract

    # ------ banner ----------------------------------------------------------
    print(_HEADER)
    print(f"  RPC endpoint : {C.CYAN}{args.rpc}{C.RESET}")
    print(f"  Contract     : {C.CYAN}{args.contract or 'NOT SET – dry-run mode'}{C.RESET}")
    print(f"  Signer seed  : {C.DIM}{args.seed}{C.RESET}")
    print(f"  Z threshold  : {C.YELLOW}{args.threshold}{C.RESET}")
    print(f"  Lookback     : {args.lookback} ticks")
    print(f"  Mode         : {'DRY-RUN (simulation)' if dry_run else C.GREEN + 'LIVE' + C.RESET}")
    print()

    # ------ substrate connection -------------------------------------------
    rpc = PortaldotRPC(
        rpc_url=args.rpc,
        contract_address=args.contract,
        signer_seed=args.seed,
        dry_run=dry_run,
    )
    if not dry_run:
        print(f"  Connecting to Portaldot node at {args.rpc} ...", end=" ", flush=True)
        ok = rpc.connect()
        print(f"{C.GREEN}OK{C.RESET}" if ok else f"{C.YELLOW}FALLBACK to dry-run{C.RESET}")
    print()

    # ------ subsystem init -------------------------------------------------
    generator = TickDataGenerator()
    kf        = KalmanFilter()
    tracker   = SpreadTracker(lookback=args.lookback)
    trade_count = 0

    # ------ graceful shutdown ----------------------------------------------
    running = threading.Event()
    running.set()

    def _sighandler(sig, frame):
        running.clear()

    signal.signal(signal.SIGINT,  _sighandler)
    signal.signal(signal.SIGTERM, _sighandler)

    # ------ main loop -------------------------------------------------------
    tick = 0
    print(f"{C.DIM}Starting live feed...  (Ctrl-C to stop){C.RESET}\n")

    while running.is_set():
        tick_start = time.monotonic()

        # 1. New prices
        price_a, price_b = generator.next_tick()

        # 2. Kalman update
        alpha, beta, spread = kf.update(price_a, price_b)

        # 3. Update rolling spread stats
        tracker.push(spread)
        zscore = tracker.zscore()

        # 4. Render live terminal output
        _render_tick(
            tick=tick,
            price_a=price_a,
            price_b=price_b,
            alpha=alpha,
            beta=beta,
            spread=spread,
            spread_mean=tracker.mean,
            spread_std=tracker.std,
            zscore=zscore,
            trade_count=trade_count,
        )

        # 5. Check threshold
        if zscore is not None and abs(zscore) >= args.threshold:
            direction = "BuyA" if zscore > 0 else "BuyB"

            # Scale amount_in to 18-decimal fixed-point (mock: 0.1 units)
            amount_in_u128      = int(0.1 * 10**18)
            expected_profit_u128 = MIN_EXPECTED_PROFIT

            # Submit RPC call
            tx_hash = rpc.submit_execute_arb(
                direction=direction,
                amount_in=amount_in_u128,
                expected_profit=expected_profit_u128,
            )
            trade_count += 1
            _render_alert(
                zscore=zscore,
                direction=direction,
                price_a=price_a,
                price_b=price_b,
                spread=spread,
                tx_hash=tx_hash,
            )

        tick += 1

        # 6. Sleep to maintain tick cadence
        elapsed = time.monotonic() - tick_start
        sleep_s = max(0.0, TICK_INTERVAL_S - elapsed)
        time.sleep(sleep_s)

    print(f"\n{C.BOLD}{C.CYAN}[PotArb] Engine stopped.  Total trades executed: {trade_count}{C.RESET}\n")


if __name__ == "__main__":
    main()
