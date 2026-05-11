# PotArb

**Decentralised Statistical Arbitrage on Portaldot** — Kalman Filter + ink! 5.x

PotArb is a fully on-chain statistical arbitrage protocol consisting of:

1. **ink! Smart Contract** (`contract/`) — A constant-product AMM pool deployed on Portaldot (Substrate) that executes trustless swaps with a 30 bps fee.
2. **Kalman Filter Engine** (`engine/`) — An off-chain Python engine that monitors synthetic price feeds, estimates fair value via a Kalman filter, and submits `execute_arb` transactions when the Z-score breaches configurable thresholds.

## Architecture

```
┌──────────────────────────┐       RPC / WebSocket        ┌─────────────────────┐
│   Off-Chain Engine       │ ──────────────────────────▶  │  Portaldot Node     │
│   (Python + Kalman)      │                              │  (Substrate)        │
│                          │  ◀── Events / Finality ───── │                     │
│  • Synthetic price feed  │                              │  ┌───────────────┐  │
│  • Z-score detection     │                              │  │ PotArb ink!   │  │
│  • Trade submission      │                              │  │ Contract      │  │
└──────────────────────────┘                              │  └───────────────┘  │
                                                          └─────────────────────┘
```

## Quick Start

See [DEMO_GUIDE.md](DEMO_GUIDE.md) for full step-by-step instructions.

```bash
# 1. Build the contract
cd pot_arb/contract/pot_arb_execution
cargo contract build --release

# 2. Run unit tests
cargo test

# 3. Install Python deps
cd ../../engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 4. Run in dry-run mode
python main.py --dry-run
```

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Smart Contract | Rust / ink! 5.x / WASM |
| Blockchain | Substrate (Portaldot) |
| Quant Engine | Python 3.10+ / NumPy |
| RPC Bridge | substrate-interface |
| AMM Model | Constant-product (x·y=k) with 30 bps fee |
| Signal | Kalman filter + Z-score threshold |

## License

MIT
