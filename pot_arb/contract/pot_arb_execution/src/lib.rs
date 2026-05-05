//! # PotArb Execution Contract
//!
//! Trustless on-chain execution layer for the PotArb statistical arbitrage protocol.
//! Deployed on Portaldot (Substrate / ink! 5.x).
//!
//! ## Architecture
//!   - Holds a mock two-token liquidity pool (TokenA / TokenB)
//!   - Exposes `execute_arb` which is called by the off-chain Kalman-filter engine
//!   - Enforces constant-product AMM math on every swap
//!   - Emits a `TradeExecuted` event for every successful arbitrage leg
//!   - Charges gas natively through the standard ink! weight mechanism

#![cfg_attr(not(feature = "std"), no_std, no_main)]

use primitive_types::U256;

#[ink::contract]
mod pot_arb_execution {
    use primitive_types::U256;

    // -----------------------------------------------------------------------
    // Storage
    // -----------------------------------------------------------------------

    /// Direction of the arbitrage swap: buy TokenA with TokenB, or the reverse.
    #[derive(scale::Decode, scale::Encode, Clone, Copy, PartialEq, Eq, Debug)]
    #[cfg_attr(
        feature = "std",
        derive(scale_info::TypeInfo, ink::storage::traits::StorageLayout)
    )]
    pub enum SwapDirection {
        /// Sell TokenB to receive TokenA  (price_B > fair, buy cheap A)
        BuyA,
        /// Sell TokenA to receive TokenB  (price_A > fair, buy cheap B)
        BuyB,
    }

    /// Persistent state of the liquidity pool.
    #[ink(storage)]
    pub struct PotArbExecution {
        /// Reserve of synthetic TokenA (18-decimal fixed-point, stored as u128)
        reserve_a: u128,
        /// Reserve of synthetic TokenB (18-decimal fixed-point, stored as u128)
        reserve_b: u128,
        /// Privileged off-chain engine address – only this account may call execute_arb
        authorized_engine: AccountId,
        /// Monotonically-increasing trade counter (useful for indexing events)
        trade_count: u64,
        /// Accumulated profit captured by all arbitrage legs (in TokenB units)
        total_profit: u128,
    }

    // -----------------------------------------------------------------------
    // Events
    // -----------------------------------------------------------------------

    /// Emitted on every successfully executed arbitrage trade.
    #[ink(event)]
    pub struct TradeExecuted {
        /// Sequential trade identifier
        #[ink(topic)]
        trade_id: u64,
        /// Which swap direction was taken
        direction: SwapDirection,
        /// Gross amount of input token sent into the pool
        amount_in: u128,
        /// Net amount of output token received from the pool
        amount_out: u128,
        /// Profit captured on this leg (amount_out minus break-even threshold)
        spread_captured: u128,
        /// Expected minimum profit declared by the engine at call-time
        expected_profit: u128,
        /// Block timestamp at execution (milliseconds since epoch)
        execution_timestamp: u64,
    }

    // -----------------------------------------------------------------------
    // Errors
    // -----------------------------------------------------------------------

    #[derive(scale::Decode, scale::Encode, Debug, PartialEq, Eq)]
    #[cfg_attr(feature = "std", derive(scale_info::TypeInfo))]
    pub enum ArbError {
        /// Caller is not the authorised off-chain engine
        Unauthorised,
        /// amount_in is zero – nothing to swap
        ZeroAmount,
        /// Pool reserves are exhausted; cannot continue
        InsufficientLiquidity,
        /// The swap would yield less than expected_profit – revert to protect engine
        ProfitBelowThreshold,
        /// Arithmetic overflow detected
        Overflow,
    }


}
