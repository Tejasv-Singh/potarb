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

    // -----------------------------------------------------------------------
    // Implementation
    // -----------------------------------------------------------------------

    impl PotArbExecution {

        // -------------------------------------------------------------------
        // Constructor
        // -------------------------------------------------------------------

        /// Initialise the pool with `initial_a` units of TokenA and
        /// `initial_b` units of TokenB.  The deployer is set as the
        /// authorised engine – call `set_engine` afterwards if needed.
        #[ink(constructor)]
        pub fn new(initial_a: u128, initial_b: u128) -> Self {
            Self {
                reserve_a: initial_a,
                reserve_b: initial_b,
                authorized_engine: Self::env().caller(),
                trade_count: 0,
                total_profit: 0,
            }
        }

        // -------------------------------------------------------------------
        // Core arbitrage executor
        // -------------------------------------------------------------------

        /// Called exclusively by the off-chain Kalman-filter engine when the
        /// Z-score threshold is breached.
        ///
        /// # Arguments
        /// * `direction`       – which synthetic token to buy
        /// * `amount_in`       – gross input amount (18-decimal fixed-point u128)
        /// * `expected_profit` – minimum acceptable profit; reverts if unmet
        ///
        /// # Mechanics
        /// Uses a constant-product AMM formula with a 30 bps swap fee:
        ///
        ///   amount_in_with_fee = amount_in * 997
        ///   amount_out = (amount_in_with_fee * reserve_out)
        ///                / (reserve_in * 1000 + amount_in_with_fee)
        ///
        /// The swap fee approximates realistic DEX costs and lets the engine
        /// validate that the arb spread exceeds fees before submitting.
        #[ink(message)]
        pub fn execute_arb(
            &mut self,
            direction: SwapDirection,
            amount_in: u128,
            expected_profit: u128,
        ) -> Result<u128, ArbError> {
            // ----- access control ------------------------------------------
            let caller = self.env().caller();
            if caller != self.authorized_engine {
                return Err(ArbError::Unauthorised);
            }

            // ----- sanity checks -------------------------------------------
            if amount_in == 0 {
                return Err(ArbError::ZeroAmount);
            }

            // ----- route direction -----------------------------------------
            let (reserve_in, reserve_out) = match direction {
                SwapDirection::BuyA => (self.reserve_b, self.reserve_a),
                SwapDirection::BuyB => (self.reserve_a, self.reserve_b),
            };

            if reserve_in == 0 || reserve_out == 0 {
                return Err(ArbError::InsufficientLiquidity);
            }

            // ----- constant-product AMM with 30 bps fee --------------------
            let amount_in_256 = U256::from(amount_in);
            let reserve_in_256 = U256::from(reserve_in);
            let reserve_out_256 = U256::from(reserve_out);

            let amount_in_with_fee = amount_in_256
                .checked_mul(U256::from(997))
                .ok_or(ArbError::Overflow)?;

            let numerator = amount_in_with_fee
                .checked_mul(reserve_out_256)
                .ok_or(ArbError::Overflow)?;

            let denominator = reserve_in_256
                .checked_mul(U256::from(1000))
                .ok_or(ArbError::Overflow)?
                .checked_add(amount_in_with_fee)
                .ok_or(ArbError::Overflow)?;

            let amount_out_256 = numerator.checked_div(denominator).ok_or(ArbError::Overflow)?;
            let amount_out: u128 = amount_out_256.try_into().map_err(|_| ArbError::Overflow)?;

            // ----- liquidity check -----------------------------------------
            if amount_out == 0 || amount_out > reserve_out {
                return Err(ArbError::InsufficientLiquidity);
            }

            // ----- profit guard --------------------------------------------
            // Profit is defined as: amount_out - amount_in (net gain in units)
            // For a real stat-arb, the engine computes break-even including
            // gas; we just enforce the declared floor here.
            let spread_captured = amount_out.saturating_sub(amount_in);
            if spread_captured < expected_profit {
                return Err(ArbError::ProfitBelowThreshold);
            }

            // ----- update reserves -----------------------------------------
            match direction {
                SwapDirection::BuyA => {
                    self.reserve_b = self.reserve_b
                        .checked_add(amount_in)
                        .ok_or(ArbError::Overflow)?;
                    self.reserve_a = self.reserve_a
                        .checked_sub(amount_out)
                        .ok_or(ArbError::Overflow)?;
                }
                SwapDirection::BuyB => {
                    self.reserve_a = self.reserve_a
                        .checked_add(amount_in)
                        .ok_or(ArbError::Overflow)?;
                    self.reserve_b = self.reserve_b
                        .checked_sub(amount_out)
                        .ok_or(ArbError::Overflow)?;
                }
            }

            self.trade_count = self.trade_count.saturating_add(1);
            self.total_profit = self.total_profit.saturating_add(spread_captured);

            // ----- emit event ----------------------------------------------
            self.env().emit_event(TradeExecuted {
                trade_id: self.trade_count,
                direction,
                amount_in,
                amount_out,
                spread_captured,
                expected_profit,
                execution_timestamp: self.env().block_timestamp(),
            });

            Ok(amount_out)
        }

        // -------------------------------------------------------------------
        // Admin
        // -------------------------------------------------------------------

        /// Transfer engine authority to a new account.  Only the current
        /// authorised engine may call this.
        #[ink(message)]
        pub fn set_engine(&mut self, new_engine: AccountId) -> Result<(), ArbError> {
            if self.env().caller() != self.authorized_engine {
                return Err(ArbError::Unauthorised);
            }
            self.authorized_engine = new_engine;
            Ok(())
        }

        // -------------------------------------------------------------------
        // Read-only queries (getters)
        // -------------------------------------------------------------------

        /// Current pool reserves as (reserve_a, reserve_b)
        #[ink(message)]
        pub fn get_reserves(&self) -> (u128, u128) {
            (self.reserve_a, self.reserve_b)
        }

        /// Spot price: how many units of TokenB per unit of TokenA
        /// Returned as a scaled u128 (multiply by 1e18 for float equivalent)
        #[ink(message)]
        pub fn spot_price_a_in_b(&self) -> u128 {
            if self.reserve_a == 0 {
                return 0;
            }
            // price = reserve_b / reserve_a * 1e18
            let res = U256::from(self.reserve_b)
                .saturating_mul(U256::from(1_000_000_000_000_000_000u128))
                .checked_div(U256::from(self.reserve_a))
                .unwrap_or(U256::zero());
            res.try_into().unwrap_or(0)
        }

        /// Total number of trades executed
        #[ink(message)]
        pub fn get_trade_count(&self) -> u64 {
            self.trade_count
        }

        /// Total accumulated profit captured (in output-token units)
        #[ink(message)]
        pub fn get_total_profit(&self) -> u128 {
            self.total_profit
        }

        /// Authorised engine account
        #[ink(message)]
        pub fn get_authorized_engine(&self) -> AccountId {
            self.authorized_engine
        }
    }

}
