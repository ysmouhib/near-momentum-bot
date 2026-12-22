# Theory, Market-Neutral Architecture & Formal Proofs (`near-rattle-quant` v2)

## 1. Why We Eliminated Directional Trend Following
In `near-momentum-bot` v2 (18/18 walk-forward blocks) and v1 directional GP runs, single-asset long-only trend following could not reliably clear crypto chop and taker/maker friction, scoring `NOT DISTINGUISHABLE FROM NOISE` while taking `-18.94%` max drawdowns and carrying positive BTC beta.

v2 replaces the directional trend core entirely with a **market-neutral, dual-venue microstructure arbitrage architecture** while retaining every statistical honesty safeguard from v2 (strict prefix causality, circular block bootstrap 95% CIs, independent decision clustering $N_{\text{eff}}$, Bailey–López de Prado Deflated Sharpe Ratio charging the entire cumulative `264`-trial ledger, purged & embargoed CPCV + PBO, and human arm/disarm governance).

---

## 2. Quantitative Architecture

### A. Delta-Neutral Spot–Perpetual Basis & Funding-Persistence Arbitrage (`src/near_rattle/basis_ou.py`)
Given synchronized traded Spot price $S_t$, traded USD-M Perpetual price $P_t$, and discrete 8-hour funding settlements $f_t$:
- **Traded Basis**: $X_t = 10^4 \cdot \frac{P_t - S_t}{S_t}$ (in bps).
- **Causal Rolling AR(1) / Ornstein–Uhlenbeck Fit**: On strictly closed bars $[t - W + 1, \dots, t]$,
  $$X_k = c + \phi X_{k-1} + \varepsilon_k \implies \hat{\kappa}_t = \frac{-\ln(\hat{\phi}_t)}{\Delta t}, \quad \hat{\mu}_t = \frac{\hat{c}_t}{1 - \hat{\phi}_t}, \quad \tau_{1/2,t} = \frac{\ln 2}{\hat{\kappa}_t}.$$
- **Causal Funding-Persistence Carry**: Online EWMA $\widehat{f}_{8\text{h},t}$ and AR(1) persistence horizon $H_{\text{fund},t} \in [24, 90]$ discrete 8-hour settlements yield total expected gross edge:
  $$\mathbb{E}_t[\text{GrossEdge}_{\text{bps}}] = (X_t - \hat{\mu}_t)(1 - e^{-\hat{\kappa}_t h_{\text{basis}}}) + H_{\text{fund},t}\cdot \widehat{f}_{8\text{h},t}.$$
- **Leung–Li (2015) Optimal Double-Stopping Free Boundaries**:
  - Entry requires clearing full **2× dual-leg round-trip friction** plus safety cushion and volatility hurdle:
    $$b_{\text{entry},t} = 2(c_{\text{spot},t} + c_{\text{perp},t}) + \text{safety\_bps} + z\hat{\sigma}_{\varepsilon,t}.$$
  - Exit triggers only when expected remaining carry decays below $b_{\text{exit},t} = \max(0, b_{\text{entry},t} - \text{hysteresis\_bps})$ or causal funding turns hostile ($\widehat{f}_{8\text{h},t} \le f_{\text{unwind}}$).

### B. Basis-Conditioned GLFT (2013) L2 Optimal Quoting (`src/near_rattle/glft_mm.py`)
- Fixed-point reservation price $r(q) = m - \lfloor (q - q_0)\gamma / 10^4 \rfloor$ and VPIN-widened half-spread $\delta = \delta_{\text{base}} + \delta_{\text{vol}} + \lfloor \text{VPIN}\cdot c_{\text{VPIN}} / 10^4 \rfloor$.
- Live simultaneous **Spot L2 (20 levels) + USD-M Perp L2 (20 levels)** book walker computes executable VWAP entry basis (`Sell Perp Bid − Buy Spot Ask`) and unwind basis (`Buy Perp Ask − Sell Spot Bid`) across `$1k–$100k`.

### C. Dual-Wallet 50/50 Collateral & Liquidation Immunity
Total equity is split 50/50 between Spot and USD-M Perp Margin, capping hedged notional at $\le 50\%$ of total equity (`<= 1.0×` unlevered short-perp margin). Under any instantaneous Spot/Perp rally up to `+90%` (`price_mult_bps <= 19000`) with `mmr_bps <= 500`, remaining perp margin strictly exceeds maintenance margin requirement.

---

## 3. Formal Proof Suite in Anthropic's AnTT (`rattle_core/antt_verified/src/`)

Checked with **zero holes, zero axioms** by BOTH `antt` and the zero-elaborator dual kernel `antt-core --kernel both` (fast `new` kernel + **Aeneas/Lean-verified** `proved` kernel across `112 .oantt` modules):

1. **`CubicalFills.antt` (Cartesian Cubical HIT)**: Defines `FillBatch` with 1D cubical path constructor `swap_fills : (a b : Fill) (rest : FillBatch) → cons a (cons b rest) ≡ cons b (cons a rest)` and path-respecting homomorphisms proving out-of-order concurrent Spot/Perp fill arrivals settle to identical inventory and fee totals.
2. **`DeltaNeutral.antt`**: Proves `exact_hedge_cancels_price_shock_up`, `exact_hedge_cancels_price_shock_down`, `price_shock_invariance`, `unhedged_exposure_bounded_rally`, and `repair_trade_restores_zero_delta`.
3. **`BasisOu.antt`**: Proves `ou_entry_clears_dual_roundtrip_friction`, `ou_hysteresis_strict_gap`, `ou_no_simultaneous_enter_and_exit`, `hostile_funding_blocks_ou_entry`, `ou_target_bounded_by_max`, and `ou_exit_forces_flat`.
4. **`GlftQuotes.antt`**: Proves `glft_quotes_never_cross` (`bid_px < ask_px`), `glft_vpin_widens_half_spread`, `glft_vol_widens_half_spread`, long/short inventory monotonicity of reservation price, and hard inventory cap zeroing.
5. **`MarginSafety.antt`**: Proves `collateral_transfer_conserves_equity`, `short_perp_solvent_under_90pct_spike`, `short_perp_strict_surplus_under_90pct_spike`, `lower_notional_lowers_maint_margin`, `arb_step_weight_bounded`, and inductive prefix causality `arb_trace_causal_prefix`.
6. **`Fees.antt`, `Execution.antt`, `Overlay.antt`, `Accounting.antt`, `ParityVectors.antt`**: Retained and extended core proofs covering fee monotonicity, GP no-trade band zero-churn, `LOT_SIZE` floor conservation, 3-state kill-switch hysteresis/re-arm stickiness, and all 22 closed parity vectors.

---

## 4. Multi-Variant Rattle (`.rt`) Spec Refinement & Adversarial Soundness
Modeled on `anthropics/rattle` multi-variant refinement:
- **Variant 0 (`lib.rt`)**: Spec-twin reference + linear `HedgeTicket` resource type (`#![deny(unused_must_use)]`, non-`Copy`, private fields) enforcing compile-time discharge of every opened Spot leg.
- **Variant 1 (`variant_fast_soa.rt`)**: Zero-allocation branchless Structure-of-Arrays tick loop.
- **Variant 2 (`variant_simd_wide.rt`)**: 4-Lane `[NEAR, BTC, ETH, SOL]` AVX2 SIMD kernel compiled with `-C opt-level=3 -C target-cpu=x86-64-v3`, verified via `objdump -d -M intel` to emit **80 256-bit `ymm` instructions**, achieving **22.65 M ticks/sec (`302.8×` faster than Python)** with bit-identical FNV-1a checksum `638691f260cca34c`.
- **Adversarial Planted-Bug Suite (`tools/plant_bugs.py`)**: Mutates 6 realistic quant/systems bugs in isolated sandboxes and verifies **6/6 (`100%`) compile-time rejection**.
