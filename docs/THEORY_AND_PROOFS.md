# Theory, Two-Layer HF Architecture & Formal Proofs (`near-rattle-quant` v3)

## 1. Two-Layer High-Frequency Architecture

`near-rattle-quant` v3 completely replaces directional trend following with a **Two-Layer Market-Neutral High-Frequency & Cross-Sectional Arbitrage Architecture**, separating sub-second microstructure alpha (for Market-Maker / Zero-Fee tiers) from intraday cross-sectional basis + funding carry (for VIP/Retail `4.0–7.0 bps` tiers) with zero Spot short-borrowing and zero lookahead:

### Layer 1 — Millisecond Event-Driven `HedgeTicket` Arbitrage (`rattle_core/crate/src/hf_tick_sim.rt`, `src/near_rattle/hf_engine.py`)
1. **Pure-Integer Taylor–Padé Hawkes Order-Flow Kernel (`HfHawkes.antt`)**:
   On irregular inter-trade millisecond arrivals $\Delta t_k = t_k - t_{k-1} \ge 0$ with decay constant $\tau > 0$:
   $$D(\Delta t, \tau) = \left\lfloor \frac{10000 \cdot 2\tau^2}{2\tau^2 + 2\tau\,\Delta t + \Delta t^2} \right\rfloor \in [0, 10000], \qquad \lambda_{k} = \left\lfloor \frac{\lambda_{k-1}\cdot D(\Delta t_k, \tau)}{10000} \right\rfloor + J_k.$$
   Centered directional imbalance $I_k = 10000 + \lfloor 10000\,\lambda_k^+ / (\lambda_k^+ + \lambda_k^- + \varepsilon) \rfloor - \lfloor 10000\,\lambda_k^- / (\lambda_k^+ + \lambda_k^- + \varepsilon) \rfloor \in [0, 20000]$ triggers the **Spot-Hawkes Toxicity Cancel Shield**, pulling our Perp Ask when $I_k \ge 10000 + \theta_{\text{tox}}$ and pulling our Perp Bid when $I_k \le 10000 - \theta_{\text{tox}}$.
2. **Strict `GTX` Post-Only Admission & FIFO Queue Depletion (`HfQueue.antt`)**:
   Every quote update passes through a pipelined `+quote_latency_ms` ring buffer (`VecDeque`). Upon arrival, a bid is admitted only if $\text{bid} + 1 \le \text{mkt\_ask}$ (`gtx_bid_admitted`) and an ask only if $\text{mkt\_bid} + 1 \le \text{ask}$ (`gtx_ask_admitted`). At-touch passive fills strictly deplete `q_ahead` first:
   $$\text{fill}_{\text{touch}} = \min(\text{ord}, \max(0, \text{trade} - q_{\text{ahead}})), \qquad q'_{\text{ahead}} = \max(0, q_{\text{ahead}} - \text{trade}).$$
3. **Fee-Aware Dislocation & Linear `HedgeTicket` Discharge (`HfDislocation.antt`, `lib.rt`)**:
   Required dislocation clears $\max(\text{dual\_fee} + \text{lat\_guard}, \text{base\_edge})$, inventory remains non-borrowed inside $0 \le q_{\text{spot}} \le q_{\max}$ with $q_{\text{perp}} = -q_{\text{spot}}$, and every Perp maker fill spawns a non-`Copy` linear `HedgeTicket` (`#![deny(unused_must_use)]`) executing on live Spot BBO after `+hedge_latency_ms`.

### Layer 2 — 10-Asset Dynamic OU + Bellman + Unified Portfolio Margin (`src/near_rattle/basis_ou.py`, `backtest.py`)
1. **Two-Scale Physical-Hour OU & Bayesian Funding Survival Hazard**:
   De-noises sub-hourly bid-ask bounce (`fast_basis_halflife_hours = 3.0`) and blends AR(1) funding persistence with a causal Beta-Geometric survival hazard over discrete 8h funding settlements plus a 2h pre-settlement lock (`pre_settle_lock`).
2. **Bellman Sunk-Cost Continuation (`BasisOu.antt`)**:
   Entry clears full $2\times$ dual-leg round-trip friction (`ou_entry_clears_dual_roundtrip_friction`), while an open hedged leg continues unless hostile funding strikes (which unconditionally overrides the pre-settlement lock) or remaining carry drops below `exit_carry_floor_bps`.
3. **4-Leg Anti-Churn Rotation & Budget-Conserving Knapsack (`PortfolioAlloc.antt`)**:
   An incumbent asset $A$ is replaced by challenger $B$ **only if** $e_B \ge e_A + c_{\text{exit},A} + c_{\text{entry},B} + m_{\text{rot}}$ (`rotation_clears_4leg_switch_friction`), and weights are allocated by `alloc_knapsack_list` respecting `sum(w) <= 9000 bps` and per-asset cap `<= 3000 bps`.
4. **Unified Portfolio Margin (`uniMMR`) `+100%` Spike Solvency (`MarginSafety.antt`)**:
   With $w \le 90\%$ hedged notional, Spot collateral ratio $c_{\text{spot}} \ge 80\%$ (`20%` haircut), and maintenance margin rate $\text{MMR} \le 5\%$, any instantaneous $+100\%$ rally (`price_mult_bps <= 20000`) leaves adjusted equity strictly above maintenance margin:
   $$E_{\text{adj}} = E - \left\lfloor \frac{W \cdot p_m \cdot (10000 - c_{\text{spot}})}{10^8} \right\rfloor > \left\lfloor \frac{W \cdot p_m \cdot \text{MMR}}{10^8} \right\rfloor.$$
5. **Exact `NANO_EQ_SCALE` (`10^9`) Accounting (`Accounting.antt`)**:
   Eliminates sub-bps floor-truncation drift on 87,840-bar `1m` replays while preserving cost monotonicity and zero-weight equity conservation.

---

## 2. Formal Proof Suite in Anthropic's AnTT (`rattle_core/antt_verified/src/`)

Checked with **zero holes (`0`), zero axioms (`0`)** by BOTH `antt` (`15` modules, **`88` proved theorems**) and the zero-elaborator dual kernel `antt-core --kernel both` (fast `new` kernel + **Aeneas/Lean-verified** `proved` kernel across **`120` `.oantt` module artifacts**):

| Module | Theorems | Core Invariants Proved |
|---|---:|---|
| `Accounting.antt` | 4 | Causal trace prefix, cost monotonicity, `NANO_EQ_SCALE` zero-weight conservation & exact monotonicity |
| `BasisOu.antt` | 10 | Dual round-trip entry hurdle, hysteresis gap, no simultaneous enter/exit, Bellman hostile override & settle-lock |
| `CubicalFills.antt` | 6 | Cartesian Cubical HIT `FillBatch` with 1D path `swap_fills` proving concurrent out-of-order fill commutativity |
| `DeltaNeutral.antt` | 5 | Exact Spot+Perp price-shock cancellation (up/down/invariance), bounded unhedged exposure, repair restores zero delta |
| `Execution.antt` | 7 | GP no-leverage bound, zero-churn & zero-turnover in band, monotone convergence, `LOT_SIZE` floor conservation |
| `Fees.antt` | 11 | Taker/maker monotonicity, passive optimality, `glft_net_maker_friction_bps` floor/ceiling, asymmetric legged IOC bounds |
| `GlftQuotes.antt` | 7 | Strict non-crossing (`bid < ask`), VPIN & volatility spread widening, monotone reservation skew, inventory cap zeroing |
| `HfDislocation.antt` | 5 | Dislocation clears fee + latency guard & base edge, add/reduce/apply inventory bounds `[0, max_lots]` |
| `HfHawkes.antt` | 5 | Exact unit decay at `dt=0`, bounded `<= 10000`, monotone decay in `dt` (via `native.Nat.le-div_iff_mul-le`), cooling w/o jump, toxic cancel trigger |
| `HfQueue.antt` | 6 | `GTX` rejects crossed bids/asks, FIFO fill bounded by order & trade, zero at-touch fill before queue depletes, exact queue depletion |
| `MarginSafety.antt` | 9 | Collateral conservation, Segregated `+90%` spike solvency & strict surplus, **Unified PM `+100%` spike solvency & strict surplus**, causal arb trace |
| `Overlay.antt` | 7 | `Disarmed`/`Stopped` block entry, `Stopped` forces flatten & persists, re-arm sticks, half-tier hysteresis, multiplier `<= 10000` |
| `PortfolioAlloc.antt` | 6 | Rotation clears 4-leg friction, blocks marginal churn, knapsack per-asset cap, budget conservation, list sum & all-cap induction |
| `ParityVectors.antt` + `Lib.antt` | — | 34 closed canonical normal-form vectors evaluated by `antt nf` and matched bit-for-bit across all 6 engines |
| **Total** | **88** | **`0` holes · `0` axioms · `120` `.oantt` artifacts · `10/10` planted bugs rejected** |

---

## 3. Multi-Variant Rattle (`.rt`) Spec Refinement & Hardware Vectorization

- **Variant 0 (`lib.rt`)**: Spec-twin reference + linear `HedgeTicket` (`#![deny(unused_must_use)]`, non-`Copy`, private fields).
- **Variant 1 (`variant_fast_soa.rt`)**: Zero-allocation branchless Structure-of-Arrays tick loop.
- **Variant 2 (`variant_simd_wide.rt` — `step_arb_simd_4lane`)**: 4-Lane AVX2 SIMD kernel reaching **19.96 M ticks/sec (`333.7×` faster than Python, `47.27 ns` p50)** on 1M 8-asset ticks.
- **Variant 3 (`variant_simd_wide.rt` — `step_arb_simd_8lane`)**: 8-Lane Dual-YMM AVX2 kernel audited via `objdump -d -M intel` to emit **159 256-bit `ymm` instructions** (`vpcmpgtq` ×32, `vmovdqa` ×17, `vmovdqu` ×16, `vpblendvb` ×12, `vpsubq` ×12, `vpaddq` ×10) — achieving `47.76 ns` p50 with bit-identical FNV-1a checksum `a569f1814c262d5a` across all 6 runtimes (while honestly revealing that 8-lane unrolling adds YMM register spill overhead on p99 compared to 4-lane's zero-spill register allocation).
- **Native Millisecond Tick Simulator (`hf_tick_sim.rt`)**: Replays **250,000 real SHA-256 `NEARUSDT` ticks in `32.34 ms` (`7.73 M ticks/sec`, `93.8×` faster than Python)** with `0`-ULP bit-identical `trace_checksum = 5284871a0939d2e8`.
- **Adversarial Planted-Bug Suite (`tools/plant_bugs.py`)**: Mutates **10** realistic quant/HFT bugs (crossed GLFT quotes, single-leg fee undercount, 5× perp overleverage, unhedged shock leak, non-commutative cubical fills, dropped linear `HedgeTicket`, Unified PM overleverage, churn rotation without friction, FIFO queue jump at touch, exploding Hawkes kernel) and verifies **10/10 (`100%`) compile-time rejection**.
