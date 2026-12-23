# Anthropic Rattle & AnTT High-Frequency Efficiency + Soundness Benchmark Report

- Generated UTC: `2026-12-23T00:37:39+00:00`
- Workload A: **1,000,000 fixed-point delta-neutral OU + GLFT + Margin Guard ticks** (8-asset lockstep)
- Bit-Exact 64-bit FNV-1a Checksum Parity Across All **6 Runtimes**: **`a569f1814c262d5a`** (`match=True`)

## 1. Runtime Execution Efficiency (1,000,000 Fixed-Point 8-Asset Ticks)

| Runtime / Rattle Variant | Throughput (M ticks/s) | Speedup vs Python | Mean (ns/tick) | p50 (ns) | p99 (ns) | p99.9 (ns) | Checksum |
|---|---:|---:|---:|---:|---:|---:|---|
| Python 3.12 Fixed-Point Reference | **0.060** | 1.0x | 16715.40 | 16385.40 | 24366.00 | 37644.10 | `a569f1814c262d5a` |
| Node.js v26 V8 BigInt Mirror | **0.400** | 6.7x | 2502.44 | 2397.50 | 6091.50 | 23419.80 | `a569f1814c262d5a` |
| Rattle Variant 0 (Plain Spec-Twin .rt) | **16.432** | 274.8x | 60.86 | 57.62 | 131.33 | 501.55 | `a569f1814c262d5a` |
| Rattle Variant 1 (Branchless SoA .rt) | **15.915** | 266.1x | 62.83 | 61.49 | 139.97 | 193.74 | `a569f1814c262d5a` |
| Rattle Variant 2 (4-Lane AVX2 SIMD .rt) | **19.955** | 333.7x | 50.11 | 47.27 | 122.15 | 193.03 | `a569f1814c262d5a` |
| Rattle Variant 3 (8-Lane Dual-YMM AVX2 .rt) | **15.851** | 265.1x | 63.09 | 47.76 | 240.68 | 3203.44 | `a569f1814c262d5a` |

## 1B. Real Millisecond `aggTrades` Event-Driven Replay (`hf_tick_sim.rt` vs Python)
- Dataset: **250,000 SHA-256 verified real `NEARUSDT` Spot+Perp millisecond ticks** (pipelined `+15ms` quote/hedge latency + FIFO `$1,500` queue + Taylor-Padé Hawkes shield + `GTX` Post-Only)
- Bit-Exact `trace_checksum` Parity: **`5284871a0939d2e8`** (`parity_ok=True`, `legs=2189`)
- Python Reference (`hf_engine.simulate_hf_ticks_py`): **0.082 M ticks/s** (3033.6 ms)
- Native Rattle (`hf_tick_sim.rt`): **7.730 M ticks/s** (32.34 ms) — **93.8x faster**!

## 2. x86-64 AVX2 Hardware Vectorization Audit (`objdump -d -M intel`)
- Audited symbol: `_RNvCs3WxRDUAgBkm_13rattle_kernel19step_arb_simd_8lane`
- Total instructions: **417** | 256-bit AVX2 `ymm` instructions: **159**
- Top vector opcodes: `vpcmpgtq` (32), `vmovdqa` (17), `vmovdqu` (16), `vpandn` (12), `vpblendvb` (12), `vpsubq` (12), `vpaddq` (10), `vpand` (10), `vpbroadcastq` (9), `vmovups` (8), `vpxor` (6), `vpor` (4)

## 3. Dual-Kernel Formal Verification Efficiency (`antt` + `antt-core --kernel both`)
- Proved Theorems: **88** (`0` holes, `0` axioms)
- `.oantt` Verified Module Artifacts: **120**
- Cold `antt check`: **1709 ms** vs Warm Incremental Cache: **106 ms** (**16.1x speedup**)
- Zero-Elaborator `antt-core --kernel new` (fast): **1279 ms** | `--kernel proved` (Aeneas/Lean-verified): **449 ms** | `--kernel both --hashes`: **878 ms**

## 4. Adversarial Planted-Bug Rejection Gate (10/10 Compile-Time Soundness)
- Compile-Time Soundness Detection: **10/10 REJECTED (100%)**

| Planted Bug ID | Target Contract / Proof | Status | Latency (ms) |
|---|---|---|---:|
| `BUG_1_CROSSED_GLFT_QUOTES` | glft_quotes_never_cross | REJECTED | 1048.4 |
| `BUG_2_SINGLE_LEG_FEE_UNDERCOUNT` | ou_entry_clears_dual_roundtrip_friction | REJECTED | 1054.9 |
| `BUG_3_OVERLEVERED_5X_PERP_SPIKE` | short_perp_solvent_under_90pct_spike | REJECTED | 2383.7 |
| `BUG_4_UNHEDGED_PRICE_SHOCK_LEAK` | exact_hedge_cancels_price_shock_up | REJECTED | 709.6 |
| `BUG_5_NON_COMMUTATIVE_CUBICAL_FILLS` | swap_fills (HIT path boundary) | REJECTED | 971.4 |
| `BUG_6_DROPPED_LINEAR_HEDGE_TICKET` | Linear HedgeTicket (#![deny(unused_must_use)]) | REJECTED | 1213.8 |
| `BUG_7_UNIFIED_MARGIN_OVERLEVERED` | unified_pm_solvent_under_100pct_spike | REJECTED | 2210.5 |
| `BUG_8_CHURN_ROTATION_NO_FRICTION` | rotation_clears_4leg_switch_friction | REJECTED | 2016.2 |
| `BUG_9_FIFO_QUEUE_JUMP_AT_TOUCH` | fifo_at_touch_zero_before_queue_depletes | REJECTED | 1042.7 |
| `BUG_10_EXPLODING_HAWKES_KERNEL` | hawkes_decay_bounded_unit | REJECTED | 1554.2 |

