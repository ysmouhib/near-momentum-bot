# Anthropic Rattle & AnTT Efficiency + Soundness Benchmark Report

- Generated UTC: `2026-12-22T22:53:45+00:00`
- Workload: **1,000,000 fixed-point delta-neutral OU + GLFT + Margin Guard ticks** (4-asset lockstep)
- Bit-Exact 64-bit FNV-1a Checksum Parity Across All 5 Runtimes: **`638691f260cca34c`** (`match=True`)

## 1. Runtime Execution Efficiency (1,000,000 Ticks)

| Runtime / Rattle Variant | Throughput (M ticks/s) | Speedup vs Python | Mean (ns/tick) | p50 (ns) | p99 (ns) | p99.9 (ns) | Checksum |
|---|---:|---:|---:|---:|---:|---:|---|
| Python 3.12 Fixed-Point Reference | **0.075** | 1.0x | 13372.23 | 12595.90 | 20107.90 | 21627.00 | `638691f260cca34c` |
| Node.js v26 V8 BigInt Mirror | **0.542** | 7.2x | 1845.84 | 1652.80 | 3712.80 | 12442.30 | `638691f260cca34c` |
| Rattle Variant 0 (Plain Spec-Twin .rt) | **17.842** | 238.5x | 56.05 | 49.29 | 150.67 | 496.42 | `638691f260cca34c` |
| Rattle Variant 1 (Branchless SoA .rt) | **19.365** | 258.9x | 51.64 | 47.84 | 97.78 | 155.76 | `638691f260cca34c` |
| Rattle Variant 2 (4-Lane AVX2 SIMD .rt) | **22.650** | 302.8x | 44.15 | 39.53 | 110.80 | 540.86 | `638691f260cca34c` |

## 2. x86-64 AVX2 Hardware Vectorization Audit (`objdump -d -M intel`)
- Audited symbol: `_RNvCs3WxRDUAgBkm_13rattle_kernel19step_arb_simd_4lane`
- Total instructions: **314** | 256-bit AVX2 `ymm` instructions: **80**
- Top vector opcodes: `vpcmpgtq` (16), `vpbroadcastq` (9), `vmovdqu` (8), `vpandn` (6), `vpblendvb` (6), `vpsubq` (6), `vpaddq` (5), `vpand` (5), `vmovups` (4), `vpxor` (3), `vmovdqa` (3), `vpor` (2)

## 3. Dual-Kernel Formal Verification Efficiency (`antt` + `antt-core --kernel both`)
- Proved Theorems: **54** (`0` holes, `0` axioms)
- `.oantt` Verified Module Artifacts: **112**
- Cold `antt check`: **2030 ms** vs Warm Incremental Cache: **104 ms** (**19.5x speedup**)
- Zero-Elaborator `antt-core --kernel new` (fast): **314 ms** | `--kernel proved` (Aeneas/Lean-verified): **389 ms** | `--kernel both --hashes`: **705 ms**

## 4. Adversarial Planted-Bug Rejection Gate (Rule #12)
- Compile-Time Soundness Detection: **6/6 REJECTED (100%)**

| Planted Bug ID | Target Contract / Proof | Status | Latency (ms) |
|---|---|---|---:|
| `BUG_1_CROSSED_GLFT_QUOTES` | glft_quotes_never_cross | REJECTED | 914.2 |
| `BUG_2_SINGLE_LEG_FEE_UNDERCOUNT` | ou_entry_clears_dual_roundtrip_friction | REJECTED | 890.9 |
| `BUG_3_OVERLEVERED_5X_PERP_SPIKE` | short_perp_solvent_under_90pct_spike | REJECTED | 1927.6 |
| `BUG_4_UNHEDGED_PRICE_SHOCK_LEAK` | exact_hedge_cancels_price_shock_up | REJECTED | 609.6 |
| `BUG_5_NON_COMMUTATIVE_CUBICAL_FILLS` | swap_fills (HIT path boundary) | REJECTED | 836.2 |
| `BUG_6_DROPPED_LINEAR_HEDGE_TICKET` | Linear HedgeTicket (#![deny(unused_must_use)]) | REJECTED | 1020.4 |

