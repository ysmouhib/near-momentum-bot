# `near-rattle-quant` v3 — Two-Layer High-Frequency Arbitrage & Anthropic Rattle / AnTT Lab

> **Live Interactive Workbench (GitHub Pages):** [https://ysmouhib.github.io/near-momentum-bot/](https://ysmouhib.github.io/near-momentum-bot/)  
> *Educational & quantitative research software — not financial advice. Defaults to paper/research mode with SHA-256 verified public Binance Spot & USD-M Perpetual data.*

`near-rattle-quant` v3 is a **Two-Layer High-Frequency Market-Neutral Arbitrage Engine** built to push **Anthropic's open-source Rattle (`.rt`) + AnTT (`.antt`)** Cubical proof & native compilation toolchain to its full potential across **3,682,787 real millisecond `aggTrades` ticks** and **10 synchronized Spot + USD-M Perpetual archives (`131,520` 1h bars)**:

1. **Layer 1 (Core Millisecond HFT Engine — MM / Zero-Fee Tiers)**: Native Rattle event-driven **`HedgeTicket` Cross-Venue Arbitrage** (`hf_tick_sim.rt`) quoting `GTX` Post-Only on USD-M Perp anchored to Spot BBO, guarded by a **pure-integer Taylor–Padé Spot-Hawkes Toxicity Cancel Shield**, **FIFO limit-order queue depletion (`$1,500` ahead)**, and pipelined **`+15 ms / +15 ms`** quote & hedge latencies.
2. **Layer 2 (Macro Anchor — VIP/Retail `4.0–7.0 bps` Tiers)**: **10-Asset Dynamic Cross-Sectional OU + Bellman + 4-Leg Anti-Churn Knapsack** under formally proved **Unified Portfolio Margin (`uniMMR` `+100%` spike solvent w/ `20%` Spot collateral haircut)**.

---

## 1. Anthropic Rattle (`.rt`) & Dual-Kernel AnTT (`.antt`) Verification

| Verification & Performance Dimension | Measured Result | Artifact / Source |
|---|---|---|
| **Formal Theorems Proved** | **88 theorems** across 15 modules (`0` holes, `0` axioms) | [`rattle_core/antt_verified/src/`](rattle_core/antt_verified/src/) |
| **Dual-Kernel Zero-Elaborator Audit** | **120 `.oantt` modules PASS** via `antt-core --kernel both` (**Aeneas/Lean-proved**: `449 ms`) | [`tools/run_antt.py`](tools/run_antt.py) |
| **Incremental Verification Speedup** | Cold `1709 ms` → Warm Cache `106 ms` (**16.1× speedup**) | [`reports/rattle_efficiency_benchmark.md`](reports/rattle_efficiency_benchmark.md) |
| **Cartesian Cubical Higher Inductive Type** | `FillBatch` HIT with 1D path `swap_fills` proving concurrent out-of-order Spot/Perp fill commutativity | [`CubicalFills.antt`](rattle_core/antt_verified/src/CubicalFills.antt) |
| **Linear Resource Safety** | Non-`Copy`/non-`Clone` `HedgeTicket` under `#![deny(unused_must_use)]` preventing unhedged legs at compile time | [`rattle_core/crate/src/lib.rt`](rattle_core/crate/src/lib.rt) |
| **Adversarial Planted-Bug Soundness** | **10 / 10 planted bugs REJECTED (`100%`)** at compile time | [`tools/plant_bugs.py`](tools/plant_bugs.py) |
| **x86-64 AVX2 Hardware Vectorization** | **159 emitted 256-bit `ymm` instructions** (`vpcmpgtq`, `vmovdqa`, `vpblendvb`, `vpaddq`, `vpsubq`) in `step_arb_simd_8lane` | [`variant_simd_wide.rt`](rattle_core/crate/src/variant_simd_wide.rt) |
| **6-Engine Bit-Exact Parity (`0` ULP diff)** | `AnTT nf` == `Rattle Plain/SoA/4-Lane/8-Lane AVX2` == `Python` == `Browser/Node V8 BigInt` (**34 vectors** + 1M-tick FNV-1a checksum) | [`tests/test_4way_parity.py`](tests/test_4way_parity.py) |
| **Real Millisecond Tick Replay Speedup** | **7.73 M real `NEARUSDT` ticks/sec** (`32.3 ms` for 250k ticks) — **93.8× faster than Python** with `0`-ULP identical `trace_checksum` | [`hf_tick_sim.rt`](rattle_core/crate/src/hf_tick_sim.rt) |

### 1,000,000-Tick 8-Asset Benchmark (Identical 64-Bit FNV-1a Checksum `a569f1814c262d5a`)

| Runtime / Rattle Variant | Throughput (M ticks/s) | Speedup vs Python | Mean (ns/tick) | p50 (ns) | p99 (ns) |
|---|---:|---:|---:|---:|---:|
| Python 3.12 Fixed-Point Reference | 0.060 | 1.0× | 16,715.40 | 16,385.40 | 24,366.00 |
| Node.js v26 V8 BigInt Mirror | 0.400 | 6.7× | 2,502.44 | 2,397.50 | 6,091.50 |
| Rattle Variant 0 (Plain Spec-Twin `.rt`) | 16.432 | 274.8× | 60.86 | 57.62 | 131.33 |
| Rattle Variant 1 (Branchless SoA `.rt`) | 15.915 | 266.1× | 62.83 | 61.49 | 139.97 |
| **Rattle Variant 2 (4-Lane AVX2 SIMD `.rt`)** | **19.955** | **333.7×** | **50.11** | **47.27** | **122.15** |
| Rattle Variant 3 (8-Lane Dual-YMM AVX2, 159 `ymm`) | 15.851 | 265.1× | 63.09 | 47.76 | 240.68 |

---

## 2. Layer 1 Real-Tick HFT Validation (`3,682,787` SHA-256 Verified Ticks)

Universal USD-normalized config (`+15 ms / +15 ms` quote & hedge latency, `$1,500` FIFO queue ahead, `GTX` Post-Only, Hawkes Cancel Shield `tau=400ms`, zero per-coin tuning; `0 bp` MM/Zero-Fee tier):

| Corpus / Split | Verified Ticks | Legs (Legs/d) | Gross Edge | Net Return | Max DD | 5m Ann. Sharpe | Spot Beta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`NEARUSDT` 7-Day Full (`2026-11-15..21`)** | 1,807,091 | 15,043 (2,149/d) | **+1.50 bps** | **+2.095%** | **-0.081%** | **+17.44** | +0.0072 |
| `NEARUSDT` IS Days 1–4 | 937,113 | 7,029 (1,757/d) | +1.70 bps | +1.098% | -0.070% | +15.69 | +0.0092 |
| **`NEARUSDT` Untouched OOS Days 5–7** | **869,978** | **8,007 (2,669/d)** | **+1.40 bps** | **+0.926%** | **-0.075%** | **+19.83** | **+0.0048** |
| Cross-Asset OOS `SOLUSDT` (6d) | 1,233,377 | 1,437 (239.5/d) | +0.40 bps | +0.059% | -0.289% | +1.73 | — |
| Cross-Asset OOS `DOGEUSDT` (6d) | 642,319 | 1,256 (209.3/d) | +0.70 bps | +0.073% | -1.449% | +0.40 | — |

- **Latency Alpha-Decay (`1..150 ms`)**: `+4.4bp (1ms)` → `+2.0bp (5ms)` → `+1.5bp (15ms)` → `+0.9bp (50ms)` → `+0.4bp (150ms)`.
- **Honest Fee-Tier Frontier**: Profitable from `-0.5bp` (`+2.83%`) through `+1.0bp` (`+0.65%`), breaking even near `~1.5bp`; higher fee tiers (`4.0–7.0bp`) route automatically to Layer 2.

---

## 3. Layer 2 Head-to-Head 10-Row Ablation & Holdout (`13,152` 1h Bars × 10 Pairs)

| Strategy Variant | Net Ret | Ann Ret | Funding | BasisConv | Cost Drag | Sharpe | Max DD | BTC Beta | N_eff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1. 10-Asset Dynamic OU + Bellman + Unified PM (`4.0bp`)** | **+12.09%** | **+7.90%** | +5.88% | +13.59% | 8.04% | **+5.00** | **-0.25%** | **+0.0001** | **100** |
| **2. 10-Asset Dynamic + Legged IOC (`7.0bp` Zero-Legging)** | **+1.46%** | **+0.97%** | +2.08% | +1.44% | 2.06% | **+1.26** | **-0.21%** | **+0.0001** | 14 |
| **3. 10-Asset Dynamic (Segregated 50/50 Dual-Wallet)** | **+8.13%** | **+5.34%** | +3.59% | +10.05% | 5.82% | **+4.73** | **-0.17%** | **+0.0002** | 106 |
| 4. 10-Asset Dynamic (**No Anti-Churn Gate** — Naive Rotation) | **-16.62%** | -11.40% | +6.07% | +32.74% | **56.97%** | **-7.12** | **-16.82%** | -0.0001 | 100 |
| 5. 4-Asset Equal-Sleeve OU + GLFT (v2 Baseline) | +1.06% | +0.71% | +0.97% | +0.74% | 0.65% | +2.64 | -0.04% | +0.0000 | 22 |
| 6. Single-Asset `NEARUSDT` OU + GLFT (1h) | +2.15% | +1.43% | +1.44% | +2.67% | 1.95% | +1.40 | -0.13% | +0.0000 | 31 |
| 7. Single-Asset `NEARUSDT` OU (Dual-Taker Stress) | +0.00% | +0.00% | +0.00% | +0.00% | 0.00% | +0.00 | 0.00% | +0.0000 | 0 |
| 8. Single-Asset `NEARUSDT` Naive Static Carry (1×) | +2.45% | +1.63% | +2.63% | -0.04% | 0.10% | +0.73 | -0.28% | -0.0011 | 1 |
| 9. Legacy v1 Multi-Horizon Directional GP Trend | +5.12% | +3.38% | +0.00% | +0.00% | 0.51% | +0.88 | -2.54% | +0.0134 | 33 |
| 10. Legacy v2 Directional Donchian/EMA Trend | +33.07% | +20.96% | +0.00% | +0.00% | 10.44% | +0.91 | -18.94% | +0.1198 | 85 |

- **Chronological 12m IS → Untouched 6m OOS Holdout**:
  - `Unified PM (4.0bp)`: IS `+9.38%` (Sh `+5.46`) → **Untouched 6m OOS `+2.48%` (`+5.00%` Ann, Sh `+3.93`, DD `-0.11%`, Beta `+0.0001`)**.
  - `Legged IOC (7.0bp)`: IS `+0.76%` (Sh `+1.06`) → **Untouched 6m OOS `+0.69%` (`+1.39%` Ann, Sh `+1.59`, DD `-0.13%`)**.
  - `NEARUSDT 1m` (`87,840` bars with `NANO_EQ_SCALE = 10^9`): **`+0.15%` (`+0.90%` Ann, Sh `+0.21`, DD `-0.12%`, Beta `+0.0009`)**.

---

## 4. Quickstart

```bash
pip install -e ".[dev]"

# Verify all 88 AnTT theorems, 4-variant AVX2 Rattle build/disasm, and 10/10 planted bugs
python -m near_rattle verify-rattle

# Run full 48-test pytest suite (6-engine 34-vector parity, HF tick bit-exactness, Unified PM, CPCV)
python -m pytest -v

# Download SHA-256 verified millisecond Spot + Perp aggTrades corpus & run Layer 1 HF engine
python -m near_rattle download-ticks --symbol NEARUSDT
python -m near_rattle hf-backtest --symbol NEARUSDT --latency-ms 15 --fee-tenth-bps 0

# Run Layer 2 10-Asset Unified PM backtest, 1M-tick benchmark, 10-row ablation, & full validation
python -m near_rattle backtest --universe-10x --margin-mode unified_pm
python -m near_rattle bench --ticks 1000000
python -m near_rattle ablation
python -m near_rattle validate

# Launch local interactive 6-tab HF Quant Workbench (http://127.0.0.1:8791)
python -m near_rattle serve --port 8791
```

See [`reports/hf_microstructure_research.md`](reports/hf_microstructure_research.md) and [`docs/THEORY_AND_PROOFS.md`](docs/THEORY_AND_PROOFS.md) for the complete empirical findings, mathematical derivations, and theorem inventory.
