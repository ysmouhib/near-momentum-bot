# `near-rattle-quant` — Formally Verified Market-Neutral OU Basis + GLFT Engine & Anthropic Rattle / AnTT Lab

> **Live Interactive Workbench (GitHub Pages):** [https://ysmouhib.github.io/near-momentum-bot/](https://ysmouhib.github.io/near-momentum-bot/)  
> *Educational & quantitative research software — not financial advice. Defaults to paper/research mode with public no-key Binance market data.*

This v2 release replaces the previous directional trend-following bot (which honestly scored `NOT DISTINGUISHABLE FROM NOISE` on 18/18 walk-forward blocks) with a **market-neutral Spot–Perpetual Basis & L2 Microstructure Arbitrage Engine** whose core fixed-point invariants are **formally proved in Anthropic's open-source Rattle (`.rt`) + AnTT (`.antt`)** Cubical type-theory toolchain and compiled to **4-Lane AVX2 SIMD** native machine code.

---

## 1. Anthropic Rattle (`.rt`) & Dual-Kernel AnTT (`.antt`) Verification

| Verification & Performance Dimension | Measured Result | Artifact / Source |
|---|---|---|
| **Formal Theorems Proved** | **54 theorems** across 10 modules (`0` holes, `0` axioms) | [`rattle_core/antt_verified/src/`](rattle_core/antt_verified/src/) |
| **Dual-Kernel Zero-Elaborator Audit** | **112 `.oantt` modules PASS** via `antt-core --kernel both` (Fast `new`: `341 ms` · **Aeneas/Lean-proved**: `389–405 ms`) | [`tools/run_antt.py`](tools/run_antt.py) |
| **Incremental Verification Speedup** | Cold `2030 ms` → Warm Cache `104 ms` (**19.5× speedup**) | [`reports/rattle_efficiency_benchmark.md`](reports/rattle_efficiency_benchmark.md) |
| **Cartesian Cubical Higher Inductive Type** | `FillBatch` HIT with 1D path constructor `swap_fills` proving concurrent out-of-order Spot/Perp fill commutativity | [`CubicalFills.antt`](rattle_core/antt_verified/src/CubicalFills.antt) |
| **Linear Resource Safety** | Non-`Copy`/non-`Clone` `HedgeTicket` under `#![deny(unused_must_use)]` preventing unhedged Spot fills at compile time | [`rattle_core/crate/src/lib.rt`](rattle_core/crate/src/lib.rt) |
| **Adversarial Planted-Bug Soundness (Rule #12)** | **6 / 6 planted bugs REJECTED (`100%`)** at compile time | [`tools/plant_bugs.py`](tools/plant_bugs.py) |
| **x86-64 AVX2 Hardware Vectorization** | **80 emitted 256-bit `ymm` instructions** (`vpcmpgtq`, `vpblendvb`, `vpaddq`, `vpsubq`) in `step_arb_simd_4lane` | [`variant_simd_wide.rt`](rattle_core/crate/src/variant_simd_wide.rt) |
| **6-Engine Bit-Exact Parity (`0` ULP diff)** | `AnTT nf` == `Rattle Plain` == `Rattle SoA` == `Rattle AVX2` == `Python` == `Browser/Node V8 BigInt` (22 vectors + 1M-tick FNV-1a checksum) | [`tests/test_4way_parity.py`](tests/test_4way_parity.py) |

### 1,000,000-Tick Rattle Efficiency Benchmark (Identical 64-Bit FNV-1a Checksum `638691f260cca34c`)

| Runtime / Rattle Variant | Throughput (M ticks/s) | Speedup vs Python | Mean (ns/tick) | p50 (ns) | p99 (ns) |
|---|---:|---:|---:|---:|---:|
| Python 3.12 Fixed-Point Reference | 0.075 | 1.0× | 13,372.23 | 12,595.90 | 20,107.90 |
| Node.js v26 V8 BigInt Mirror | 0.542 | 7.2× | 1,845.84 | 1,652.80 | 3,712.80 |
| Rattle Variant 0 (Plain Spec-Twin `.rt`) | 17.842 | 238.5× | 56.05 | 49.29 | 150.67 |
| Rattle Variant 1 (Branchless SoA `.rt`) | 19.365 | 258.9× | 51.64 | 47.84 | 97.78 |
| **Rattle Variant 2 (4-Lane AVX2 SIMD `.rt`)** | **22.650** | **302.8×** | **44.15** | **39.53** | **110.80** |

---

## 2. Market-Neutral OU Basis + GLFT Engine & Honest Validation

- **Synchronized Dual-Venue Historical & Live Data (`src/near_rattle/extractor/`)**:
  - SHA-256 `.CHECKSUM`-verified Spot OHLCV + **traded USD-M Perpetual OHLCV** + **discrete 8-hour funding events** (`0` gaps, `100%` perp bar match) across `NEARUSDT`, `BTCUSDT`, `ETHUSDT`, `SOLUSDT` (`13,152` `1h` bars each, `2025-06-01` → `2026-12-01`) plus `87,840` `1m` high-frequency dual-venue bars on `NEARUSDT`.
  - Simultaneous live **Spot L2 (20 levels) + USD-M Perp L2 (20 levels)** executable entry & unwind basis curves (`$1k–$100k`), verified GLFT Bid < Ask maker quotes, and 4-asset carry scanner.
- **Head-to-Head Ablation (`NEARUSDT` 1h + 4-Asset Portfolio, [`reports/ablation_delta_neutral_vs_trend.md`](reports/ablation_delta_neutral_vs_trend.md))**:

| Strategy Variant | Net Ret | Funding | BasisConv | Cost Drag | Sharpe | Max DD | BTC Beta | N_eff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Legacy Directional Trend (`v2 Donchian/EMA`) | +33.07% | +0.00% | +0.00% | 10.44% | +0.91 | -18.94% | +0.1198 | 85 |
| 2. v1 Multi-Horizon Directional GP Trend | +5.12% | +0.00% | +0.00% | 0.51% | +0.88 | -2.54% | +0.0134 | 33 |
| 3. Naive Static Cash-and-Carry (Always-On Taker 1×) | +2.45% | +2.63% | -0.04% | 0.10% | +0.73 | -0.28% | -0.0011 | 1 |
| 4. OU Basis Double-Stopping (Dual-Taker Only) | +0.00% | +0.00% | +0.00% | 0.00% | +0.00 | 0.00% | +0.0000 | 0 |
| 5. **OU Basis + GLFT Passive L2 Quoting (`NEARUSDT`)** | **+2.23%** | **+1.89%** | **+3.06%** | 2.71% | **+1.17** | **-0.14%** | **-0.0004** | **43** |
| 6. **4-Asset Cross-Sectional OU Basis + GLFT + Margin Guard** | **+1.32%** | **+1.45%** | **+0.84%** | 0.97% | **+2.58** | **-0.05%** | **-0.0001** | **23** |

- **Purged CPCV / DSR / PBO Battery (Charging `TRIALS_TRIED = 264`, [`reports/validation_report.md`](reports/validation_report.md))**:
  - `BTCUSDT` (1h): Median CPCV OOS Sharpe **`+5.83`** (`95% CI [+4.45, +7.10]`), **DSR = `1.000`**, **PBO = `13.3%`**, BTC Beta `-0.0000`, positive Sharpe across `up` (`+3.19`), `chop` (`+5.96`), and `down` (`+4.02`) regimes (conservatively flagged for thin `N_eff = 5` long regimes).
  - `NEARUSDT` / `ETHUSDT` / `SOLUSDT` (1h): Positive OOS Sharpe CIs (`+1.39 [+1.03, +1.73]`, `+2.00 [+0.60, +3.33]` with DSR `0.981`, `+1.38 [+0.12, +2.62]`), near-zero BTC Beta (`-0.0004` to `-0.0001`), positive returns across all 3 BTC regimes.

---

## 3. Quickstart

```bash
# Install package + dev dependencies
pip install -e ".[dev]"

# Compile & test 3-variant AVX2 Rattle kernel + objdump ymm audit
python tools/rattle_transpile.py --build --test --disasm

# Run full pytest suite (6-engine parity, causality, GLFT, margin safety, CPCV, planted bugs)
pytest -v

# Download SHA-256 verified Spot + Traded USD-M Perp + 8h Funding archives
python -m near_rattle download --symbols NEARUSDT BTCUSDT ETHUSDT SOLUSDT --interval 1h --start 2025-06-01 --end 2026-12-01

# Capture simultaneous live Spot L2 + USD-M Perp L2 + GLFT snapshot
python -m near_rattle extract-live

# Run 1,000,000-tick Rattle efficiency benchmark, ablation, and CPCV validation
python -m near_rattle bench --ticks 1000000
python -m near_rattle ablation
python -m near_rattle validate

# Launch local interactive 6-tab Quant Workbench (http://127.0.0.1:8791)
python -m near_rattle serve --port 8791
```

See [`docs/THEORY_AND_PROOFS.md`](docs/THEORY_AND_PROOFS.md) for the full mathematical derivations and theorem catalog.
