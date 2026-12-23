# Multi-Layer High-Frequency Tick OOS, 10-Asset Unified PM Holdout, & CPCV/PBO/DSR Validation Battery

- Architecture: **Two-Layer Market-Neutral HFT (`HedgeTicket` + Hawkes Shield) + 10-Asset Unified PM Portfolio**
- CPCV: N=6 groups, k=2 test blocks (purge=72h, embargo=48h)
- Bootstrap: 2000 circular-block resamples (block=168h, seed=7)
- Cumulative Trials Ledger (`TRIALS_TRIED`): **286** (honestly carrying forward all v1 + v2 + v3 trials)

## Layer 1 — Millisecond `HedgeTicket` Real-Tick Validation (3.68M SHA-256 `aggTrades` Ticks)
- Total Verified Corpus: **3,682,787 ticks** (`all_sha256_verified=True`) | Universal `+15ms/+15ms` Latency, `$1,500` FIFO Queue, `GTX` Post-Only, Hawkes Shield (`tau=400ms, tox=0.35`)
- `NEARUSDT` 7-Day Full (`1,807,091` ticks): **15043 legs** (2149.0/day) | Mean Gross: **+1.50 bps** | Net (0bp MM Tier): **+2.0954%** | MaxDD: **-0.0813%** | 5m Ann Sharpe: **+17.44** | Spot Beta: **+0.0072**
- `NEARUSDT` In-Sample Days 1–4 (`937,113` ticks): **7029 legs** | Mean Gross: **+1.70 bps** | Net: **+1.0977%** | MaxDD: **-0.0697%** | 5m Sharpe: **+15.69**
- `NEARUSDT` Untouched OOS Days 5–7 (`869,978` ticks): **8007 legs** | Mean Gross: **+1.40 bps** | Net: **+0.9262%** | MaxDD: **-0.0746%** | 5m Sharpe: **+19.83**
- Cross-Asset Untouched OOS `SOLUSDT` (`1,233,377` ticks, tick=`0.01`): **1437 legs** (239.5/day) | Mean Gross: **+0.40 bps** | Net: **+0.0589%** | MaxDD: **-0.2889%** | 5m Sharpe: **+1.73**
- Cross-Asset Untouched OOS `DOGEUSDT` (`642,319` ticks, tick=`1e-05`): **1256 legs** (209.3/day) | Mean Gross: **+0.70 bps** | Net: **+0.0731%** | MaxDD: **-1.4494%** | 5m Sharpe: **+0.40**

## Layer 2 — 10-Asset Dynamic Unified PM Portfolio (`10` Verified Pairs, 13,152 1h Bars)
- Full 18m Net Return: **+12.09%** (Ann: **+7.90%**) | Full Sharpe: **+5.00** | MaxDD: **-0.25%** | BTC Beta: **+0.0001** | Episodes: **336**
- CPCV Median OOS Path Sharpe: **+5.57** | 95% CI `[+4.80, +6.28]` | Ann Return: **+8.75%** `[+7.04%, +10.46%]` | MaxDD: **-0.30%**
- Deflated Sharpe Ratio: **P(SR > SR*) = 1.000** (SR* = +1.54 ann., N = 286 trials) | PBO: **26.7%** | Anytime E-Value: **3.432**
- **CPCV Verdict: NOT DISTINGUISHABLE FROM NOISE**
- Chronological 12m IS / 6m OOS (`unified_pm_dual_maker_4bp`): IS **+9.38%** (Sh **+5.46**) -> Untouched 6m OOS **+2.48%** (Ann **+5.00%**, Sh **+3.93**, DD **-0.11%**, Beta **+0.0001**)
- Chronological 12m IS / 6m OOS (`unified_pm_legged_ioc_7bp`): IS **+0.76%** (Sh **+1.06**) -> Untouched 6m OOS **+0.69%** (Ann **+1.39%**, Sh **+1.59**, DD **-0.13%**, Beta **+0.0001**)
- Chronological 12m IS / 6m OOS (`segregated_50_50_dual_maker`): IS **+6.59%** (Sh **+5.26**) -> Untouched 6m OOS **+1.44%** (Ann **+2.90%**, Sh **+3.45**, DD **-0.08%**, Beta **+0.0002**)

## NEARUSDT (`NEARUSDT_1h_20250601_20261201.csv`)
- CPCV Splits: 15 | Reconstructed OOS Paths: 5 | N_eff: **31** | Realized BTC Beta: **+0.0000**
- Path OOS Sharpes: `[1.541, 1.534, 1.383, 1.661, 1.512]`
- Median Path Sharpe (ann.): **+1.53** | 95% CI `[+1.20, +1.87]`
- Annualized Return: **+1.41%** | 95% CI `[+0.99%, +1.85%]`
- Max Drawdown: **-0.12%** | 95% CI `[-0.16%, -0.10%]`
- Deflated Sharpe Ratio: **P(SR > SR*) = 0.902** (SR* = +0.48 ann., N = 286 trials)
- Probability of Backtest Overfitting (PBO): **40.0%** (median logit = +0.47)
- Anytime-Valid E-Value: **1.211** (max = 1.218)
- **Verdict: NOT DISTINGUISHABLE FROM NOISE**
  - Reasons: DSR P(SR > SR*) = 0.902 < 0.95 after charging 286 trials; CPCV PBO = 40.0% > 25% overfitting threshold
- Lagged BTC Regime Attribution (neutrality across Bull/Chop/Bear):
  - `up`: 1961 bars (14.9%), ret +0.22%, Sharpe +0.89
  - `chop`: 8853 bars (67.3%), ret +1.53%, Sharpe +1.51
  - `down`: 2138 bars (16.3%), ret +0.38%, Sharpe +1.58

## ETHUSDT (`ETHUSDT_1h_20250601_20261201.csv`)
- CPCV Splits: 15 | Reconstructed OOS Paths: 5 | N_eff: **2** | Realized BTC Beta: **-0.0000**
- Path OOS Sharpes: `[2.271, 2.234, 2.234, 2.234, 2.234]`
- Median Path Sharpe (ann.): **+2.23** | 95% CI `[+0.76, +3.55]`
- Annualized Return: **+0.26%** | 95% CI `[+0.06%, +0.51%]`
- Max Drawdown: **-0.05%** | 95% CI `[-0.09%, -0.02%]`
- Deflated Sharpe Ratio: **P(SR > SR*) = 0.982** (SR* = +0.43 ann., N = 286 trials)
- Probability of Backtest Overfitting (PBO): **86.7%** (median logit = -1.00)
- Anytime-Valid E-Value: **1.034** (max = 1.038)
- **Verdict: NOT DISTINGUISHABLE FROM NOISE**
  - Reasons: CPCV PBO = 86.7% > 25% overfitting threshold; Independent decision clusters N_eff = 2 is thin
- Lagged BTC Regime Attribution (neutrality across Bull/Chop/Bear):
  - `up`: 1961 bars (14.9%), ret +0.03%, Sharpe +1.78
  - `chop`: 8853 bars (67.3%), ret +0.27%, Sharpe +2.21
  - `down`: 2138 bars (16.3%), ret +0.06%, Sharpe +1.59

## SOLUSDT (`SOLUSDT_1h_20250601_20261201.csv`)
- CPCV Splits: 15 | Reconstructed OOS Paths: 5 | N_eff: **5** | Realized BTC Beta: **+0.0000**
- Path OOS Sharpes: `[1.778, 1.778, 1.778, 1.778, 1.778]`
- Median Path Sharpe (ann.): **+1.78** | 95% CI `[+0.49, +3.01]`
- Annualized Return: **+0.31%** | 95% CI `[+0.07%, +0.59%]`
- Max Drawdown: **-0.08%** | 95% CI `[-0.15%, -0.05%]`
- Deflated Sharpe Ratio: **P(SR > SR*) = 0.915** (SR* = +0.62 ann., N = 286 trials)
- Probability of Backtest Overfitting (PBO): **6.7%** (median logit = +1.00)
- Anytime-Valid E-Value: **1.038** (max = 1.041)
- **Verdict: NOT DISTINGUISHABLE FROM NOISE**
  - Reasons: DSR P(SR > SR*) = 0.915 < 0.95 after charging 286 trials; Independent decision clusters N_eff = 5 is thin
- Lagged BTC Regime Attribution (neutrality across Bull/Chop/Bear):
  - `up`: 1961 bars (14.9%), ret +0.05%, Sharpe +1.97
  - `chop`: 8853 bars (67.3%), ret +0.37%, Sharpe +2.11
  - `down`: 2138 bars (16.3%), ret +0.02%, Sharpe +0.43

## BTCUSDT (`BTCUSDT_1h_20250601_20261201.csv`)
- CPCV Splits: 15 | Reconstructed OOS Paths: 5 | N_eff: **3** | Realized BTC Beta: **+0.0000**
- Path OOS Sharpes: `[4.696, 4.696, 4.696, 4.696, 4.696]`
- Median Path Sharpe (ann.): **+4.70** | 95% CI `[+3.25, +6.05]`
- Annualized Return: **+0.89%** | 95% CI `[+0.55%, +1.26%]`
- Max Drawdown: **-0.06%** | 95% CI `[-0.09%, -0.04%]`
- Deflated Sharpe Ratio: **P(SR > SR*) = 1.000** (SR* = +1.25 ann., N = 286 trials)
- Probability of Backtest Overfitting (PBO): **20.0%** (median logit = +1.00)
- Anytime-Valid E-Value: **1.137** (max = 1.140)
- **Verdict: NOT DISTINGUISHABLE FROM NOISE**
  - Reasons: Independent decision clusters N_eff = 3 is thin
- Lagged BTC Regime Attribution (neutrality across Bull/Chop/Bear):
  - `up`: 1961 bars (14.9%), ret +0.11%, Sharpe +1.98
  - `chop`: 8853 bars (67.3%), ret +1.09%, Sharpe +6.03
  - `down`: 2138 bars (16.3%), ret +0.10%, Sharpe +2.40

## NEARUSDT High-Frequency 1-Minute Audit (`NEARUSDT_1m_20261001_20261201.csv`)
- Bars: **87,840** (2-month synchronized 1m Spot + Traded USD-M Perp + 8h Funding)
- Net Return: **+0.15%** (Ann: **+0.90%**) | Sharpe: **+0.21** | MaxDD: **-0.12%** | Spot Beta: **+0.0009**
- Maker Fill Share: **100.0%** | Funding Yield: **+0.28%** | Basis Convergence: **+0.04%**

*Educational research only. Not financial advice.*
