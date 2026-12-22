# Multi-Symbol CPCV / PBO / Deflated Sharpe & BTC-Neutrality Validation Battery

- Strategy: **Market-Neutral OU Basis + GLFT L2 Arbitrage** (`mode=delta_neutral_ou_glft`)
- CPCV: N=6 groups, k=2 test blocks (purge=72h, embargo=48h)
- Bootstrap: 2000 circular-block resamples (block=168h, seed=7)
- Cumulative Trials Ledger (`TRIALS_TRIED`): **264** (219 v2 + 20 v3 trend + 18 v4 arbitrage pre-registered)

## NEARUSDT (`NEARUSDT_1h_20250601_20261201.csv`)
- CPCV Splits: 15 | Reconstructed OOS Paths: 5 | N_eff: **43** | Realized BTC Beta: **-0.0004**
- Path OOS Sharpes: `[1.387, 1.384, 1.437, 1.437, 1.373]`
- Median Path Sharpe (ann.): **+1.39** | 95% CI `[+1.03, +1.73]`
- Annualized Return: **+1.53%** | 95% CI `[+1.07%, +1.99%]`
- Max Drawdown: **-0.13%** | 95% CI `[-0.19%, -0.12%]`
- Deflated Sharpe Ratio: **P(SR > SR*) = 0.914** (SR* = +0.27 ann., N = 264 trials)
- Probability of Backtest Overfitting (PBO): **40.0%** (median logit = +0.15)
- Anytime-Valid E-Value: **1.200** (max = 1.207)
- **Verdict: NOT DISTINGUISHABLE FROM NOISE**
  - Reasons: DSR P(SR > SR*) = 0.914 < 0.95 after charging 264 trials; CPCV PBO = 40.0% > 25% overfitting threshold
- Lagged BTC Regime Attribution (neutrality across Bull/Chop/Bear):
  - `up`: 1961 bars (14.9%), ret +0.26%, Sharpe +0.89
  - `chop`: 8853 bars (67.3%), ret +1.52%, Sharpe +1.20
  - `down`: 2138 bars (16.3%), ret +0.43%, Sharpe +1.34

## ETHUSDT (`ETHUSDT_1h_20250601_20261201.csv`)
- CPCV Splits: 15 | Reconstructed OOS Paths: 5 | N_eff: **6** | Realized BTC Beta: **-0.0001**
- Path OOS Sharpes: `[1.833, 2.271, 2.46, 1.999, 1.999]`
- Median Path Sharpe (ann.): **+2.00** | 95% CI `[+0.60, +3.33]`
- Annualized Return: **+0.42%** | 95% CI `[+0.12%, +0.74%]`
- Max Drawdown: **-0.13%** | 95% CI `[-0.19%, -0.07%]`
- Deflated Sharpe Ratio: **P(SR > SR*) = 0.981** (SR* = +0.23 ann., N = 264 trials)
- Probability of Backtest Overfitting (PBO): **86.7%** (median logit = -1.00)
- Anytime-Valid E-Value: **1.063** (max = 1.073)
- **Verdict: NOT DISTINGUISHABLE FROM NOISE**
  - Reasons: CPCV PBO = 86.7% > 25% overfitting threshold; Independent decision clusters N_eff = 6 is thin
- Lagged BTC Regime Attribution (neutrality across Bull/Chop/Bear):
  - `up`: 1961 bars (14.9%), ret +0.04%, Sharpe +0.77
  - `chop`: 8853 bars (67.3%), ret +0.51%, Sharpe +2.53
  - `down`: 2138 bars (16.3%), ret +0.18%, Sharpe +4.16

## SOLUSDT (`SOLUSDT_1h_20250601_20261201.csv`)
- CPCV Splits: 15 | Reconstructed OOS Paths: 5 | N_eff: **8** | Realized BTC Beta: **-0.0001**
- Path OOS Sharpes: `[1.054, 1.364, 1.571, 1.379, 1.646]`
- Median Path Sharpe (ann.): **+1.38** | 95% CI `[+0.12, +2.62]`
- Annualized Return: **+0.30%** | 95% CI `[+0.02%, +0.60%]`
- Max Drawdown: **-0.15%** | 95% CI `[-0.22%, -0.07%]`
- Deflated Sharpe Ratio: **P(SR > SR*) = 0.887** (SR* = +0.37 ann., N = 264 trials)
- Probability of Backtest Overfitting (PBO): **73.3%** (median logit = -0.47)
- Anytime-Valid E-Value: **1.033** (max = 1.040)
- **Verdict: NOT DISTINGUISHABLE FROM NOISE**
  - Reasons: DSR P(SR > SR*) = 0.887 < 0.95 after charging 264 trials; CPCV PBO = 73.3% > 25% overfitting threshold; Independent decision clusters N_eff = 8 is thin
- Lagged BTC Regime Attribution (neutrality across Bull/Chop/Bear):
  - `up`: 1961 bars (14.9%), ret +0.09%, Sharpe +1.53
  - `chop`: 8853 bars (67.3%), ret +0.39%, Sharpe +1.61
  - `down`: 2138 bars (16.3%), ret +0.11%, Sharpe +1.86

## BTCUSDT (`BTCUSDT_1h_20250601_20261201.csv`)
- CPCV Splits: 15 | Reconstructed OOS Paths: 5 | N_eff: **5** | Realized BTC Beta: **-0.0000**
- Path OOS Sharpes: `[5.828, 5.828, 5.828, 5.828, 5.828]`
- Median Path Sharpe (ann.): **+5.83** | 95% CI `[+4.45, +7.10]`
- Annualized Return: **+1.44%** | 95% CI `[+1.06%, +1.81%]`
- Max Drawdown: **-0.11%** | 95% CI `[-0.11%, -0.04%]`
- Deflated Sharpe Ratio: **P(SR > SR*) = 1.000** (SR* = +1.86 ann., N = 264 trials)
- Probability of Backtest Overfitting (PBO): **13.3%** (median logit = +1.00)
- Anytime-Valid E-Value: **1.230** (max = 1.231)
- **Verdict: NOT DISTINGUISHABLE FROM NOISE**
  - Reasons: Independent decision clusters N_eff = 5 is thin
- Lagged BTC Regime Attribution (neutrality across Bull/Chop/Bear):
  - `up`: 1961 bars (14.9%), ret +0.19%, Sharpe +3.19
  - `chop`: 8853 bars (67.3%), ret +1.26%, Sharpe +5.96
  - `down`: 2138 bars (16.3%), ret +0.25%, Sharpe +4.02

## NEARUSDT High-Frequency 1-Minute Audit (`NEARUSDT_1m_20261001_20261201.csv`)
- Bars: **87,840** (2-month synchronized 1m Spot + Traded USD-M Perp + 8h Funding)
- Net Return: **-0.04%** (Ann: **-0.26%**) | Sharpe: **-0.03** | MaxDD: **-0.18%** | Spot Beta: **+0.0008**
- Maker Fill Share: **100.0%** | Funding Yield: **+0.31%** | Basis Convergence: **+0.05%**

*Educational research only. Not financial advice.*
