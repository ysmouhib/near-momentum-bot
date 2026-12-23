# Head-to-Head 10-Row Ablation: Two-Layer Market-Neutral Arbitrage vs Legacy Directional Trend (NEARUSDT)

- Dataset: `NEARUSDT_1h_20250601_20261201.csv` (13152 bars, checksum-verified Spot + Traded USD-M Perp + Discrete 8h Funding)
- Cross-Sectional Universe (10 Pairs): `ADAUSDT, AVAXUSDT, BNBUSDT, BTCUSDT, DOGEUSDT, ETHUSDT, LINKUSDT, NEARUSDT, SOLUSDT, XRPUSDT`
- Unified Portfolio Margin (`uniMMR` `+100%` spike proved w/ `20%` Spot haircut) & `PortfolioAlloc.antt` 4-leg anti-churn knapsack.

| Strategy Variant | Net Ret | Ann Ret | Funding | BasisConv | Cost Drag | Sharpe | Max DD | BTC Beta | Maker % | N_eff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. 10-Asset Dynamic OU + Bellman + Unified PM (4.0bp VIP/MM) | +12.09% | +7.90% | +5.88% | +13.59% | 8.04% | +5.00 | -0.25% | +0.0001 | 100.0% | 100 |
| 2. 10-Asset Dynamic OU + Bellman + Legged IOC (7.0bp Zero-Legging) | +1.46% | +0.97% | +2.08% | +1.44% | 2.06% | +1.26 | -0.21% | +0.0001 | 100.0% | 14 |
| 3. 10-Asset Dynamic OU + Bellman (Segregated 50/50 Dual-Wallet) | +8.13% | +5.34% | +3.59% | +10.05% | 5.82% | +4.73 | -0.17% | +0.0002 | 100.0% | 106 |
| 4. 10-Asset Dynamic (No Anti-Churn Gate — Naive Hourly Rotation) | -16.62% | -11.40% | +6.07% | +32.74% | 56.97% | -7.12 | -16.82% | -0.0001 | 100.0% | 100 |
| 5. 4-Asset Equal-Sleeve OU + GLFT (v2 Baseline) | +1.06% | +0.71% | +0.97% | +0.74% | 0.65% | +2.64 | -0.04% | +0.0000 | 100.0% | 22 |
| 6. Single-Asset NEAR OU + GLFT Passive L2 Quoting (1h) | +2.15% | +1.43% | +1.44% | +2.67% | 1.95% | +1.40 | -0.13% | +0.0000 | 100.0% | 31 |
| 7. Single-Asset NEAR OU Double-Stopping (Dual-Taker Stress) | +0.00% | +0.00% | +0.00% | +0.00% | 0.00% | +0.00 | 0.00% | +0.0000 | 0.0% | 0 |
| 8. Single-Asset NEAR Naive Static Cash-and-Carry (Always-On 1x) | +2.45% | +1.63% | +2.63% | -0.04% | 0.10% | +0.73 | -0.28% | -0.0011 | 0.0% | 1 |
| 9. Legacy v1 Multi-Horizon Directional GP Trend (NEAR) | +5.12% | +3.38% | +0.00% | +0.00% | 0.51% | +0.88 | -2.54% | +0.0134 | 100.0% | 33 |
| 10. Legacy v2 Directional Donchian/EMA Trend (NEAR) | +33.07% | +20.96% | +0.00% | +0.00% | 10.44% | +0.91 | -18.94% | +0.1198 | 0.0% | 85 |

*Educational quantitative research only. Not financial advice.*
