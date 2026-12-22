# Head-to-Head Ablation: Market-Neutral OU Basis + GLFT vs Legacy Directional Trend (NEARUSDT)

- Dataset: `NEARUSDT_1h_20250601_20261201.csv` (13152 bars, checksum-verified Spot + Traded USD-M Perp + Discrete 8h Funding)
- 4-Asset Universe: `BTCUSDT, ETHUSDT, NEARUSDT, SOLUSDT` | Dual-Wallet 50/50 Collateral (`<= 1x` short-perp)

| Strategy Variant | Net Ret | Ann Ret | Funding | BasisConv | Cost Drag | Sharpe | Max DD | BTC Beta | Maker % | N_eff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Legacy Directional Trend (v2 Donchian/EMA) | +33.07% | +20.96% | +0.00% | +0.00% | 10.44% | +0.91 | -18.94% | +0.1198 | 0.0% | 85 |
| 2. v1 Multi-Horizon Directional GP Trend | +5.12% | +3.38% | +0.00% | +0.00% | 0.51% | +0.88 | -2.54% | +0.0134 | 100.0% | 33 |
| 3. Naive Static Cash-and-Carry (Always-On Taker 1x) | +2.45% | +1.63% | +2.63% | -0.04% | 0.10% | +0.73 | -0.28% | -0.0011 | 0.0% | 1 |
| 4. OU Basis Double-Stopping (Dual-Taker Execution) | +0.00% | +0.00% | +0.00% | +0.00% | 0.00% | +0.00 | 0.00% | +0.0000 | 0.0% | 0 |
| 5. OU Basis + GLFT Passive L2 Quoting (Single-Asset) | +2.23% | +1.48% | +1.89% | +3.06% | 2.71% | +1.17 | -0.14% | -0.0004 | 100.0% | 43 |
| 6. Full 4-Asset Cross-Sectional OU Basis + GLFT + Margin Guard | +1.32% | +0.88% | +1.45% | +0.84% | 0.97% | +2.58 | -0.05% | -0.0001 | 100.0% | 23 |

*Educational quantitative research only. Not financial advice.*
