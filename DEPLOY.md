# Running it

## Install

```bash
pip install -e ".[dev,plot]"
pytest -q
```

## Reproduce the validation results

Download a fixed window of 1-minute klines from Binance's public dumps (no API
key needed), then run the validation battery on it:

```bash
python scripts/download_data.py --symbols NEARUSDT ETHUSDT SOLUSDT BTCUSDT \
    --start 2023-01-01 --end 2026-01-01
near-bot validate --start 2023-01-01 --end 2026-01-01   # writes reports/validate.md
```

The window is fixed, so the numbers are reproducible.

`scripts/simulate_90d.py` is an older script that counts back 90 days from
today. It's quicker for a first look, but its data changes every day:

```bash
python scripts/simulate_90d.py --symbol NEARUSDT --days 90 --capital 1000 --plot
```

## Browser simulator

The simulator is served by GitHub Pages from `docs/`. Market data is fetched
by the visitor's browser from the Binance public API; where that API isn't
reachable, you can upload a CSV instead.

## Paper trading on the Binance testnet (optional)

```bash
cp .env.example .env    # add keys from https://testnet.binance.vision
export $(cat .env | xargs)
near-bot test-connection
near-bot arm --note "reason for allowing entries now"   # the bot starts disarmed
near-bot paper
```

Each cycle the bot fetches about two weeks of 1-minute klines, scores the last
closed hour and manages a single long position with the same code as the
backtester. Entries are only allowed while armed, position size comes from the
risk-per-trade budget, and the kill-switch levels are checked every cycle. If
that check fails, new entries are blocked for the cycle.

Run `near-bot status` before arming or disarming, and `near-bot journal report`
to see how past calls turned out.

**Back up `state/`.** It is gitignored. `state/journal.csv` records every
decision (append-only), and `state/overlay_state.json` holds the equity
high-water mark, kill-switch level, cooldown and open position, which are used
to reconcile with the exchange after a restart. If you lose the journal, the
record of your arm/disarm calls starts over from zero.
