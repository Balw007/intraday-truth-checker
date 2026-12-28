<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/pictures/logo_dark.svg">
    <img src="docs/pictures/logo.svg" alt="Intraday Truth Checker" width="420">
  </picture>
</p>

# Intraday Truth Checker: stock market simulator and paper-trading bot for India (NSE)

Simulates day trading in Nifty 50 shares with pretend money, live or on past days, and backtests algorithmic trading strategies in Python. After taxes, fees and slippage it answers one question:
**is the profit real, or just luck?**

**[Open the simulator in your browser](https://balw007.github.io/intraday-truth-checker/demo/)** (no installation, invented prices)

![The simulator following a day, with its buys and sells on the chart](docs/pictures/live.png)

Most backtests look profitable because they forget the costs and show only the best try. This program does the opposite. It charges every trade what it would really have cost, remembers every idea
that was ever tried, and asks whether the best one is more than luck.

## Four ways to simulate

| Simulator | Prices | Time |
|---|---|---|
| **Live day** | Real ones, bar by bar during the session | The whole session |
| **Replay** | Real ones of the last session | About six minutes |
| **Practice day** | Invented, for evenings and weekends | A few minutes |
| **Years of past days** | Real ones, downloaded for your own use | One or two minutes a strategy |

You choose the strategies, the simulator trades them; there is no button to buy or sell by hand. Every strategy gets an account of its own with Rs 5,00,000 of pretend money, the real taxes and
fees, estimated slippage, and limits on what it may risk. Live, in a replay and on a practice day you see each buy and sell on the price chart.

## What came out

Nine common day-trading strategies and two trained models, on five-minute prices of 20 large shares from 2022 to 2025. **None of them earned its costs.**

![Every strategy: what it earned, what it cost, what was left](docs/pictures/strategies.png)

A round trip of Rs 50,000 costs about Rs 80. The best of the nine earned Rs 15 a trade before costs. That is a result too: it was found before any money was lost.

## What it does

* **Tests a strategy** on every past day with dated taxes and fees, measured slippage, a delay between signal and order, and an account that can run out of money.
* **Judges it** with 13 checks: walk-forward choice of settings, block bootstrap, correction for everything ever tried, double slippage, results without the best days, share and year.
* **Keeps one year locked.** 2026 can be opened once, for at most three strategies, and the opening is on record.
* **Follows the exchange live** with pretend money, using the same engine as the tests, and shows its trades on a real-time chart.
* **Checks itself** with 22 cases in invented markets where the truth is known: ten ordinary ones and twelve built to fool it.

It cannot place a real order. There is no code for it, and a test makes sure of that.

## Start it

You need Python 3.13. Windows: double-click `CHECK_PC.bat`, then `START.bat`. Mac: `CHECK_MAC.command`, then `START.command`. The pages open in the browser and come from your own computer only.

| File | What it does |
|---|---|
| `START` | Opens the pages and follows the exchange. The first start installs what it needs |
| `REPLAY_DAY` | The last real session once more, with real prices and pretend money, in about six minutes |
| `PRACTICE_DAY` | A session on invented prices, for evenings and weekends |
| `CHECK_PC`, `CHECK_MAC` | Looks whether the computer has everything the program needs |
| `SEND_HELP` | Packs logs, settings and records into one file, for whoever helps you |

Prices are not part of this repository. The page *Prices* downloads them from Upstox's public service for your own use; then every strategy can be tested in one or two minutes.

macOS may block the files at the first start. Open System Settings, Privacy & Security, and choose "Open Anyway". The Mac files have been tried on Linux, not yet on a Mac.

## Your own strategy

A strategy is a small text file, not code. The program reads it with a language of its own, so nothing in it can be executed.

```yaml
let:
  top: opening_high(3)
entry:
  from: "09:35"
  until: "14:30"
  long: close > top and market_move > 0
exit:
  stop_distance: true_range(20)
  target_distance: 2 * true_range(20)
```

## How it is built

![One test: verdict, sum of a trade, and what to do now](docs/pictures/test.png)

Python, NumPy, SciPy and scikit-learn for the calculations, Parquet for prices, SQLite for records that notice changes, plain HTML, CSS and JavaScript for the pages. Nine layers, each of which may only use those
below it.

| Read | For |
|---|---|
| [Architecture](docs/architecture.md) | How the parts fit together |
| [Methods](docs/methods.md) | Every formula, its assumptions and where it fails |
| [Decisions](docs/decisions.md) | What was decided, and why |
| [Testing](docs/testing.md) | 958 tests, 90 deliberate mistakes, comparison with another program |
| [Limits](docs/limits.md) | What is missing or only assumed |
| [Security](docs/security.md), [code from others](docs/third_party.md) | What is protected, and which packages are used |

```bash
python3.13 -m venv .venv
.venv/bin/pip install --require-hashes -r requirements.lock
.venv/bin/pip install -e ".[dev]"
.venv/bin/pytest && .venv/bin/ruff check src tests && .venv/bin/mypy
```

## Good to know

* Only 20 of the 60 shares that were in the Nifty 50 during these years are covered, and the missing ones are partly losers. So the results look better than they are.
* Slippage is estimated from prices. It has not been compared with real orders.
* The live day is new. It has been tried with a replay and with invented days, not yet through a whole real session.
* This is a research tool, not advice. Nothing here is worth trading.

Made by Balwinder Singh Labana. Code: [MIT licence](LICENSE). Typeface: Anek Latin, SIL Open Font Licence.
