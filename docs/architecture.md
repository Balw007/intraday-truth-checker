# Architecture

One Python package, `src/truthchecker`, in nine layers. A layer may only use those above it in this list; a test checks that.

| Layer | What it knows | Main files |
|---|---|---|
| `core` | trading calendar, price steps, corporate actions, list of index members, strict reading of settings | `sessions.py`, `actions.py`, `settings.py` |
| `records` | files that are written whole, one writer, tables whose rows are chained by hash | `files.py`, `chain.py` |
| `data` | download, checks, price tables, datasets that never change, invented markets | `upstream.py`, `history.py`, `checks.py`, `tables.py`, `dataset.py` |
| `trading` | charges, what an order really gets, the engine | `charges.py`, `fills.py`, `engine.py` |
| `rules` | the strategy language, its series, the nine shipped strategies | `language.py`, `series.py`, `spec.py`, `shipped/*.yaml` |
| `evidence` | statistics on daily results; knows nothing about markets | `blocks.py`, `walk.py`, `paths.py`, `overfit.py` |
| `research` | experiments, verdicts, the record of tries, the locked year, predictor, self-check | `experiment.py`, `judge.py`, `registry.py`, `holdout.py` |
| `live` | a running day, its record, the forward test | `runner.py`, `today.py`, `seen.py`, `record.py`, `forward.py` |
| `app` | folders, jobs, pages, start and help | `server.py`, `views.py`, `work.py`, `follow.py`, `web/` |

## From a price to a verdict

```
Upstox ─> data/prices (one file a share) ─> checks ─> dataset D… (development | locked 2026 | later days)
                                                          │ only development days, unless the one opening is on record
strategy file ─> signals ─> engine (one account, costs, limits) ─> profit of every day, for every setting
                                                          │
   record: plan first, then ─> walk-forward ─> 13 checks, luck corrected for everything ever tried ─> verdict ─> record
                                                          │ candidate only
                                     locked year, once for at most three rules   or   250 future sessions, once a year
```

## A live day

Every five minutes the follower asks for one-minute prices until each share has a finished bar, at most 45 seconds. Then the whole day is worked out again from
its first bar **with the same engine as in the tests**, and what is new is written down before anything else happens. An order counts only if its bar was there
within 55 seconds, and it is filled at the price one minute after the bar. Prices are kept as they were first seen. The next morning the day is worked out once
more from the final prices; the difference is shown, the record is not changed.

What was decided stands: orders on record are facts for every later calculation of the day. A share whose bar came late is not traded at that bar and stays out of the
averages over all shares there. Costs, limits, rules and shares of the morning are on record and count until the evening, also after a restart.

## Things that hold everywhere

* **One engine** for tests, predictor and live days. **One observation is one day** of the account, not one trade.
* **Records first, results second.** A plan is written before anything is calculated. Rows are never changed or removed.
* **Nothing guesses.** Unknown prices, costs or settings stop a trade or a run and are named.
* **Strategies are data**, not programs. Their language only knows bars that have ended.
* **Heavy work runs in its own process**, so it can be cancelled and never slows down the live part.
* **The pages only show what is on record.** They listen on this PC only and refuse requests from other sites.

## Where things are

`config/` settings and rates with sources, `my_strategies/` own rules, `data/` prices and datasets, `records/` tests and days, `results/` every trade as a table,
`logs/` one line of JSON for each message, `docs/measured/` the measured error rates.
