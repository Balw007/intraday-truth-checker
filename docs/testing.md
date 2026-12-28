# How it was tested

Run everything yourself: `python -m pytest` (needs `pytest` and `hypothesis`; the slow tests take most of the time, `-m "not slow"` leaves them out).

## Last complete run

29 December 2026, Python 3.13 with exactly the packages of `requirements.lock`, in a fresh copy of the repository on Linux:

* **957 of 958 tests passed**, slow ones included, in 13 minutes. One was skipped: it compares measured spreads with real prices, which are not part of this repository.
* `mypy --strict` and `ruff`: no findings.
* Self-check of the program: 22 of 22 cases came out as announced ([`measured/selfcheck.json`](measured/selfcheck.json)).

## What the tests are about

| File | What it proves |
|---|---|
| `test_costs_and_fills.py` | Charges against exact decimals and separately written calculations, slippage against the written-out formula, costs that never know the future, rates that grow old |
| `test_engine.py` | Every rule of the engine on hand-made bars; invented markets against `reference_engine.py`, a second slow engine written separately; limits on every bar |
| `test_outside_engine.py` | The same rule traded by this engine and by backtesting.py, a library by other authors: the same trades, more than 200 of them |
| `test_data.py`, `test_upstream.py` | Planted faults in prices, rewritten histories, splits, holes, a price service that lies, stalls or sends junk |
| `test_evidence.py`, `test_judge.py` | Statistics against reference numbers worked out separately or published; error rates on random data; every check can stop a rule |
| `test_rules.py` | Every series against a plain loop; no rule can see a later bar; hostile strategy files |
| `test_research.py`, `test_analysis.py`, `test_predictor.py` | Whole experiments on invented prices whose truth is known; the locked year opens once; tries cannot escape the count |
| `test_live.py`, `test_forward.py` | Whole days against the research engine; restarts, late, wrong and corrected prices, a wrong clock, changed settings; the forward test from plan to verdict |
| `test_app.py`, `test_records.py`, `test_layers.py` | Records after crashes, on a full disk, in several folders; pages against the record; requests from other sites; no order function anywhere |
| `test_selfcheck.py` | The self-check of the program: ten ordinary worlds and twelve strategies built to fool a tester |

## Deliberate mistakes

A test that never fails proves nothing. So single mistakes were put into a copy of the program, one at a time, and the tests had to notice.

90 mistakes were tried. **87 were noticed,** about a third of them only after a test had been added. The other three change no result: blocked shares are kept out
in two places, so taking away one does nothing; a warning of the numeric library is hidden or not; and a rule that clearly loses has a chance of 100% with or without the change.

## Error rates on real prices

500 random rules with ten trades a day were given a planted edge on the real prices of 2022 to 2025 ([`measured/calibration.json`](measured/calibration.json), charges of Zerodha):

| Edge planted, in hundredths of a percent per trade | Left after all costs | Passed every check | Rejected |
|---|---|---|---|
| 0 | −17.1 | 0 of 500 | 500 of 500 |
| 19.5 | +2.2 | 0 | 0 |
| 22 | +4.7 | 0 | 0 |
| 24.5 | +7.2 | 409 | 0 |
| 27 | +9.7 | 500 | 0 |

So a worthless rule hardly ever gets through, and an edge below about 7 hundredths of a percent after costs is not found. It ends as "not proven", not as "rejected".
These rates belong to random rules with many trades. They say nothing about a rule that somebody has fitted by hand and does not tell the program about.

## Speed

On a shared Linux server with two processors, 20 shares, 986 sessions ([`measured/performance.json`](measured/performance.json)):

| Step | Seconds |
|---|---|
| A whole test with 2 settings, with 12 settings | 34, 90 |
| The page of one test, the saved report | 0.2, 0.2 |
| One live step for 50 shares and nine strategies | about 1 |
| Self-check | 381 |
| First page after a new row, 604 settings on record, 1,444 settings | 4, 20 |

## What was not tested

The complete tests have run on Linux only. On Windows, the check of the PC, the start and the replay of one real day have been run. The real price service has not been followed
during a session yet, so nothing is known about days with real delays. No strategy that truly works was tested, because none was found.
