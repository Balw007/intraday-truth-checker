# Methods

What is worked out, how, on which assumptions, and where it fails. The tests named here compare the formulas with reference numbers that were worked out separately or are published.

**Unit of everything:** the account's profit after all costs on one session, as a part of the capital (Rs 5,00,000 every morning, never refilled during the day). Many trades
on one day are one observation, because shares move together. A year has 250 sessions.

## Measures

| Measure | Definition |
|---|---|
| Before costs, slippage, charges, after costs | Sums over all trades in rupees. *Before costs* = (exit − entry) × shares × side at the prices before slippage. After costs = before − slippage − charges |
| Per trade | Sum over all trades ÷ sum of the money traded, told in rupees for an order of Rs 50,000 (1 hundredth of a percent = Rs 5) |
| A year | Mean of the daily results × 250. Not compounded, because the account starts with the same money every day |
| Sharpe ratio | mean ÷ standard deviation (n−1) of the daily results × √250. No interest is taken off, because nothing is held overnight |
| Sharpe for linked days | The same with Lo's factor (2002) instead of √250, using the correlation of neighbouring days |
| Sortino ratio | mean ÷ root of the mean square of the losing days (over all days) × √250 |
| Largest fall | Largest distance of the running total below its highest point so far, start included |
| Calmar ratio | A year ÷ largest fall |
| Win rate, average win, average loss, profit factor, expectancy | By trade, after costs. Profit factor = sum of wins ÷ sum of losses |
| Exposure, turnover | Average money in the market in all bars ÷ capital; money bought or sold short a day ÷ capital |
| Costs to gross profit | (Slippage + charges) ÷ result before costs, if that is positive |

Tests: `test_evidence.py`, `test_research.py::test_the_evidence_follows_from_the_list_of_trades`.

## Is it better than luck?

**Definition.** A studentised circular block bootstrap. The days are cut into blocks of 10 neighbouring days; 9,999 times as many blocks as fit are drawn at random, and mean and
error are worked out from them. p = share of draws whose centred t reaches the observed one, plus one. (`evidence/blocks.py`; Politis and Romano 1992, Hall 1992.)
**For several tries** each draw uses the same days for all of them, and the best t of all counts (White 2000, Romano and Wolf 2005). Tries that clearly lose (t < −2) are left out of
that comparison but stay on record (Hansen 2005). Tries without a usable series count in full by number.
**Assumes** that days further apart than ten sessions hardly depend on each other, and that the past is a fair sample. **Fails** when a rare loss has not happened yet, and for
tries that were never written down.
**Measured:** 0 of 500 random rules on real prices passed all checks ([`measured/calibration.json`](measured/calibration.json)).

## Works on the next quarter

At the start of each of twelve quarters the setting with the best Sharpe ratio on all days until five sessions before is chosen, or none if none had a profit. It trades that
quarter. The twelve quarters together are the *honest account*, and all later checks look at it. (`evidence/walk.py`)
**Fails** to notice a rule that was found by looking at the whole period in the first place. That is what the locked year is for.

## The other checks

| Check | What is done | Why this number |
|---|---|---|
| Enough days | 100 days with trades, spread over half of the ten-day blocks | Below it the draws mean nothing |
| Twice the slippage | Every order at twice the measured slippage; the mean must stay above zero | Real fills may be worse |
| Without the best 1% of days, without the best share (half of the profit left), without the best year | Taken out, then summed again | Profit from one corner is history, not a rule |
| One very bad day in 250 | A day on which everything held loses 5% is added once a year | The record may lack one |
| Fall | 5,000 years from blocks of real days; the fall in 95 of 100 of them must stay below 20% | Shows another order of the same days, nothing worse |
| Months | Half of them with a profit | |
| Better than holding | Same bootstrap on the difference to the average move of the same shares at the same times of day | Otherwise the profit is the drift of the shares |
| Order of service | When money is short, chance decides; the unluckiest of five orders must still earn | |

**Rejected** needs proof as well: for every setting the upper end of a 97.5% bound must lie below 5 hundredths of a percent per trade, also at the lowest thinkable costs.

## Shown for information only

* **Probability of backtest overfitting** (Bailey and others 2017): 16 blocks, 12,870 ways of halving them. It is near one half both when nothing works and when all works alike.
* **Deflated Sharpe ratio** (Bailey and López de Prado 2014). It assumes independent days and tries, so copies of one rule can make it look better.
* **Kinds of days** (`config/regimes.yaml`): calm or lively, straight or sideways, much or little trading, gap, breadth, after an unusual day; all known at 09:15. Every kind that is looked
  at counts as one more try. It describes the past and forecasts nothing.
* **What if:** 1.5, 2 and 3 times the slippage, higher charges, a tenth of the trading, bad stops, every order five minutes later, a quarter of the signals missed, one very bad day.
  One thing is changed at a time; bad things that come together are not shown.
* **Several rules in one account:** all signals compete for the same money. Choosing which ones to combine is one more try.

## The predictor

For every signal of the nine shipped rules it is known what a trade of its own would have brought. A straight line (ridge) or 80 small trees (gradient boosting) learn to expect that from
17 facts at the moment of the signal, on all days until five sessions before the quarter, and let only signals through that are expected to earn more than 0 or 5 hundredths of a percent.
Four settings, retrained every quarter. The result is judged like any rule, and must beat doing nothing after costs. (`research/predictor.py`, `config/predictor.yaml`)

## Rules of research

1. Thresholds are fixed in `config/verdict.yaml` before a rule is run, and a change makes earlier verdicts "test again".
2. The plan of a test is on record before anything is calculated. Failed and cancelled tests stay and count.
3. 2026 is locked. It is opened once, for at most three rules that passed everything, with the setting fixed beforehand. After that it is ordinary past.
4. The hardest proof is the forward test: 250 sessions that lie in the future when it is planned, one test at the end, once a year.
5. Every result can be repeated from what is on record; the button "Run again and compare" does it and writes down whether the numbers are the same.
6. Not confirmed assumptions (broker, delay, coverage, list of members, rates) stand on every result. They block a good verdict and never cause a bad one. They are asked anew
   whenever a verdict is shown, because rates grow old. If charges have risen by more than 1 hundredth of a percent since the last tested day, that blocks it too.
7. Many trades are not many observations. Better than luck is not the same as worth the trouble. Good in the past is not good in the future.
