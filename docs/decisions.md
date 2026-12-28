# Decisions

The choices that shaped the program, and the reason for each.

## What it is

* **It cannot trade.** No orders, no broker, no passwords. A tool that cannot trade cannot lose money, and the honest question is whether any rule survives its costs.
* **The best verdict is "worth paper trading",** never "profitable".
* **One engine** for tests, the predictor and live days. Two engines would drift apart, and the live results could no longer be compared with the tests.
* **Strategies are data.** Short expressions in a small language whose functions only know bars that have ended. So a strategy cannot run code and cannot see the future.

## Prices

* **Traded prices are rebuilt** from the provider's changed history with a table of splits, bonuses, demergers and large dividends, each with its source.
* **Datasets never change.** They are named by a hash of their contents. A download that finds changed history makes a new one.
* **A fault in the prices ends trading in that share from the moment it shows,** in tests and live alike. No day is removed afterwards because of what happened later in it.
* **A jump of more than 10% within one bar counts as a fault.** The exchange pauses trading there, so such a price is far more often wrong than real.
* **A lone print fills no target** but sets off a stop. A resting order would rarely have been served there.

## Trading

* **Orders are fixed when they are written.** Shares, limit, stop and target follow from the signal price. A price that has run too far is another trade than the one that was meant.
* **Slippage depends on the type of order** and is measured from each share's own prices of the last 60 sessions.
* **While the broker is unknown the cheapest plan is used,** and no rule can earn the best verdict. So nothing is rejected only because of the broker, and nothing passes because of a guess.

## Judging

* **The calendar is divided once:** development from 3 January 2022 to 31 December 2025, the locked year from 1 January to 24 December 2026, the future from 28 December 2026. A dataset divided
  differently is refused.
* **The locked year is opened once,** for at most three rules named beforehand. After that it is ordinary past. What an earlier version of the program had already seen of 2026 counts as spent.
* **The evidence is one account's profit per day,** not per trade, because shares move together. It is tested with blocks of ten days and corrected for everything ever tried.
* **Failed and cancelled tests stay on record and count.** So does looking at special kinds of days: looking is searching.
* **REJECTED needs proof too.** Even the most favourable reading of the data must lie below the smallest useful profit. Everything else is "not proven".
* **The thresholds were fixed before any rule was run on real prices** and have not been changed since. A change makes earlier verdicts "test again".
* **A rule must beat plain holding** of the same shares at the same times. Otherwise its profit is only that shares rose.
* **The predictor is a rule like any other.** It learns on the past only and gets the same checks. It did not pass and is not used live.

## Live

* **A day is worked out again from its first bar at every step.** That is a second of work and makes a restart harmless.
* **What was decided stands.** The live record is written once, when things happen. It is compared with a second calculation later and never replaced by it.
* **A minute is finished when it is over and two answers in a row tell the same about it.** Waiting for the next minute to appear would take too long, because the service leaves out the running one.
* **The forward test:** once a year, at most three rules named together, exactly the next 250 sessions, one test at the end. More than 25 missed sessions make it void.
* **A real day that is over can be replayed,** only from 28 December 2026 on. A replay has a record of its own and counts for nothing.

## Program

* **Records first, results second.** Every test is written down before anything is calculated. Rows are chained by hash and copied to a second place.
* **The fingerprint of the program covers only what has a part in a result,** so a new page does not make every verdict old.
* **No login for the pages.** They listen on this PC only and accept changes only from themselves.
* **Results are told in rupees for an order of Rs 50,000,** because "hundredths of a percent" says little to most people.
