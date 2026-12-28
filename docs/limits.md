# Limits

## What is missing

| What | Why it matters | What would settle it |
|---|---|---|
| **40 of 60 shares** | Only 40% of the index as it was. The missing ones are partly losers, so every result looks better than it is | Page Prices, "Download the shares that are not checked yet", then checking their splits, bonuses and demergers for `config/corporate_actions.yaml` |
| **A real day, followed live** | Nobody knows yet how fast and how finished the one-minute prices of the service are | The program open on trading days; page "Real against tested" |
| **The minute between signal and order** | Estimated, and about a third of the slippage | Page Prices, "Use one-minute prices", or 60 live days |
| **The broker** | Until one is chosen in Settings, the cheapest plan is used and no rule can get the best verdict | Choosing one |
| **The list of index members** comes from second-hand sources | A wrong date could let in a share too early | The circulars of the exchange, one by one |
| **Three charge rules** are second-hand (GST, GST on the SEBI fee, the SEBI fee before April 2026) | A few paise per trade | The official texts |
| **A rule that works** | Nothing here earns its costs | Not something a program can fix |
| **A second pair of eyes** | Nobody outside the project has reviewed the program | Reviews are welcome |

Free access to the price service may end one day. Another source would fit behind the same interface (`Source` in `data/history.py`).

Not built on purpose: real orders, partial exits, futures and options, news.

## What is assumed

**Orders.** A signal is known when its bar has ended. The order fills at the first price of the next bar (tests with five-minute prices, plus an estimate for the minute of delay) or at the
price one minute later (live, and tests with one-minute prices). Slippage is half the spread, measured from each share's own jumps between bars over 60 sessions, times 1.5 for safety, plus a
market impact of daily volatility × √(order ÷ daily trading); stops cost four times the half-spread. If stop and target lie in one bar, the stop counts. A target fills only if the price trades through it.

**Selling short** is assumed to be possible in every share on every day. Brokers may refuse it.

**Prices** were compared with published prices for the 20 shares at the days of their splits and dividends, not bar by bar with the exchange.

**The exchange stops nothing.** Halts, freezes and price limits are not modelled, apart from: no entry after a move of 9% since the day before.

**Taxes on profits,** the price of data, electricity and time are not included.

**2026** is locked for the program, but whoever thinks up a rule now has lived through it. Only future days are really unseen.

**The self-check** proves that the program sees through the tricks it was built against. It cannot prove that there are no others.
