"""What is wrong with the prices. Thresholds and how often they are met on the first 20 files: AUDIT/reports/data.md, section 3.

A stock-day is never judged by how it went: ugly but real prices only give a warning. A provable fault ends trading in the
stock from the bar where it shows. A stock whose history cannot be right is kept out until a person has looked.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from datetime import date

import numpy as np

from truthchecker.core.actions import Action, Actions
from truthchecker.core.sessions import BAR_MIN, SLOTS, Calendar
from truthchecker.data.raw import PRICES, Bools, Floats, Ints, Raw
from truthchecker.data.tables import NO_FAULT, Problem, Tables

RULES_VERSION = 2
JUMP = 0.005  # between the last price of a bar and the first of the next
FROZEN = 3  # identical bars in a row
SPIKE = 0.10  # a price this far beyond both ends of its own five-minute bar. The exchange pauses a stock long before
OVERNIGHT_BLOCK, OVERNIGHT_WARN = 0.08, 0.04  # away from the other stocks
LEVEL = (0.4, 3.0)  # rupees traded, 20 sessions against the 20 before, compared with the other stocks
COARSE = 0.10  # price step of the data as a share of a usual bar's range


def fault_table(bars: Mapping[str, Floats], trading: Bools) -> dict[str, Bools]:
    """Faults per day and bar of one stock, by kind. `bars` are the values as given by the provider."""
    o, h, low, c, v = (bars[k] for k in (*PRICES, "volume"))
    there = np.isfinite(c)
    with np.errstate(invalid="ignore"):
        shape = (o > h) | (o < low) | (c > h) | (c < low) | (h < low)
        jump = np.zeros_like(there)
        jump[:, 1:] = np.abs(o[:, 1:] / c[:, :-1] - 1) > JUMP
        spike = (h > (1 + SPIKE) * np.maximum(o, c)) | (low < (1 - SPIKE) * np.minimum(o, c))
        same = np.zeros_like(there)
        same[:, 1:] = np.logical_and.reduce([x[:, 1:] == x[:, :-1] for x in (o, h, low, c, v)]) & (v[:, 1:] > 0)
    frozen = same.copy()
    for _ in range(FROZEN - 2):
        frozen[:, 1:] &= same[:, :-1]
        frozen[:, 0] = False
    return {
        "missing": trading & ~there,
        "impossible": trading & (shape | spike),
        "no volume": trading & there & ~(v > 0),
        "frozen": trading & frozen,
        "jump": trading & jump,
    }


def first_fault(bars: Mapping[str, Floats], trading: Bools, running_last: bool = False) -> Ints:
    """First bar of each day that cannot be trusted, NO_FAULT if all are fine."""
    kinds = fault_table(bars, trading)
    if running_last:  # bars that are still to come are not missing
        got = np.flatnonzero(np.isfinite(bars["close"][-1]))
        end = got[-1] + 1 if len(got) else 0
        kinds["missing"][-1, end:] = False
    bad = np.logical_or.reduce(list(kinds.values()))
    return np.where(bad.any(axis=1), bad.argmax(axis=1), NO_FAULT).astype(np.int64)


def check_rows(raw: Raw, calendar: Calendar) -> list[Problem]:
    """B1 and B2: every number is possible and every bar belongs to a session."""
    out = []
    px = np.stack([raw.column(c) for c in PRICES])
    bad = ~np.isfinite(px).all(axis=0) | (px <= 0).any(axis=0) | ~np.isfinite(raw.volume) | (raw.volume < 0)
    bad |= np.nan_to_num(raw.volume, nan=0.5, posinf=0.5) % 1 != 0
    if bad.any():
        out.append(Problem("B1", "block", raw.symbol, "prices or volumes that are missing, not positive or not finite", int(bad.sum()),
                           _dates(raw.day[bad])))  # fmt: skip
    outside, days = 0, []
    day, minute = raw.day, raw.minute
    for o in np.unique(day).tolist():
        d = date.fromordinal(o)
        allowed = calendar.minutes(d) if calendar.covers[0] <= d <= calendar.covers[1] else {}
        got = minute[day == o]
        wrong = int((~np.isin(got, [m + k for m in allowed for k in range(0, BAR_MIN, raw.minutes)])).sum())
        if wrong:
            outside += wrong
            days.append(d)
    if outside:
        out.append(Problem("B2", "block", raw.symbol, "bars at times when the exchange was closed", outside, tuple(days[:5])))
    return out


def check_days(t: Tables, live: bool = False, since: int = 0) -> list[Problem]:
    """What was found per stock-day from day number `since` on. `live` leaves the running day out."""
    out = []
    last = len(t.days) - (1 if live else 0)
    new = np.arange(last) >= since
    for i, sym in enumerate(t.symbols):
        faulty = np.flatnonzero((t.fault[i, :last] < NO_FAULT) & t.member[i, :last] & new)
        gone = [j for j in faulty if not np.isfinite(t.close[i, j]).any()]
        if gone:
            out.append(Problem("B3", "stop", sym, "sessions without any price", len(gone), tuple(t.days[j] for j in gone[:5])))
        rest = [j for j in faulty if np.isfinite(t.close[i, j]).any()]
        if rest:
            out.append(Problem("D", "stop", sym, "days with missing, frozen, empty or impossible bars; not traded from there on",
                               len(rest), tuple(t.days[j] for j in rest[:5])))  # fmt: skip
        coarse = coarse_days(t, i)[:last] & t.member[i, :last] & new & np.isfinite(t.step[i, :last])
        if coarse.any():
            where = np.flatnonzero(coarse)
            out.append(Problem("W7", "stop", sym, "days whose old prices are too coarse to trade on", len(where),
                               (t.days[where[0]], t.days[where[-1]])))  # fmt: skip
    same = _same_days(t, last)
    if same:
        out.append(Problem("B5", "block", same[0], f"the same prices as {same[1]} on {same[2]}"))
    return out


def _same_days(t: Tables, last: int) -> tuple[str, str, date] | None:
    seen: dict[bytes, tuple[str, date]] = {}
    for i, sym in enumerate(t.symbols):
        for j in range(last):
            c = t.close[i, j]
            if np.isfinite(c).sum() < 20 or np.nanstd(c) == 0:
                continue
            key = np.nan_to_num(np.concatenate([c, t.high[i, j]]), nan=-1).tobytes()
            if key in seen:
                return sym, seen[key][0], t.days[j]
            seen[key] = (sym, t.days[j])
    return None


def usual_bar_range(t: Tables, i: int, sessions: int = 20) -> Floats:
    """Median range of a bar over the last sessions before each day, as a share of the price."""
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)  # days without prices
        per_day = np.nanmedian((t.high[i] - t.low[i]) / t.close[i], axis=1)
        out = np.full(len(t.days), np.nan)
        for j in range(1, len(t.days)):
            out[j] = np.nanmedian(per_day[max(0, j - sessions) : j])
    return out


def coarse_days(t: Tables, i: int) -> Bools:
    """Days on which the data moves in steps too large for the bars, judged by the days before. A day whose step is not known yet
    counts as well."""
    with np.errstate(invalid="ignore"):
        share = t.step[i] / t.before[i]
        return np.asarray(((share > COARSE * usual_bar_range(t, i)) & (t.step[i] > 2 * t.tick[i])) | ~np.isfinite(t.step[i]))


def overnight(t: Tables) -> Floats:
    """Move from the last price before to the first price of the day, away from the middle of all stocks. After some events trading
    starts late, so the first price there is counts."""
    there = np.isfinite(t.open)
    first = np.take_along_axis(t.open, there.argmax(axis=2)[:, :, None], axis=2)[:, :, 0]
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        move = np.where(there.any(axis=2), first, np.nan) / t.before - 1
        return np.asarray(move - np.nanmedian(move, axis=0))


def check_history(t: Tables, actions: Actions, live: bool = False, since: int = 0) -> list[Problem]:
    """B6, B7, B9 and the warnings from day number `since` on: jumps and changes of level that no known event explains."""
    out: list[Problem] = []
    away = overnight(t)
    turnover = np.nansum(t.close * t.volume, axis=2)
    if live:
        turnover = turnover[:, :-1]
    enough = len(t.symbols) >= 5
    new = np.arange(len(t.days)) >= since
    for i, sym in enumerate(t.symbols):
        if not actions.known(sym):
            out.append(Problem("B9", "block", sym, "nobody has checked yet whether it had splits, bonuses or demergers"))
            continue
        known = {d.toordinal() for d in actions.explained.get(sym, ())}
        if enough:
            big = [j for j in np.flatnonzero((np.abs(away[i]) > OVERNIGHT_BLOCK) & new) if t.days[j].toordinal() not in known]
            if big:
                j = big[0]
                out.append(Problem("B6", "block", sym, f"moved {away[i, j]:+.1%} overnight, away from the other stocks, without a known "
                                   "reason. Enter the event or the reason in corporate_actions.yaml", len(big), tuple(t.days[k] for k in big[:5])))  # fmt: skip
            some = np.flatnonzero((np.abs(away[i]) > OVERNIGHT_WARN) & (np.abs(away[i]) <= OVERNIGHT_BLOCK) & new)
            if len(some):
                out.append(Problem("W1", "warn", sym, "overnight moves of 4 to 8 points away from the other stocks", len(some),
                                   tuple(t.days[k] for k in some[:5])))  # fmt: skip
    if enough and turnover.shape[1] >= 45:
        out += _levels(t, turnover, actions, since)
    out += _spikes(t, new)
    return out


def _levels(t: Tables, turnover: Floats, actions: Actions, since: int) -> list[Problem]:
    n = turnover.shape[1]
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        x = np.where(turnover > 0, turnover, np.nan)
        win = np.lib.stride_tricks.sliding_window_view(x, 20, axis=1)
        med = np.nanmedian(win, axis=2)
        ratio = med[:, 20:] / med[:, : n - 39]
        ratio = ratio / np.nanmedian(ratio, axis=0)
    out = []
    for i, sym in enumerate(t.symbols):
        known = [d.toordinal() for d in actions.explained_trading.get(sym, ())]
        at = [int(o) for o in np.flatnonzero((ratio[i] < LEVEL[0]) | (ratio[i] > LEVEL[1])) if o + 20 >= since]
        bad = [k for k in at if not any(abs(t.days[k + 20].toordinal() - e) <= 45 for e in known)]
        if len(bad):
            out.append(Problem("B7", "block", sym, f"trading changed {ratio[i, bad[0]]:.1f}-fold against the other stocks; a wrong volume?",
                               len(bad), (t.days[int(bad[0]) + 20],)))  # fmt: skip
    return out


def _spikes(t: Tables, new: Bools) -> list[Problem]:
    out = []
    with warnings.catch_warnings(), np.errstate(invalid="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        width = t.high / t.low - 1
        usual = np.nanmedian(width, axis=2, keepdims=True)
        wick = np.maximum(t.high / np.maximum(t.open, t.close) - 1, 1 - t.low / np.minimum(t.open, t.close))
        lone = (wick > 8 * usual) & (wick > 0.006) & new[:, None]
    for i, sym in enumerate(t.symbols):
        n = int(lone[i].sum())
        if n:
            where = np.flatnonzero(lone[i].any(axis=1))
            out.append(
                Problem(
                    "W2", "warn", sym, "single prints far from the prices around them", n, tuple(t.days[k] for k in where[:5])
                )
            )
    return out


def check_actions(raw: Raw, actions: Actions) -> list[Problem]:
    """B9: the file really is treated the way the table says. After a split by ten every earlier volume is divisible by ten."""
    out = []
    for a in actions.of(raw.symbol):
        k = a.provider.volume
        if k < 2 or k != int(k):
            continue
        before, after = raw.day < a.date.toordinal(), raw.day >= a.date.toordinal()
        later = [b for b in actions.of(raw.symbol) if b.date > a.date and b.provider.volume != 1]
        if before.sum() < 100 or after.sum() < 100 or later:
            continue
        v = raw.volume
        share_before, share_after = float((v[before] % k == 0).mean()), float((v[after] % k == 0).mean())
        if share_before < 0.999 or share_after > 0.9:
            out.append(Problem("B9", "block", raw.symbol, f"volumes do not fit the {_name(a)}: divisible by {int(k)} in {share_before:.0%} "
                               f"of bars before and {share_after:.0%} after"))  # fmt: skip
    return out


def _name(a: Action) -> str:
    return f"{a.kind} of {a.date.day} {a.date:%B %Y}"


def _dates(ordinals: Ints) -> tuple[date, ...]:
    return tuple(date.fromordinal(int(o)) for o in np.unique(ordinals)[:5])


__all__ = ["NO_FAULT", "RULES_VERSION", "SLOTS", "check_actions", "check_days", "check_history", "check_rows", "coarse_days",
           "fault_table", "first_fault", "overnight", "usual_bar_range"]  # fmt: skip
