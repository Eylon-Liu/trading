"""
Conventions shared by the backtests, the live track record and the research
tools: when a signal is taken, when it is traded, how a forward return and a
rank IC are measured, and what a trade costs.

Each of these used to be written out where it was needed, and the copies had
drifted apart:

  * forward returns for the IC study and the research panel started at the
    signal-day close — trading on a close the moment it prints — while the
    backtests and the live track record fill one session later;
  * the research tools took signals on calendar dates (a month-end can be a
    Saturday) while the backtests used the last real session of each period;
  * the half-yearly backtest pre-loaded data at quarter-ends counted from the
    start date (March and September for a January start) but rebalanced in
    June and December, so a name that was in the index only around a
    rebalance had no prices loaded and silently dropped out.

Everything here takes its numbers from config, so changing a convention is a
one-line edit that every caller sees.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

import config

# ─────────────────────────────────────────────
# SIGNAL SESSIONS
# ─────────────────────────────────────────────


def _period_key(sessions: pd.DatetimeIndex, freq: str) -> np.ndarray:
    if freq == 'Q':
        return np.asarray(sessions.year * 10 + sessions.quarter)
    if freq == 'SA':
        return np.asarray(sessions.year * 10 + (sessions.month > 6).astype(int))
    if freq == 'A':
        return np.asarray(sessions.year)
    if freq == 'M':
        return np.asarray(sessions.year * 100 + sessions.month)
    raise ValueError(f'unknown rebalance frequency {freq!r}; '
                     f'expected one of {sorted(config.REBALANCE_PERIODS_PER_YEAR)}')


def signal_positions(sessions: pd.DatetimeIndex, freq: str,
                     include_first: bool = True) -> list[int]:
    """
    Index positions of the signal sessions: the last session of each period
    (month, quarter, half-year, year), and the first session when
    `include_first` (a backtest starts invested; a study need not).

    Calendar period-ends were used before. When one fell on a weekend the
    period ended at Friday's close and the next began at Monday's, so the
    return between them belonged to neither period and silently vanished.
    """
    if len(sessions) == 0:
        return []
    s = pd.Series(range(len(sessions)), index=sessions)
    last = s.groupby(_period_key(sessions, freq)).max().tolist()
    first = {0} if include_first else set()
    return sorted(first | {p for p in last if p > 0})


def periods_per_year(freq: str) -> int:
    return config.REBALANCE_PERIODS_PER_YEAR[freq]


def membership_dates(start: date, end: date) -> list[date]:
    """
    Dates to resolve index membership at, to pre-load data for a window: the
    start and every calendar month-end. That covers every rebalance and scan
    frequency, so no name a rebalance can rank is missing its data.
    """
    out = {start}
    out.update(ts.date() for ts in pd.date_range(start, end, freq='ME'))
    return sorted(out)


# ─────────────────────────────────────────────
# FORWARD RETURNS AND RANK IC
# ─────────────────────────────────────────────

def months_to_sessions(months: float) -> int:
    return int(round(months * config.TRADING_DAYS['1M']))


def forward_returns(px: pd.DataFrame, signal_pos: int, horizon: int,
                    lag: int | None = None) -> pd.Series | None:
    """
    Per-column return of a position taken on a signal at row `signal_pos`.

    Bought at the close `lag` sessions after the signal (config.EXECUTION_LAG
    by default) and held `horizon` sessions. `px` is adjusted closes, one row
    per session. None when the horizon has not elapsed inside `px`.

    A name with no price at entry gets NaN. One that stops trading during the
    hold keeps its last price — the delisting return is not in the data.
    """
    lag = config.EXECUTION_LAG if lag is None else lag
    p_in = signal_pos + lag
    p_out = p_in + horizon
    if p_out >= len(px):
        return None
    filled = px.ffill()
    entry = px.iloc[p_in]
    exit_ = filled.iloc[p_out]
    with np.errstate(divide='ignore', invalid='ignore'):
        r = exit_ / entry - 1.0
    return r.replace([np.inf, -np.inf], np.nan)


def rank_ic(score: pd.Series, outcome: pd.Series,
            min_names: int | None = None) -> float:
    """Spearman correlation across names; NaN with fewer than `min_names`."""
    min_names = config.MIN_IC_NAMES if min_names is None else min_names
    pair = pd.concat([score, outcome], axis=1).dropna()
    if len(pair) < min_names:
        return np.nan
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1], method='spearman'))


def ic_summary(ic: pd.Series) -> dict:
    """Mean IC, IC information ratio and share of positive periods."""
    ic = ic.dropna()
    if ic.empty:
        return {}
    sd = float(ic.std()) if len(ic) > 1 else 0.0
    return {'mean_ic': float(ic.mean()),
            'ic_ir': float(ic.mean() / sd) if sd else 0.0,
            'ic_hit_rate': float((ic > 0).mean())}


# ─────────────────────────────────────────────
# COSTS AND TIME
# ─────────────────────────────────────────────

def one_way_cost(cost_bps: float | None = None) -> float:
    """Commission plus slippage, as a fraction of the value traded."""
    bps = config.TRANSACTION_COST_BPS if cost_bps is None else cost_bps
    return (bps + config.SLIPPAGE_BPS) / 10_000.0


def years_between(index: pd.Index) -> float:
    """Calendar years from the first to the last entry of a date index."""
    return max((index[-1] - index[0]).days / config.DAYS_PER_YEAR, 1e-9)
