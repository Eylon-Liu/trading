"""Forward returns for signal evaluation, and rank migration between stored runs."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

import config
from data import yahoo
from quant import common as C


def forward_returns(tickers: list[str], as_of: date, horizon_months: int
                    ) -> pd.Series:
    """
    Total return over the next `horizon_months`, for IC work.

    Same convention as the backtest and the live track record
    (common.forward_returns): the signal is the last session at or before
    `as_of`, the position is entered config.EXECUTION_LAG sessions later and
    held `horizon_months` × 21 sessions. Empty until that has elapsed.

    The start used to be the first bar of a window opened seven days *before*
    `as_of`, so up to a week of returns that had already happened when the
    score was computed counted as "forward". It then became the signal-day
    close itself — trading on a close the instant it prints, which the
    backtest does not allow. Every momentum and trend factor is built from
    exactly those returns, which inflated their IC.
    """
    as_of = pd.to_datetime(as_of).date()
    horizon = C.months_to_sessions(horizon_months)
    # Calendar padding comfortably wider than the sessions needed.
    end = as_of + timedelta(days=int((horizon + config.EXECUTION_LAG) * 1.6) + 10)
    px = yahoo.price_history(tickers, start=as_of - timedelta(days=10),
                             end=end, field='adj_close')
    if px.empty:
        return pd.Series(dtype=float)
    signal = int(px.index.searchsorted(pd.Timestamp(as_of), side='right')) - 1
    if signal < 0:
        return pd.Series(dtype=float)
    fwd = C.forward_returns(px, signal, horizon)
    return pd.Series(dtype=float) if fwd is None else fwd


def compare_runs(run_id_a: str, run_id_b: str) -> pd.DataFrame:
    """
    Rank migration between two stored runs.

    This is what the -1M / -1Y comparison rests on: because every run is
    persisted, "what changed" is a join rather than a re-computation.
    """
    from core import db

    a = db.read_sql(
        'SELECT ticker, composite, rank, signal, sector FROM scores WHERE run_id = :r',
        {'r': run_id_a}).set_index('ticker')
    b = db.read_sql(
        'SELECT ticker, composite, rank, signal FROM scores WHERE run_id = :r',
        {'r': run_id_b}).set_index('ticker')
    if a.empty or b.empty:
        return pd.DataFrame()

    joined = a.join(b, how='outer', lsuffix='_then', rsuffix='_now')
    joined['rank_change'] = joined['rank_then'] - joined['rank_now']
    joined['score_change'] = joined['composite_now'] - joined['composite_then']
    joined['signal_changed'] = joined['signal_then'] != joined['signal_now']
    joined['status'] = np.where(
        joined['rank_then'].isna(), 'entered',
        np.where(joined['rank_now'].isna(), 'dropped', 'held'))
    return joined.sort_values('rank_change', ascending=False)
