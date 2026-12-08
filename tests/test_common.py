"""
quant/common.py — the conventions the backtests, the live track record and
the research tools share — and the bugs the consolidation fixed.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

import config
from quant import backtest as BT
from quant import common as C
from quant import engine as EN


def _sessions(start, end):
    return pd.bdate_range(start, end)


# ── signal sessions ──────────────────────────────────────────────

def test_half_year_signals_are_the_last_sessions_of_june_and_december():
    s = _sessions('2024-01-02', '2025-12-31')
    got = [s[p].date() for p in C.signal_positions(s, 'SA', include_first=False)]
    assert got == [date(2024, 6, 28), date(2024, 12, 31),
                   date(2025, 6, 30), date(2025, 12, 31)]


def test_unknown_frequency_is_refused():
    with pytest.raises(ValueError, match='unknown rebalance frequency'):
        C.signal_positions(_sessions('2024-01-02', '2024-03-01'), 'ME')


def test_membership_is_resolved_at_every_month_end():
    """
    The half-yearly pre-load used to resolve membership at quarter-ends
    counted from the start (March, September) while rebalancing in June and
    December, so a name in the index only around a June rebalance had no
    data loaded and dropped out of the ranking.
    """
    dates = C.membership_dates(date(2024, 1, 15), date(2024, 12, 31))
    assert date(2024, 1, 15) in dates
    assert date(2024, 6, 30) in dates and date(2024, 12, 31) in dates
    assert len(dates) == 13


def test_preload_sees_a_name_that_was_a_member_only_in_june(monkeypatch):
    class Spec:
        preset = None

        def resolve(self, as_of):
            return ['AAA', 'JUNE'] if as_of.month == 6 else ['AAA']

    seen = {}
    monkeypatch.setattr(BT.sec, 'facts_asof', lambda names, end: pd.DataFrame())
    monkeypatch.setattr(BT.yahoo, 'split_factors', lambda names: pd.DataFrame())
    monkeypatch.setattr(BT.yahoo, 'bulk_ohlc',
                        lambda names, start=None, end=None: seen.setdefault('n', names))
    monkeypatch.setattr(BT.sec, 'insiders_asof', lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(BT.sec, 'events_asof', lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(BT.factorcache, 'data_version', lambda: 'v')

    pre = BT._preload(Spec(), date(2024, 1, 2), date(2024, 12, 31))
    assert 'JUNE' in pre.tickers


# ── forward returns and IC ───────────────────────────────────────

def test_forward_return_enters_after_the_execution_lag():
    s = _sessions('2024-01-02', '2024-03-01')
    px = pd.DataFrame({'X': np.arange(len(s), dtype=float) + 100}, index=s)
    r = C.forward_returns(px, 5, 10)
    entry = px.iloc[5 + config.EXECUTION_LAG, 0]
    assert r['X'] == pytest.approx(px.iloc[5 + config.EXECUTION_LAG + 10, 0] / entry - 1)
    assert C.forward_returns(px, len(s) - 3, 10) is None, 'horizon not elapsed'


def test_a_name_that_stops_trading_keeps_its_last_price():
    s = _sessions('2024-01-02', '2024-02-01')
    px = pd.DataFrame({'X': [100.0] * len(s)}, index=s)
    px.iloc[4:, 0] = np.nan
    px.iloc[3, 0] = 80.0
    assert C.forward_returns(px, 1, 10, lag=1)['X'] == pytest.approx(-0.2)


def test_rank_ic_needs_enough_names():
    a = pd.Series(range(20), dtype=float)
    assert C.rank_ic(a, a * 2) == pytest.approx(1.0)
    assert np.isnan(C.rank_ic(a.head(config.MIN_IC_NAMES - 1),
                              a.head(config.MIN_IC_NAMES - 1)))


def test_ic_summary():
    out = C.ic_summary(pd.Series([0.1, -0.1, 0.3, np.nan]))
    assert out['mean_ic'] == pytest.approx(0.1)
    assert out['ic_hit_rate'] == pytest.approx(2 / 3)
    assert C.ic_summary(pd.Series(dtype=float)) == {}


# ── costs ────────────────────────────────────────────────────────

def test_one_way_cost_adds_slippage():
    assert C.one_way_cost(10) == pytest.approx((10 + config.SLIPPAGE_BPS) / 1e4)
    assert C.one_way_cost() == C.one_way_cost(config.TRANSACTION_COST_BPS)


# ── one market-cap rule ──────────────────────────────────────────

def test_universe_bounds_and_strategy_gate_share_one_cap_rule():
    raw = pd.DataFrame({'MARKET_CAP': [1e9, 5e9, np.nan, 50e9]},
                       index=['S', 'M', '?', 'L'])
    assert list(EN._cap_within(raw, lo=2e9, hi=20e9)) == [False, True, True, False]
    assert list(EN._cap_within(raw.drop(columns='MARKET_CAP'), lo=2e9)) == [True] * 4


# ── facts as of a date ───────────────────────────────────────────

def test_factor_inputs_report_only_new_filers():
    facts = pd.DataFrame({'ticker': ['A', 'B', 'C'],
                          'filed': pd.to_datetime(['2024-01-10', '2024-02-10',
                                                   '2024-03-10'])})
    pre = BT._Preload(['A', 'B', 'C'], facts, 'v', pd.DataFrame(), (), None, None)
    f0, changed = pre.factor_inputs(date(2024, 1, 31), None)
    assert list(f0['ticker']) == ['A'] and changed is None
    f1, changed = pre.factor_inputs(date(2024, 2, 29), date(2024, 1, 31))
    assert list(f1['ticker']) == ['A', 'B'] and changed == {'B'}
