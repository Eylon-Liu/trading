"""
The Massive gap fill, and the Yahoo fallback changes around it.

No test makes a network call: http.fetch, the chart fetch and the grouped
daily request are all replaced.
"""

from __future__ import annotations

import json
from datetime import date, datetime

import pandas as pd
import pytest

import config
from core import http
from core import market_calendar as MC
from data import massive, yahoo
from tests.test_prices import _bars, _sessions

FAKE_KEY = 'test-key-not-real'


# ── the client ───────────────────────────────────────────────────

def test_key_goes_in_a_header_and_tickers_use_the_store_spelling(monkeypatch):
    monkeypatch.setattr(config, 'MASSIVE_API_KEY', FAKE_KEY)
    seen = {}

    def fetch(url, params=None, category='_default', headers=None, **kw):
        seen.update(url=url, params=params, headers=headers)
        return json.dumps({'status': 'OK', 'results': [
            {'T': 'BRK.B', 'o': 1, 'h': 2, 'l': 0.5, 'c': 1.5, 'v': 10},
            {'T': 'AAPL', 'o': 1, 'h': 2, 'l': 0.5, 'c': None, 'v': 10},
        ]}).encode()

    monkeypatch.setattr(http, 'fetch', fetch)
    out = massive.grouped_daily(date(2026, 12, 7))

    assert seen['url'].endswith('/stocks/2026-12-07')
    assert seen['headers'] == {'Authorization': f'Bearer {FAKE_KEY}'}
    assert FAKE_KEY not in seen['url'] + json.dumps(seen['params'])
    assert list(out['ticker']) == ['BRK-B']          # null close dropped
    assert out['adj_close'].iloc[0] == out['close'].iloc[0] == 1.5


def test_nothing_is_requested_without_a_key(monkeypatch):
    monkeypatch.setattr(config, 'MASSIVE_API_KEY', None)
    monkeypatch.setattr(http, 'fetch', lambda *a, **k: pytest.fail('fetched'))
    assert massive.grouped_daily(date(2026, 12, 7)).empty
    assert massive.fill_bars({'X': [date(2026, 12, 7)]}) == {}


def test_free_plan_serves_a_session_from_8_15_pm_et():
    day = date(2026, 12, 7)
    assert not massive.available(day, datetime(2026, 12, 7, 20, 10, tzinfo=MC.ET))
    assert massive.available(day, datetime(2026, 12, 7, 20, 15, tzinfo=MC.ET))
    assert massive.available(day, datetime(2026, 12, 8, 9, 0, tzinfo=MC.ET))


def test_sessions_not_yet_served_are_not_requested(monkeypatch):
    monkeypatch.setattr(config, 'MASSIVE_API_KEY', FAKE_KEY)
    asked = []
    monkeypatch.setattr(massive, 'grouped_daily',
                        lambda d: asked.append(d) or pd.DataFrame())
    early = datetime(2026, 12, 7, 18, 30, tzinfo=MC.ET)
    massive.fill_bars({'X': [date(2026, 12, 4), date(2026, 12, 7)]}, now=early)
    assert asked == [date(2026, 12, 4)]


# ── the Yahoo fallback ───────────────────────────────────────────

def test_chart_bars_survive_a_failed_yfinance_and_the_cache_is_dropped(monkeypatch):
    target = MC.last_completed_session()
    days = _sessions(target, 4)
    chart = _bars(days[:-1], [10.0, 11.0, 12.0])     # target bar missing
    monkeypatch.setattr(http, 'fetch_json', lambda *a, **k: {'stub': 1})
    monkeypatch.setattr(yahoo, '_parse_chart', lambda p, t: chart.copy())
    monkeypatch.setattr(yahoo, '_yfinance_history', lambda t, p: pd.DataFrame())
    dropped = []
    monkeypatch.setattr(http, 'invalidate',
                        lambda url, params, category: dropped.append(params))

    out = yahoo._fetch_chart('TEST', '5d', target=target)
    assert list(out['close']) == [10.0, 11.0, 12.0]
    # Both the multi-day answer and the one-day answer lacked the target.
    assert [p.get('range') for p in dropped] == ['5d', '1d'], \
        'an incomplete payload must not stay cached'


def test_the_later_answer_wins(monkeypatch):
    target = MC.last_completed_session()
    days = _sessions(target, 4)
    monkeypatch.setattr(http, 'fetch_json', lambda *a, **k: {'stub': 1})
    monkeypatch.setattr(yahoo, '_parse_chart',
                        lambda p, t: _bars(days[:-1], [1.0, 2.0, 3.0]))
    monkeypatch.setattr(yahoo, '_yfinance_history',
                        lambda t, p: _bars(days, [1.0, 2.0, 3.0, 4.0]))
    monkeypatch.setattr(http, 'invalidate', lambda *a, **k: None)
    assert yahoo._fetch_chart('TEST', '5d', target=target)['close'].iloc[-1] == 4.0


# ── end to end against a real store ──────────────────────────────

@pytest.fixture
def stuck_yahoo(monkeypatch):
    """Yahoo answers, but never with the target session."""
    target = MC.last_completed_session()
    days = _sessions(target, 6)

    def fetch(ticker, period='10y', ttl=None, target=None):
        return _bars(days[:-1], [100.0] * 5, ticker=ticker)

    monkeypatch.setattr(yahoo, '_fetch_chart', fetch)
    return target, days


def _errors(db):
    return db.read_sql("SELECT key, last_error FROM ingest_log "
                       "WHERE source = 'prices' AND last_error IS NOT NULL")


def _massive_serves(monkeypatch, bars):
    monkeypatch.setattr(config, 'MASSIVE_API_KEY', FAKE_KEY)
    monkeypatch.setattr(massive, 'available', lambda d, now=None: True)
    monkeypatch.setattr(massive, 'grouped_daily',
                        lambda d: bars[bars['date'] == pd.Timestamp(d)])


def test_missing_session_is_filled_from_massive(fresh_db, stuck_yahoo, monkeypatch):
    target, days = stuck_yahoo
    fresh_db.upsert(fresh_db.prices,
                    yahoo._to_rows(_bars(days[:-2], [100.0] * 4), 'TEST'))
    _massive_serves(monkeypatch, _bars([target], [101.0], ticker='TEST'))

    yahoo.update_prices(['TEST'])

    px = fresh_db.read_sql('SELECT date, close FROM prices ORDER BY date')
    assert pd.to_datetime(px['date']).dt.date.iloc[-1] == target
    assert px['close'].iloc[-1] == 101.0
    assert _errors(fresh_db).empty


def test_without_a_key_the_gap_is_an_error_not_a_success(fresh_db, stuck_yahoo,
                                                        monkeypatch):
    target, days = stuck_yahoo
    monkeypatch.setattr(config, 'MASSIVE_API_KEY', None)
    fresh_db.upsert(fresh_db.prices,
                    yahoo._to_rows(_bars(days[:-2], [100.0] * 4), 'TEST'))

    yahoo.update_prices(['TEST'])

    errs = _errors(fresh_db)
    assert list(errs['key']) == ['TEST']
    assert str(target) in errs['last_error'].iloc[0]


def test_a_split_sized_jump_is_not_filled(fresh_db, stuck_yahoo, monkeypatch):
    target, days = stuck_yahoo
    fresh_db.upsert(fresh_db.prices,
                    yahoo._to_rows(_bars(days[:-2], [100.0] * 4), 'TEST'))
    _massive_serves(monkeypatch, _bars([target], [10.0], ticker='TEST'))

    yahoo.update_prices(['TEST'])

    hi = fresh_db.read_sql('SELECT MAX(date) AS hi FROM prices')['hi'].iloc[0]
    assert pd.to_datetime(hi).date() < target
    assert not _errors(fresh_db).empty


def test_a_two_for_one_split_is_not_filled(fresh_db, stuck_yahoo, monkeypatch):
    """Massive's bars are split-adjusted: a 2-for-1 split the store has not
    been restated for reads as a -50% day, which a 50% bound let through."""
    target, days = stuck_yahoo
    fresh_db.upsert(fresh_db.prices,
                    yahoo._to_rows(_bars(days[:-2], [100.0] * 4), 'TEST'))
    _massive_serves(monkeypatch, _bars([target], [50.5], ticker='TEST'))

    yahoo.update_prices(['TEST'])

    hi = fresh_db.read_sql('SELECT MAX(date) AS hi FROM prices')['hi'].iloc[0]
    assert pd.to_datetime(hi).date() < target


def test_a_history_kept_on_its_old_basis_is_not_extended(fresh_db, monkeypatch):
    """Yahoo re-based the history (a dividend) but the full refetch failed,
    so the stored bars stay on the old basis. Appending bars on the new one
    would mix the two, which is what keeping the stored bars avoids."""
    target = MC.last_completed_session()
    days = _sessions(target, 6)
    fresh_db.upsert(fresh_db.prices,
                    yahoo._to_rows(_bars(days[:-2], [100.0] * 4), 'TEST'))

    def fetch(ticker, period='10y', ttl=None, target=None, start=None):
        if start is not None:                       # the full refetch fails
            return pd.DataFrame()
        # Same closes, adj_close moved by a dividend; target still missing.
        return _bars(days[:-1], [100.0] * 5, adj=[99.0] * 5, ticker=ticker)

    monkeypatch.setattr(yahoo, '_fetch_chart', fetch)
    # Massive has both missing sessions, close to the stored close.
    _massive_serves(monkeypatch, _bars(days[-2:], [101.0] * 2, ticker='TEST'))

    yahoo.update_prices(['TEST'])

    assert _stored_dates(fresh_db) == days[:-2]
    assert not _errors(fresh_db).empty


def test_a_delisted_name_is_not_revived_from_massive(fresh_db, monkeypatch):
    """Yahoo serves only a stale leftover bar; the gap after it is not a
    provider hiccup for a second provider to paper over."""
    target = MC.last_completed_session()
    days = _sessions(target, 6)
    fresh_db.upsert(fresh_db.prices,
                    yahoo._to_rows(_bars(days[:-2], [100.0] * 4), 'TEST'))
    monkeypatch.setattr(yahoo, '_fetch_chart',
                        lambda *a, **k: _bars([days[1]], [280.0], ticker='TEST'))
    _massive_serves(monkeypatch, _bars(days[-2:], [101.0] * 2, ticker='TEST'))

    yahoo.update_prices(['TEST'])

    assert _stored_dates(fresh_db) == days[:-2]
    assert 'delisted' in _errors(fresh_db)['last_error'].iloc[0]


def _stuck_since(fresh_db, monkeypatch, n_sessions, stored):
    target = MC.last_completed_session()
    days = _sessions(target, n_sessions)
    fresh_db.upsert(fresh_db.prices, yahoo._to_rows(
        _bars(days[:stored], [100.0] * stored), 'TEST'))
    monkeypatch.setattr(yahoo, '_fetch_chart', lambda *a, **k: pd.DataFrame())
    return target, days


def _stored_dates(db):
    return list(pd.to_datetime(
        db.read_sql('SELECT date FROM prices ORDER BY date')['date']).dt.date)


def test_a_long_gap_closes_oldest_first_over_several_runs(fresh_db, monkeypatch):
    target, days = _stuck_since(fresh_db, monkeypatch, 10, 3)   # 7 missing
    _massive_serves(monkeypatch, _bars(days[3:], [101.0] * 7, ticker='TEST'))

    yahoo.update_prices(['TEST'])
    assert _stored_dates(fresh_db) == days[:8], 'first run: oldest five'

    yahoo.update_prices(['TEST'])
    assert _stored_dates(fresh_db) == days, 'second run: the rest'


def test_a_session_not_yet_served_stops_the_fill_without_a_hole(fresh_db,
                                                                 monkeypatch):
    target, days = _stuck_since(fresh_db, monkeypatch, 5, 2)    # 3 missing
    # Massive has the two older sessions but not the target yet.
    _massive_serves(monkeypatch, _bars(days[2:4], [101.0] * 2, ticker='TEST'))

    yahoo.update_prices(['TEST'])
    assert _stored_dates(fresh_db) == days[:4]
    assert not _errors(fresh_db).empty, 'the target is still missing'


def test_a_gap_older_than_the_lookback_is_left_alone(fresh_db, monkeypatch):
    target, days = _stuck_since(fresh_db, monkeypatch,
                                yahoo._GAP_FILL_LOOKBACK + 3, 2)
    asked = []
    monkeypatch.setattr(config, 'MASSIVE_API_KEY', FAKE_KEY)
    monkeypatch.setattr(massive, 'available', lambda d, now=None: True)
    monkeypatch.setattr(massive, 'grouped_daily',
                        lambda d: asked.append(d) or pd.DataFrame())

    yahoo.update_prices(['TEST'])
    assert asked == [], 'a delisting should not cost requests every run'
