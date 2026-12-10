"""
Index membership is kept current, and says so when it is not.

On 2026-12-09 the brief named six stocks with no close: two acquired on
12-01 and four that had left the S&P 500. The list itself was refreshed
weekly, after the day's names were chosen, and a page that no longer held
the constituents (the Dow's, from 2026-07-30) was logged as a success, so
DIA's list sat at 08-10 for four months.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import pytest

import config
from data import members as M


def _snapshot(db, tickers, as_of, index='SPY'):
    db.upsert(db.index_members, [{
        'index_symbol': index, 'ticker': t, 'as_of': as_of,
        'source': 'wiki_revision', 'confidence': 0.9, 'weight': None} for t in tickers])


def _sessions(n):
    from core import market_calendar as MC
    out = [MC.last_completed_session()]
    while len(out) < n:
        out.append(MC.previous_trading_day(out[-1]))
    return sorted(out)


def _bars(db, ticker, days):
    db.upsert(db.prices, [{'ticker': ticker, 'date': d, 'open': 10.0, 'high': 10.0,
                           'low': 10.0, 'close': 10.0, 'adj_close': 10.0,
                           'volume': 1e6} for d in days])


def _eight_k(db, ticker, filed, items):
    db.upsert(db.sec_filings, [{
        'accession': f'{ticker}-{filed}-{items}', 'cik': '1', 'ticker': ticker,
        'form': '8-K', 'items': items, 'filing_date': filed, 'report_date': filed,
        'primary_doc': ''}])


# ── reading the list from wherever it lives now ─────────────────────

def _pages(monkeypatch, tables):
    """tables: page -> tickers, or None when the page did not exist yet."""
    monkeypatch.setattr(M, '_revision_at',
                        lambda page, as_of: None if tables.get(page) is None
                        else (hash(page) % 1000, datetime(2026, 12, 1)))
    by_rev = {hash(p) % 1000: t for p, t in tables.items() if t is not None}
    monkeypatch.setattr(M.http, 'fetch_text',
                        lambda url, params=None, **k: str(params['oldid']))
    monkeypatch.setattr(M, '_parse_constituent_table', lambda html: by_rev[int(html)])


def test_the_dow_is_read_from_the_page_its_list_moved_to(monkeypatch):
    dow = [f'D{i}' for i in range(30)]
    _pages(monkeypatch, {'List of Dow Jones Industrial Average companies': dow,
                         'Dow Jones Industrial Average': []})
    assert M.members_from_wiki('DIA', date(2026, 12, 9)) == dow


def test_an_old_date_falls_back_to_the_old_page(monkeypatch):
    dow = [f'D{i}' for i in range(30)]
    _pages(monkeypatch, {'List of Dow Jones Industrial Average companies': None,
                         'Dow Jones Industrial Average': dow})
    assert M.members_from_wiki('DIA', date(2019, 1, 31)) == dow


def test_a_page_without_the_constituents_is_not_an_empty_index(monkeypatch):
    _pages(monkeypatch, {'List of NASDAQ-100 companies': ['AAPL', 'MSFT'],
                         'Nasdaq-100': []})
    assert M.members_from_wiki('QQQ', date(2026, 12, 9)) == []


def test_reading_no_list_is_recorded_as_a_failure(fresh_db, monkeypatch):
    fresh_db.record_ingest('members', 'DIA', rows=30)
    before = fresh_db.read_sql("SELECT last_success FROM ingest_log "
                               "WHERE key = 'DIA'")['last_success'].iloc[0]
    monkeypatch.setattr(M, 'members_from_wiki', lambda idx, as_of: [])
    monkeypatch.setattr(M, 'nport_holdings', lambda idx: pd.DataFrame())
    with pytest.raises(M.MembershipUnreadable, match='Dow Jones'):
        M.backfill('DIA', date.today() - timedelta(days=7))
    row = fresh_db.read_sql("SELECT last_success, last_error FROM ingest_log "
                            "WHERE source = 'members' AND key = 'DIA'")
    assert 'no constituents list' in row['last_error'].iloc[0]
    assert row['last_success'].iloc[0] == before


def test_an_unchanged_list_is_still_a_success(fresh_db, monkeypatch):
    names = [f'S{i}' for i in range(500)]
    _snapshot(fresh_db, names, date.today() - timedelta(days=20))
    monkeypatch.setattr(M, 'members_from_wiki', lambda idx, as_of: names)
    monkeypatch.setattr(M, 'nport_holdings', lambda idx: pd.DataFrame())
    assert M.backfill('SPY', date.today() - timedelta(days=7)) == 0
    assert M.staleness('SPY') == []


def test_a_filings_only_index_with_no_filing_read_fails(fresh_db, monkeypatch):
    monkeypatch.setattr(M, 'nport_holdings', lambda idx: pd.DataFrame())
    with pytest.raises(M.MembershipUnreadable, match='N-PORT'):
        M.backfill('IWM', date.today() - timedelta(days=7))


# ── refreshed every run, every tracked index ────────────────────────

def test_membership_is_refreshed_daily_for_every_tracked_index(fresh_db, monkeypatch):
    from data import sync
    assert sync.SOURCES['members'].max_age_hours < 24
    done = []

    def backfill(idx, start):
        done.append(idx)
        if idx == 'DIA':
            raise M.MembershipUnreadable('no constituents list readable')
        fresh_db.record_ingest('members', idx, rows=1)
        return 1
    monkeypatch.setattr(M, 'backfill', backfill)
    rep = sync.sync([], index='SPY', sources=['members'])
    assert sorted(done) == sorted(config.TRACKED_INDEXES)
    assert rep.results[0].failed_keys == ['DIA'] and rep.results[0].rows == 3
    assert sync.stale_keys('members', list(config.TRACKED_INDEXES)) == ['DIA']


def test_the_daily_run_refreshes_membership_before_choosing_names(fresh_db, monkeypatch):
    import cli
    from data import sync
    order = []

    def fake_sync(tickers, index=None, sources=None, **k):
        order.append(('sync', tuple(sources) if sources else 'all'))
        return sync.SyncReport()
    monkeypatch.setattr(sync, 'sync', fake_sync)
    monkeypatch.setattr(M, 'latest_members', lambda idx: order.append('names') or ['AAPL'])
    cli.main(['daily', '--date', str(_sessions(1)[0]), '--no-email', '--index', 'SPY',
              '--skip-screens', '--no-llm'])
    assert order[:2] == [('sync', ('members',)), 'names']
    assert order[2][0] == 'sync' and 'members' not in order[2][1]


# ── signs the stored list is out of date ────────────────────────────

def test_a_list_not_confirmed_lately_is_stale(fresh_db):
    assert [p['kind'] for p in M.staleness('SPY')] == ['refresh']
    fresh_db.record_ingest('members', 'SPY', rows=0)
    assert M.staleness('SPY') == []
    later = date.today() + timedelta(days=config.MEMBERS_MAX_AGE_DAYS + 1)
    assert 'last confirmed' in M.staleness('SPY', later)[0]['detail']
    fresh_db.record_ingest('members', 'SPY', error='HTTP 503')
    assert 'HTTP 503' in M.staleness('SPY')[0]['detail']


def test_a_member_acquired_after_the_list_was_taken(fresh_db):
    """AES and Bio-Techne filed 2.01, 3.01 and 5.01 on 2026-12-02."""
    fresh_db.record_ingest('members', 'SPY', rows=0)
    days = _sessions(6)
    _snapshot(fresh_db, ['AES', 'TECH', 'NVDA', 'XYZ'], days[0])
    _eight_k(fresh_db, 'AES', days[2], '2.01,3.01,3.03,5.01,5.02,9.01')
    _eight_k(fresh_db, 'NVDA', days[2], '3.01')            # a listing transfer
    _eight_k(fresh_db, 'XYZ', days[0] - timedelta(days=3), '3.01,5.01')  # before the list
    found = M.staleness('SPY')
    assert [(p['kind'], p['ticker']) for p in found] == [('acquired', 'AES')]


def test_a_member_that_stopped_trading(fresh_db):
    fresh_db.record_ingest('members', 'SPY', rows=0)
    days = _sessions(6)
    _snapshot(fresh_db, ['AES', 'LAG', 'OK'], days[0])
    _bars(fresh_db, 'SPY', days)
    _bars(fresh_db, 'OK', days)
    _bars(fresh_db, 'LAG', days[:-2])                      # two sessions behind
    _bars(fresh_db, 'AES', days[:-3])                      # three: delisted
    assert [(p['kind'], p['ticker']) for p in M.staleness('SPY')] == [('stopped', 'AES')]


def test_an_index_the_routine_does_not_price_is_not_called_delisted(fresh_db):
    """38 Russell 2000 names with a few bars from August read as stopped."""
    days = _sessions(6)
    fresh_db.record_ingest('members', 'IWM', rows=0)
    _snapshot(fresh_db, ['SMALL', 'BOTH'], days[0], index='IWM')
    _snapshot(fresh_db, ['BOTH'], days[0], index='SPY')
    for t in ('IWM', 'SPY'):
        _bars(fresh_db, t, days)
    _bars(fresh_db, 'SMALL', days[:1])                     # priced once, long ago
    _bars(fresh_db, 'BOTH', days[:2])                      # an S&P name: priced daily
    assert [(p['kind'], p['ticker']) for p in M.staleness('IWM')] == [('stopped', 'BOTH')]


def test_the_audit_reports_stale_membership(fresh_db):
    from quant import validate as V
    for idx in config.TRACKED_INDEXES:
        fresh_db.record_ingest('members', idx, rows=0)
    days = _sessions(4)
    _snapshot(fresh_db, ['AES', 'NVDA'], days[0])
    _eight_k(fresh_db, 'AES', days[1], '2.01,3.01,5.01')
    fresh_db.record_ingest('members', 'DIA', error='no constituents list readable')
    found = {f.check: f for f in V.check_membership_current()}
    assert found['member acquired after the list'].examples[0][0] == 'SPY:AES'
    assert found['membership not confirmed'].examples[0][0] == 'DIA'
    assert all(f.severity == 'error' for f in found.values())


def test_the_brief_says_when_membership_is_out_of_date(fresh_db):
    from reports import builder as B
    days = _sessions(4)
    _snapshot(fresh_db, ['AES', 'NVDA'], days[0])
    for t in ('SPY', 'NVDA'):
        _bars(fresh_db, t, days)
    fresh_db.record_ingest('members', 'SPY', rows=0)
    assert B.membership_warnings('SPY', date.today()) == []
    _eight_k(fresh_db, 'AES', days[1], '2.01,3.01,5.01')
    [line] = B.membership_warnings('SPY', date.today())
    assert line.startswith('S&P 500 membership may be out of date') and 'AES' in line
    assert line in B.freshness_warnings(date.today(), days[-1])


def test_the_backup_run_retries_a_failed_membership_refresh(fresh_db):
    import cli
    from data.universe import parse_spec
    session = _sessions(1)[0]
    spec = parse_spec('SPY')
    _snapshot(fresh_db, ['AAA'], session - timedelta(days=30))
    _bars(fresh_db, 'AAA', [session])
    fresh_db.upsert(fresh_db.runs, [{
        'run_id': f'r-{k}', 'as_of': session, 'strategy': k,
        'universe_spec_json': spec.to_json(), 'universe_tickers': 'AAA',
        'params_json': '{}', 'universe_n': 1} for k in cli._all_strategy_keys()])
    fresh_db.record_ingest('members', 'SPY', error='HTTP 503')
    sources, why = cli._backup_plan('SPY', spec, session, [], [])
    assert sources == ['members', 'prices'] and 'HTTP 503' in why
