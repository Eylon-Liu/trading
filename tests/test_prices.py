"""
Price-store consistency: completed sessions only, no skipped one-day gaps,
and a provider re-basing (split / dividend) triggers a full refetch.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from core import market_calendar as MC
from data import yahoo


def _bars(dates, close, adj=None, ticker='TEST'):
    close = list(close)
    adj = list(adj) if adj is not None else close
    return pd.DataFrame({
        'ticker': ticker,
        'date': pd.to_datetime(list(dates)),
        'open': close, 'high': [c * 1.01 for c in close],
        'low': [c * 0.99 for c in close], 'close': close,
        'adj_close': adj, 'volume': [1e6] * len(close),
    })


def _sessions(end: date, n: int) -> list[date]:
    out, d = [], end
    while len(out) < n:
        if MC.is_trading_day(d):
            out.append(d)
        d -= timedelta(days=1)
    return sorted(out)


# ── period selection ─────────────────────────────────────────────

def test_one_day_gap_is_fetched(monkeypatch):
    """The old `gap <= 1: skip` meant the evening run never got today's bar."""
    monkeypatch.setattr(yahoo, '_today_et', lambda: date(2026, 11, 10))
    p = yahoo._period_for(date(2026, 11, 9), '10y', target=date(2026, 11, 10))
    assert p == '5d'


def test_current_store_needs_no_fetch():
    assert yahoo._period_for(date(2026, 11, 10), '10y',
                             target=date(2026, 11, 10)) is None


def test_long_weekend_is_still_one_small_fetch(monkeypatch):
    monkeypatch.setattr(yahoo, '_today_et', lambda: date(2026, 11, 30))
    assert yahoo._period_for(date(2026, 11, 25), '10y',
                             target=date(2026, 11, 27)) == '1mo'


def test_empty_store_fetches_the_full_period():
    assert yahoo._period_for(None, '10y') == '10y'


# ── unfinished bars ──────────────────────────────────────────────

def test_live_session_bar_is_dropped_from_payload():
    day = date(2026, 11, 10)
    df = _bars([day - timedelta(days=1), day], [100, 101])
    midday = datetime(2026, 11, 10, 12, 0, tzinfo=MC.ET).timestamp()
    out = yahoo._drop_unfinished_bar(df, {'regularMarketTime': int(midday)})
    assert list(out['date'].dt.date) == [day - timedelta(days=1)]


def test_closed_session_bar_is_kept():
    day = date(2026, 11, 10)
    df = _bars([day - timedelta(days=1), day], [100, 101])
    after = datetime(2026, 11, 10, 16, 0, 5, tzinfo=MC.ET).timestamp()
    out = yahoo._drop_unfinished_bar(df, {'regularMarketTime': int(after)})
    assert len(out) == 2


def _et(d: date, hh: int, mm: int, ss: int = 0) -> int:
    return int(datetime(d.year, d.month, d.day, hh, mm, ss, tzinfo=MC.ET).timestamp())


def _meta(day: date, traded: tuple, ends: tuple | None = None) -> dict:
    meta = {'regularMarketTime': _et(day, *traded)}
    if ends:
        meta['currentTradingPeriod'] = {'regular': {'end': _et(day, *ends)}}
    return meta


def test_a_finished_bar_of_a_symbol_that_closes_at_three_is_kept():
    """^TNX stops at 15:00; judged by the 16:00 close its bar was always dropped."""
    day = date(2026, 12, 4)
    df = _bars([date(2026, 12, 3), day], [5.076, 5.022])
    out = yahoo._drop_unfinished_bar(df, _meta(day, (14, 59), ends=(15, 0)))
    assert list(out['date'].dt.date) == [date(2026, 12, 3), day]


def test_an_equity_bar_before_its_own_close_is_still_dropped():
    day = date(2026, 12, 4)
    df = _bars([date(2026, 12, 3), day], [100, 101])
    out = yahoo._drop_unfinished_bar(df, _meta(day, (14, 59), ends=(16, 0)))
    assert list(out['date'].dt.date) == [date(2026, 12, 3)]


def _chart_payload(days, closes, meta):
    q = {'open': list(closes), 'close': list(closes), 'volume': [1e6] * len(closes),
         'high': [None if c is None else c * 1.01 for c in closes],
         'low': [None if c is None else c * 0.99 for c in closes]}
    return {'chart': {'result': [{
        'meta': meta, 'timestamp': [_et(d, 9, 30) for d in days],
        'indicators': {'quote': [q], 'adjclose': [{'adjclose': list(closes)}]}}]}}


def _serve(monkeypatch, by_range: dict):
    monkeypatch.setattr(yahoo.http, 'fetch_json',
                        lambda url, params=None, **kw: by_range.get(params['range']))


def test_a_blanked_newest_bar_is_taken_from_the_one_day_range(monkeypatch):
    """After the close Yahoo nulls the last bar of a 5d range; 1d still has it."""
    prev, day = date(2026, 12, 3), date(2026, 12, 4)
    closed = _meta(day, (16, 0, 1), ends=(16, 0))
    _serve(monkeypatch, {
        '5d': _chart_payload([prev, day], [150.57, None], closed),
        '1d': _chart_payload([day], [138.81], closed)})
    monkeypatch.setattr(yahoo, '_yfinance_history',
                        lambda *a: pytest.fail('yfinance should not be needed'))
    df = yahoo._fetch_chart('NVDA', '5d', ttl=0, target=day)
    assert list(df['date'].dt.date) == [prev, day]
    assert df['close'].iloc[-1] == pytest.approx(138.81)
    assert df['close'].iloc[0] == pytest.approx(150.57)


def test_a_full_history_is_requested_by_start_date_not_range_max():
    """range=max comes back monthly; period1 comes back daily."""
    p = yahoo._daily_params('max', date(2016, 12, 5))
    assert 'range' not in p and p['interval'] == '1d'
    assert p['period1'] <= pd.Timestamp('2016-12-05').timestamp()
    assert 'range' not in yahoo._daily_params('max', None)
    assert yahoo._daily_params('5d', None)['range'] == '5d'


def test_monthly_bars_are_never_parsed_as_daily():
    day = date(2026, 12, 1)
    payload = _chart_payload([date(2026, 11, 1), day], [140.0, 150.0],
                             {'regularMarketTime': _et(day, 16, 0),
                              'dataGranularity': '1mo'})
    assert yahoo._parse_chart(payload, 'NVDA').empty


def test_a_bar_dated_on_a_day_without_a_session_is_refused():
    rows = yahoo._to_rows(_bars([date(2026, 11, 1), date(2026, 11, 2)],
                                [100.0, 101.0]), 'TEST')       # Sunday, Monday
    assert [r['date'] for r in rows] == [date(2026, 11, 2)]


def test_valid_bars_survive_when_no_source_has_the_target(monkeypatch):
    """The fallback failing used to discard the good bars too — NVDA sat two days behind."""
    prev, day = date(2026, 12, 3), date(2026, 12, 4)
    closed = _meta(day, (16, 0, 1), ends=(16, 0))
    _serve(monkeypatch, {
        '5d': _chart_payload([prev, day], [150.57, None], closed),
        '1d': _chart_payload([prev], [150.57], _meta(prev, (16, 0, 1)))})
    monkeypatch.setattr(yahoo, '_yfinance_history', lambda *a: pd.DataFrame())
    df = yahoo._fetch_chart('NVDA', '5d', ttl=0, target=day)
    assert list(df['date'].dt.date) == [prev]


def _fake_yfinance(monkeypatch, days, closes, meta):
    import sys
    import types

    class Ticker:
        def __init__(self, symbol):
            self.history_metadata = {}

        def history(self, period=None, auto_adjust=False):
            self.history_metadata = meta
            idx = pd.DatetimeIndex(pd.to_datetime(days)).tz_localize(MC.ET).rename('Date')
            return pd.DataFrame({'Open': closes, 'High': closes, 'Low': closes,
                                 'Close': closes, 'Adj Close': closes,
                                 'Volume': [74_496_917] * len(closes)}, index=idx)

    monkeypatch.setitem(sys.modules, 'yfinance', types.SimpleNamespace(Ticker=Ticker))


def test_the_yfinance_fallback_drops_a_bar_its_own_metadata_calls_unfinished(monkeypatch):
    """AES, delisted after Dec 1, kept getting a stale-quote bar stamped 09:33."""
    day = date(2026, 12, 4)
    _fake_yfinance(monkeypatch, [date(2026, 11, 30), day], [15.03, 15.04],
                   _meta(day, (9, 33, 38), ends=(16, 0)))
    df = yahoo._yfinance_history('AES', '5d')
    assert list(df['date'].dt.date) == [date(2026, 11, 30)]


def test_the_yfinance_fallback_refuses_monthly_bars(monkeypatch):
    months = [date(2026, m, 1) for m in range(6, 12)]
    _fake_yfinance(monkeypatch, months, [100.0] * len(months),
                   _meta(date(2026, 12, 4), (16, 0, 1), ends=(16, 0)))
    assert yahoo._yfinance_history('NVDA', 'max').empty


def test_a_reused_symbol_is_not_appended_to_the_old_company(fresh_db, fake_provider):
    """CSRA was bought out in 2018; a 2026 listing under the symbol was appended."""
    responses, _calls = fake_provider
    old = [date(2018, 4, 2), date(2018, 4, 3)]
    fresh_db.upsert(fresh_db.prices, yahoo._to_rows(
        _bars(old, [41.22, 41.23], ticker='CSRA'), 'CSRA'))
    new = _sessions(MC.last_completed_session(), 3)
    responses[('CSRA', yahoo._period_for(old[-1], '10y'))] = \
        _bars(new, [25.07] * 3, ticker='CSRA')

    yahoo.update_prices(['CSRA'])
    px = fresh_db.read_sql('SELECT date FROM prices')
    assert sorted(pd.to_datetime(px['date']).dt.date) == old
    err = fresh_db.read_sql("SELECT last_error FROM ingest_log "
                            "WHERE source='prices' AND key='CSRA'")
    assert 'symbol reused' in err['last_error'].iloc[-1]


def test_a_delisted_names_leftover_quote_is_not_written(fresh_db, fake_provider):
    """AVB, gone after 2026-08-24, came back as one stale pre-split bar."""
    responses, _calls = fake_provider
    days = _sessions(MC.last_completed_session() - timedelta(days=20), 8)
    fresh_db.upsert(fresh_db.prices, yahoo._to_rows(_bars(days, [65.0] * 8), 'TEST'))
    responses[('TEST', yahoo._period_for(days[-1], '10y'))] = \
        _bars([days[3]], [184.06])

    yahoo.update_prices(['TEST'])
    px = fresh_db.read_sql('SELECT close FROM prices')
    assert set(px['close']) == {65.0}
    err = fresh_db.read_sql("SELECT last_error FROM ingest_log "
                            "WHERE source='prices' AND key='TEST'")
    assert 'delisted' in err['last_error'].iloc[-1]


def test_a_symbol_given_to_another_security_is_never_fetched(fresh_db, fake_provider,
                                                             monkeypatch):
    """PARA: Yahoo's symbol now quotes an unrelated $100,000 instrument."""
    import config
    responses, calls = fake_provider
    monkeypatch.setattr(config, 'REUSED_SYMBOLS', {'PARA': 'another security'})
    yahoo.update_prices(['PARA'])
    assert calls == []
    assert fresh_db.read_sql('SELECT COUNT(*) AS n FROM prices')['n'].iloc[0] == 0


# ── basis changes ────────────────────────────────────────────────

def test_split_is_detected_as_a_basis_change():
    days = [date(2026, 11, 2), date(2026, 11, 3)]
    stored = _bars(days, [1000, 1010])
    fresh = _bars(days, [100, 101])           # 10-for-1, history restated
    assert yahoo._basis_changed(fresh, stored)


def test_dividend_readjustment_is_detected():
    days = [date(2026, 11, 2), date(2026, 11, 3)]
    stored = _bars(days, [100, 101], adj=[100, 101])
    fresh = _bars(days, [100, 101], adj=[99.5, 100.495])   # 0.5% dividend
    assert yahoo._basis_changed(fresh, stored)


def test_rounding_noise_is_not_a_basis_change():
    days = [date(2026, 11, 2), date(2026, 11, 3)]
    stored = _bars(days, [100, 101])
    fresh = _bars(days, [100.00001, 101.00001])
    assert not yahoo._basis_changed(fresh, stored)


# ── end to end against a real store ──────────────────────────────

@pytest.fixture
def fake_provider(monkeypatch):
    """Serve canned frames per (ticker, period); record what was asked."""
    responses: dict = {}
    calls: list = []

    def fetch(ticker, period='10y', ttl=None, target=None, start=None):
        calls.append((ticker, period))
        return responses.get((ticker, period), pd.DataFrame()).copy()

    monkeypatch.setattr(yahoo, '_fetch_chart', fetch)
    return responses, calls


def test_split_triggers_full_history_rewrite(fresh_db, fake_provider, monkeypatch):
    responses, calls = fake_provider
    target = MC.last_completed_session()
    days = _sessions(target, 6)
    old, new = days[:-1], days

    # Stored history on the pre-split basis, current to the day before target.
    fresh_db.upsert(fresh_db.prices, yahoo._to_rows(
        _bars(old, [1000.0] * len(old)), 'TEST'))

    restated = _bars(new, [100.0] * len(new))
    for _days, period in yahoo._RANGES:
        responses[('TEST', period)] = restated
    responses[('TEST', 'max')] = restated

    yahoo.update_prices(['TEST'])

    px = fresh_db.read_sql('SELECT date, close FROM prices ORDER BY date')
    assert len(px) == len(new)
    assert set(px['close']) == {100.0}, 'old bars must be rewritten, not mixed'
    assert len(calls) == 2                    # incremental, then full refetch


def test_failed_refetch_keeps_store_consistent(fresh_db, fake_provider):
    responses, _calls = fake_provider
    target = MC.last_completed_session()
    days = _sessions(target, 6)
    fresh_db.upsert(fresh_db.prices, yahoo._to_rows(
        _bars(days[:-1], [1000.0] * 5), 'TEST'))

    # Only the short incremental range answers; the full refetch is empty.
    responses[('TEST', yahoo._period_for(days[-2], '10y', target))] = \
        _bars(days, [100.0] * 6)

    yahoo.update_prices(['TEST'])
    px = fresh_db.read_sql('SELECT close FROM prices')
    assert set(px['close']) == {1000.0}, 'no post-split bars mixed in'


def test_bars_after_the_last_completed_session_are_never_stored(fresh_db, fake_provider):
    responses, _calls = fake_provider
    target = MC.last_completed_session()
    live = MC.next_trading_day(target)
    days = _sessions(target, 3) + [live]
    responses[('TEST', '10y')] = _bars(days, [10.0, 11.0, 12.0, 13.0])

    yahoo.update_prices(['TEST'])
    stored = pd.to_datetime(
        fresh_db.read_sql('SELECT date FROM prices')['date']).dt.date
    assert live not in set(stored)
    assert target in set(stored)


def test_profiles_stop_at_the_first_429_and_say_so(fresh_db, monkeypatch):
    """Every request got a 429 for a month and the ingest logged success."""
    import pytest

    class YFRateLimitError(Exception):
        pass

    calls = []

    def refused(ticker):
        calls.append(ticker)
        raise YFRateLimitError('Too Many Requests. Rate limited.')

    import yfinance
    monkeypatch.setattr(yfinance, 'Ticker', lambda t, **k: type(
        'T', (), {'info': property(lambda self: refused(t))})())
    monkeypatch.setattr(yahoo.config, 'MAX_WORKERS', 2)

    with pytest.raises(yahoo.ProfilesRefused, match='0 of 40 stored'):
        yahoo.update_profiles([f'T{i:02d}' for i in range(40)], date(2026, 12, 8))

    assert len(calls) <= 2
    log = fresh_db.read_sql("SELECT last_success, last_error FROM ingest_log "
                            "WHERE source = 'profiles'")
    assert log['last_success'].isna().all()
    assert '429' in log['last_error'].iloc[0]


def test_profiles_that_come_back_are_recorded_as_a_success(fresh_db, monkeypatch):
    monkeypatch.setattr(yahoo, '_fetch_info', lambda t: {
        'symbol': t, 'trailingPE': 21.0, 'forwardPE': 18.0, 'marketCap': 1e10})
    assert yahoo.update_profiles(['AAA', 'BBB'], date(2026, 12, 8)) == 2
    log = fresh_db.read_sql("SELECT rows, last_error FROM ingest_log "
                            "WHERE source = 'profiles'")
    assert log['last_error'].isna().all() and log['rows'].iloc[0] == 2
