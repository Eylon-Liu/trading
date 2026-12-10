"""
Checks that would have caught the errors found in the November 2026 audit,
and the fixes behind them.

Each error was a well-formed row describing the wrong thing: an OTC shell
matched as Target, Physicians Realty's filings stored as Healthpeak's, a
spin-off read as a split, a shell's one-share cover page pricing Fox at $35,
one Brown-Forman holding stored as two tickers. Nothing about any of them was
malformed, so each check compares two sources that fail independently.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from quant import validate as V


def _fact(ticker, cik, concept, filed, val, period_end=None, form='10-Q'):
    filed = pd.Timestamp(filed).date()
    end = pd.Timestamp(period_end).date() if period_end else filed
    return {'cik': cik, 'tag': concept, 'unit': 'shares', 'period_start': end,
            'period_end': end, 'filed': filed, 'form': form, 'ticker': ticker,
            'concept': concept, 'fy': end.year, 'fp': 'Q', 'val': float(val)}


# ─────────────────────────────────────────────
# SPLIT EVENTS AGAINST THE FILINGS
# ─────────────────────────────────────────────

def _event(db, ticker, when, ratio, before, after):
    when = pd.Timestamp(when)
    db.upsert(db.splits, [{'ticker': ticker, 'date': when.date(), 'ratio': ratio}])
    db.upsert(db.sec_facts, [
        _fact(ticker, ticker, 'shares_outstanding', when - pd.Timedelta(days=40), before),
        _fact(ticker, ticker, 'shares_outstanding', when + pd.Timedelta(days=40), after)])


def _split_checks():
    return {f.check: f for f in V.check_split_events()}


def test_a_split_the_filings_confirm_passes(fresh_db):
    _event(fresh_db, 'REAL', '2024-06-10', 10.0, 100e6, 1_000e6)
    _event(fresh_db, 'SPUN', '2024-06-10', 6.665, 667e6, 667e6)
    found = _split_checks()
    assert 'split misread' not in found
    assert found['split events confirmed'].count == 2


def test_a_split_whose_count_never_moved_is_an_error(fresh_db):
    """A spin-off recorded with a clean ratio would multiply a count that never moved."""
    _event(fresh_db, 'FAKE', '2024-06-10', 2.0, 500e6, 501e6)
    err = _split_checks()['split misread']
    assert err.severity == 'error'
    assert [t for t, _ in err.examples] == ['FAKE']


def test_a_split_read_as_a_spinoff_is_an_error(fresh_db):
    _event(fresh_db, 'ODD', '2024-06-10', 1.533, 400e6, 613e6)
    assert [t for t, _ in _split_checks()['split misread'].examples] == ['ODD']


def test_a_reverse_split_folded_into_a_spinoff_is_understood(fresh_db):
    """Honeywell: 1-for-2 and a spin-off of about half the company, as 0.9535."""
    _event(fresh_db, 'HON', '2026-06-29', 0.9535, 633.7e6, 316.9e6)
    found = _split_checks()
    assert 'split misread' not in found and 'split unconfirmed' not in found


# ─────────────────────────────────────────────
# TWO COMPANIES UNDER ONE TICKER
# ─────────────────────────────────────────────

def _registrant(db, ticker, cik):
    db.upsert(db.securities, [{'ticker': ticker, 'cik': cik, 'name': ticker}])


def test_a_second_company_reporting_alongside_is_an_error(fresh_db):
    """Physicians Realty filed as DOC for a decade beside Healthpeak."""
    _registrant(fresh_db, 'DOC', 'HEALTHPEAK')
    fresh_db.upsert(fresh_db.sec_facts, [
        _fact('DOC', 'HEALTHPEAK', 'shares_outstanding', '2010-02-01', 467e6),
        _fact('DOC', 'HEALTHPEAK', 'shares_outstanding', '2026-11-03', 700e6),
        _fact('DOC', 'PHYSICIANS', 'shares_outstanding', '2013-02-01', 135e6),
        _fact('DOC', 'PHYSICIANS', 'shares_outstanding', '2024-02-22', 240e6)])
    [err] = V.check_ticker_lineage()
    assert err.severity == 'error' and err.examples[0][0] == 'DOC'


def test_a_predecessor_that_stopped_reporting_is_not(fresh_db):
    """Bunge's old CIK filed until October 2023 and the new one from November."""
    _registrant(fresh_db, 'BG', 'NEW')
    fresh_db.upsert(fresh_db.sec_facts, [
        _fact('BG', 'OLD', 'shares_outstanding', '2010-02-01', 150e6),
        _fact('BG', 'OLD', 'shares_outstanding', '2023-10-26', 150e6),
        _fact('BG', 'NEW', 'shares_outstanding', '2023-11-30', 150e6),
        _fact('BG', 'NEW', 'shares_outstanding', '2026-10-29', 140e6)])
    assert V.check_ticker_lineage() == []


def test_lineage_excludes_a_company_that_kept_reporting(monkeypatch):
    from data import sec
    spans = {'HEALTHPEAK': ('2014-08-05', '2026-11-03'),
             'PHYSICIANS': ('2013-03-01', '2024-02-22'),
             'XOM_NEW': ('2026-08-03', '2026-11-02'),
             'XOM_OLD': ('2020-02-26', '2026-08-03')}
    monkeypatch.setattr(sec, '_report_span', lambda c: tuple(
        pd.Timestamp(d) for d in spans[c]))
    assert not sec._is_predecessor('PHYSICIANS', 'HEALTHPEAK', 'DOC')
    assert sec._is_predecessor('XOM_OLD', 'XOM_NEW', 'XOM')


# ─────────────────────────────────────────────
# ONE HOLDING, TWO TICKERS
# ─────────────────────────────────────────────

def _members(db, rows, as_of='2026-05-28'):
    db.upsert(db.index_members, [{
        'index_symbol': 'SPY', 'ticker': t, 'as_of': pd.Timestamp(as_of).date(),
        'source': 'nport', 'confidence': 1.0, 'weight': w} for t, w in rows])


def test_one_holding_under_two_tickers_is_an_error(fresh_db):
    _members(fresh_db, [('BF-A', 0.008158059537), ('BF-B', 0.008158059537),
                        ('TGT', 0.09), ('AAPL', 6.7)])
    [err] = V.check_index_duplicates()
    assert err.examples[0][0] == 'SPY BF-A+BF-B'


def test_distinct_holdings_are_not_duplicates(fresh_db):
    _members(fresh_db, [('GOOGL', 5.84), ('TGT', 0.09), ('AAPL', 6.7)])
    assert V.check_index_duplicates() == []


def test_reingest_keeps_the_stored_ticker_for_a_renamed_holding(fresh_db):
    """Equity Residential was EQR when stored and maps to VMRK today."""
    from data import members as M
    _members(fresh_db, [('EQR', 0.0257), ('TGT', 0.09)])
    fresh = pd.DataFrame({
        'index_symbol': 'SPY', 'as_of': pd.Timestamp('2026-05-28').date(),
        'ticker': ['VMRK', 'TGT', 'NEWCO'], 'weight': [0.0257, 0.09, 0.4]})
    kept = M._without_stored_duplicates('SPY', fresh)
    assert sorted(kept['ticker']) == ['NEWCO', 'TGT']


# ─────────────────────────────────────────────
# NAME MATCHING: RENAMES AND DUAL CLASSES
# ─────────────────────────────────────────────

def _exchange_file(monkeypatch, rows):
    from data import members as M
    payload = {'fields': ['cik', 'name', 'ticker', 'exchange'], 'data': rows}
    monkeypatch.setattr(M.http, 'fetch_json', lambda *a, **k: payload)
    return M


def test_a_fund_still_using_the_old_name_matches(fresh_db, monkeypatch):
    """SPY's filing said Franklin Resources after it became Franklin Templeton."""
    M = _exchange_file(monkeypatch, [[38777, 'FRANKLIN TEMPLETON INC', 'BEN', 'NYSE'],
                                     [27419, 'TARGET CORP', 'TGT', 'NYSE']])
    fresh_db.upsert(fresh_db.securities, [
        {'ticker': 'BEN', 'cik': '38777', 'former_names': 'FRANKLIN RESOURCES INC'},
        {'ticker': 'TGT', 'cik': '27419', 'former_names': 'Franklin Templeton Inc'},
        {'ticker': 'GONE', 'cik': '1', 'former_names': 'Old Shell Co'}])
    name_map = M._cusip_to_ticker_map()
    assert name_map[M._normalize_company('Franklin Resources Inc')] == 'BEN'
    assert name_map[M._normalize_company('Franklin Templeton')] == 'BEN', \
        'a former name never overrides a current one'
    assert M._normalize_company('Old Shell Co') not in name_map, 'not listed'


def test_a_former_name_does_not_take_a_current_companys_key(fresh_db, monkeypatch):
    """Citigroup was once Travelers Group: SPY's Travelers line was stored as C."""
    M = _exchange_file(monkeypatch, [[831001, 'CITIGROUP INC', 'C', 'NYSE'],
                                     [86312, 'TRAVELERS COMPANIES, INC.', 'TRV', 'NYSE']])
    fresh_db.upsert(fresh_db.securities, [
        {'ticker': 'C', 'cik': '831001', 'former_names': 'TRAVELERS GROUP INC'}])
    name_map = M._cusip_to_ticker_map()
    assert name_map[M._normalize_company('Travelers Cos Inc/The')] == 'TRV'
    assert name_map[M._normalize_company('Citigroup Inc')] == 'C'


def _snapshot(db, index, as_of, tickers, source):
    db.upsert(db.index_members, [{
        'index_symbol': index, 'ticker': t, 'as_of': pd.Timestamp(as_of).date(),
        'source': source, 'confidence': 1.0 if source == 'nport' else 0.9,
        'weight': None} for t in tickers])


def test_membership_comes_from_the_revisions_not_a_newer_filing(fresh_db):
    """SPY's 2026-11-25 filing (holdings at 09-30) replaced the 11-05 list."""
    from data import members as M
    _snapshot(fresh_db, 'SPY', '2026-11-05', ['AAPL', 'MCD', 'VYLR'], 'wiki_revision')
    _snapshot(fresh_db, 'SPY', '2026-11-25', ['AAPL', 'CTVA'], 'nport')
    assert M.members_asof('SPY', '2026-12-08') == ['AAPL', 'MCD', 'VYLR']
    assert M.members_asof('SPY', '2026-12-08', source='nport') == ['AAPL', 'CTVA']


def test_audit_flags_an_index_that_resolves_short(fresh_db):
    """From 2026-12-05 the S&P 500 resolved to 479 names."""
    _snapshot(fresh_db, 'SPY', '2026-11-05', [f'T{i:03d}' for i in range(479)],
              'wiki_revision')
    _snapshot(fresh_db, 'DIA', '2026-08-10', [f'D{i:02d}' for i in range(30)],
              'wiki_revision')
    [f] = V.check_index_resolution(date(2026, 12, 8))
    assert f.check == 'index resolves to the wrong size'
    assert f.examples == [('SPY', '479 names, expected 495–510')]


def test_audit_flags_a_filing_whose_names_do_not_match(fresh_db):
    fresh_db.upsert(fresh_db.index_members, [{
        'index_symbol': 'SPY', 'ticker': t, 'as_of': date(2026, 11, 25),
        'source': 'nport', 'confidence': 1.0, 'weight': w}
        for t, w in [('AAPL', 60.0), ('MSFT', 38.0)]])
    found = {f.check: f for f in V.check_index_resolution(date(2026, 12, 8))}
    assert found['filed holdings unmatched'].examples[0][0] == 'SPY'


def test_an_index_with_only_filings_is_still_resolved(fresh_db):
    from data import members as M
    _snapshot(fresh_db, 'QQQ', '2026-08-28', ['AAPL', 'MSFT'], 'nport')
    assert M.members_asof('QQQ', '2026-12-08') == ['AAPL', 'MSFT']


_NPORT = """<edgarSubmission xmlns="http://www.sec.gov/edgar/nport"><formData>
<invstOrSecs>
<invstOrSec><name>Alphabet Inc</name><assetCat>EC</assetCat><pctVal>2.59</pctVal></invstOrSec>
<invstOrSec><name>Alphabet Inc</name><assetCat>EC</assetCat><pctVal>3.25</pctVal></invstOrSec>
<invstOrSec><name>Target Corp</name><assetCat>EC</assetCat><pctVal>0.09</pctVal></invstOrSec>
</invstOrSecs></formData></edgarSubmission>""".encode()


def test_dual_class_lines_become_one_company_at_its_total_weight(fresh_db, monkeypatch):
    """Both Alphabet lines map to GOOGL; they used to overwrite each other."""
    import config
    from data import members as M
    subs = {'filings': {'recent': {'form': ['NPORT-P'], 'accessionNumber': ['0001-26-1'],
                                   'filingDate': ['2026-08-28'], 'reportDate': ['2026-06-30']}}}
    exchange = {'fields': ['cik', 'name', 'ticker', 'exchange'],
                'data': [[1652044, 'Alphabet Inc.', 'GOOGL', 'Nasdaq'],
                         [1652044, 'Alphabet Inc.', 'GOOG', 'Nasdaq'],
                         [27419, 'TARGET CORP', 'TGT', 'NYSE']]}
    monkeypatch.setattr(M.http, 'fetch_json',
                        lambda url, **k: exchange if 'exchange' in url else subs)
    monkeypatch.setattr(M.http, 'fetch', lambda *a, **k: _NPORT)
    monkeypatch.setitem(config.INDEX_ETF_CIK, 'TEST', '0000000001')
    out = M.nport_holdings('TEST').set_index('ticker')['weight']
    assert out.to_dict() == pytest.approx({'GOOGL': 5.84, 'TGT': 0.09})


# ─────────────────────────────────────────────
# SHELL SHARE COUNTS
# ─────────────────────────────────────────────

def _facts(rows):
    return pd.DataFrame([_fact('X', '1', c, f, v) for c, f, v in rows]).assign(
        period_start=lambda d: pd.to_datetime(d['period_start']),
        period_end=lambda d: pd.to_datetime(d['period_end']),
        filed=lambda d: pd.to_datetime(d['filed']))


def test_a_shell_cover_page_does_not_price_the_company():
    """Fox reported 1 share before its spin-off; its averages said 621M."""
    from quant import fundamentals as F
    facts = _facts([('shares_outstanding', '2019-03-18', 1.0),
                    ('shares_diluted', '2019-05-10', 621e6)])
    assert F.share_count(facts, {}, as_of=date(2019, 11, 18),
                         crosscheck=False) == pytest.approx(621e6)


def test_only_shell_counts_on_file_means_no_count():
    """Viatris: cover page and averages were all the pre-merger 100 shares."""
    from quant import fundamentals as F
    facts = _facts([('shares_outstanding', '2020-11-10', 100.0),
                    ('shares_basic', '2020-05-12', 100.0)])
    assert np.isnan(F.share_count(facts, {}, as_of=date(2021, 2, 26),
                                  crosscheck=False))


def test_a_newer_average_supersedes_a_contradicted_cover_page():
    from quant import fundamentals as F
    facts = _facts([('shares_outstanding', '2025-02-01', 50e6),
                    ('shares_diluted', '2025-05-01', 400e6)])
    assert F.share_count(facts, {}, as_of=date(2025, 6, 1),
                         crosscheck=False) == pytest.approx(400e6)


def test_an_agreeing_cover_page_is_still_preferred():
    from quant import fundamentals as F
    facts = _facts([('shares_outstanding', '2025-02-01', 390e6),
                    ('shares_diluted', '2025-05-01', 400e6)])
    assert F.share_count(facts, {}, as_of=date(2025, 6, 1),
                         crosscheck=False) == pytest.approx(390e6)


# ─────────────────────────────────────────────
# INDEX WEIGHTS AT EVERY SNAPSHOT
# ─────────────────────────────────────────────

def test_the_weight_audit_dates_a_historical_mismatch(fresh_db, monkeypatch):
    from quant import factors as FA
    rng = np.random.default_rng(1)
    rows = [(f'N{i}', w) for i, w in enumerate(rng.uniform(0.05, 3.0, 25))]
    _members(fresh_db, rows + [('FOXA', 0.03)], as_of='2019-11-18')
    caps = {t: w * 6.5e11 for t, w in rows} | {'FOXA': 35.0}
    monkeypatch.setattr(FA, 'fundamental_factors', lambda names, d: pd.DataFrame(
        {'MARKET_CAP': caps}).loc[[n for n in names if n in caps]])
    [err] = V.check_index_weights_history('SPY')
    assert err.check == 'index member mismatch'
    assert err.examples[0][0] == 'FOXA' and '2019-11-18' in err.examples[0][1]


# ─────────────────────────────────────────────
# PRICE AND MACRO FRESHNESS (December 2026)
# ─────────────────────────────────────────────

def _priced(db, ticker, days, close=100.0):
    from data import yahoo
    rows = [{'ticker': ticker, 'date': d, 'open': close, 'high': close * 1.01,
             'low': close * 0.99, 'close': close, 'adj_close': close,
             'volume': 1e6} for d in days]
    db.upsert(db.prices, rows)


def _last_sessions(n):
    from core import market_calendar as MC
    out = [MC.last_completed_session()]
    while len(out) < n:
        out.append(MC.previous_trading_day(out[-1]))
    return sorted(out)


def test_a_name_that_stopped_trading_is_not_screened(fresh_db):
    """Bio-Techne's last bar was Dec 1; forward-filled, it was ranked on Dec 4."""
    from quant import engine as ENG
    days = _last_sessions(10)
    _priced(fresh_db, 'LIVE', days)
    _priced(fresh_db, 'LAGS', days[:-1])         # one session behind: kept
    _priced(fresh_db, 'GONE', days[:6])          # four sessions without a bar
    raw = pd.DataFrame({'x': [1.0, 2.0, 3.0, 4.0]},
                       index=['LIVE', 'LAGS', 'GONE', 'NONE'])
    kept, note = ENG._drop_unpriced(raw, days[-1])
    assert list(kept.index) == ['LIVE', 'LAGS', 'NONE']
    assert f'GONE (last {days[5]})' in note and 'NONE' not in note


def test_a_universe_wide_price_outage_is_flagged_not_dropped(fresh_db):
    from quant import engine as ENG
    days = _last_sessions(10)
    for t in ('A', 'B', 'C'):
        _priced(fresh_db, t, days[:5])
    _priced(fresh_db, 'D', days)
    raw = pd.DataFrame({'x': [1.0] * 4}, index=['A', 'B', 'C', 'D'])
    kept, note = ENG._drop_unpriced(raw, days[-1])
    assert len(kept) == 4 and 'ingest looks broken' in note


def test_the_backtest_path_drops_the_same_names():
    from quant import engine as ENG
    days = pd.to_datetime(_last_sessions(10))
    close = pd.DataFrame({'LIVE': [1.0] * 10, 'GONE': [1.0] * 6 + [np.nan] * 4},
                         index=days)
    raw = pd.DataFrame({'x': [1.0, 2.0]}, index=['LIVE', 'GONE'])
    kept, note = ENG._drop_unpriced(raw, days[-1].date(), (close,) * 4)
    assert list(kept.index) == ['LIVE'] and 'GONE' in note


def test_report_names_every_stale_index_etf_and_stock(fresh_db):
    """On Dec 3 SPY was current, so nothing said QQQ, DIA, IWM were a day old."""
    from reports import builder as B
    days = _last_sessions(5)
    for t in ('SPY', 'IWM', 'AAPL'):
        _priced(fresh_db, t, days)
    for t in ('QQQ', 'NVDA'):
        _priced(fresh_db, t, days[:-1])
    text = ' '.join(B.freshness_warnings(date.today(), days[-1]))
    assert 'Market snapshot not current for QQQ' in text
    assert '1 stock(s)' in text and 'NVDA' in text
    assert 'IWM' not in text and 'AAPL' not in text


def _left_the_index(db):
    """AAPL and NVDA are members (NVDA a session behind); AES and TTD left."""
    from quant import portfolio as PF
    days = _last_sessions(5)
    _members(db, [('AAPL', 0.5), ('NVDA', 0.5)], as_of=days[0])
    for t in ('SPY', 'QQQ', 'DIA', 'IWM', 'AAPL'):
        _priced(db, t, days)
    _priced(db, 'NVDA', days[:-1])
    _priced(db, 'AES', days[:-3])                 # acquired, no longer fetched
    _priced(db, 'TTD', days[:-2])                 # left the index, but still held
    PF.add_lot('TTD', 10, 15.0, opened=days[0])
    return days


def test_the_brief_ignores_names_that_left_the_index(fresh_db):
    """The 12-09 brief listed six former members as stocks with no close."""
    from reports import builder as B
    days = _left_the_index(fresh_db)
    text = ' '.join(B.freshness_warnings(date.today(), days[-1]))
    assert '2 stock(s)' in text and 'NVDA' in text and 'TTD' in text
    assert 'AES' not in text


def test_the_brief_checks_the_names_its_own_universe_covers(fresh_db):
    from reports import builder as B
    days = _left_the_index(fresh_db)
    names = B._report_names(None, date.today(), watchlist=['AES'], held=[])
    assert 'AES' in names and 'NVDA' in names
    text = ' '.join(B.freshness_warnings(date.today(), days[-1], names))
    assert 'AES' in text                          # watched, so its gap counts


def test_audit_ignores_names_that_left_the_index(fresh_db):
    _left_the_index(fresh_db)
    [stale] = [f for f in V.check_price_freshness()
               if f.check == 'prices behind the last session']
    assert sorted(t for t, _ in stale.examples) == ['NVDA', 'TTD']


def test_audit_flags_a_member_never_priced(fresh_db):
    days = _left_the_index(fresh_db)
    _members(fresh_db, [('AAPL', 0.4), ('NVDA', 0.4), ('RKT', 0.2)], as_of=days[1])
    [never] = [f for f in V.check_price_freshness()
               if f.check == 'followed names never priced']
    assert never.severity == 'error' and never.examples == [('RKT', 'no bars')]


def test_a_stale_index_row_is_labelled_in_the_snapshot():
    from reports import builder as B
    day = _last_sessions(2)[0]
    html = B._render_bench({'QQQ': {'label': 'Nasdaq 100 · QQQ', '1d': -0.02,
                                    '5d': None, '1m': None, 'date': day,
                                    'stale': True}})
    assert 'not current' in html and 'QQQ' in html


def test_audit_flags_prices_behind_the_last_session(fresh_db):
    days = _last_sessions(5)
    _priced(fresh_db, 'AAPL', days)
    _priced(fresh_db, 'NVDA', days[:-2])
    [f] = V.check_price_freshness()
    assert f.count == 1 and f.examples[0] == ('NVDA', str(days[-3]))


def _month(db, ticker, first_day_bar=None, volume=1e6, spread=2):
    """Daily bars for March 2021 (the 1st is a Monday) at 100 ± `spread`."""
    from core import market_calendar as MC
    days = [d for d in pd.date_range('2021-03-01', '2021-03-31').date
            if MC.is_trading_day(d)]
    rows = [{'ticker': ticker, 'date': d, 'open': 100.0,
             'high': 100.0 + i % (spread + 1), 'low': 100.0 - i % (spread + 1),
             'close': 100.0, 'adj_close': 100.0, 'volume': volume}
            for i, d in enumerate(days)]
    if first_day_bar:
        rows[0].update(first_day_bar)
    db.upsert(db.prices, rows)
    return rows


def test_audit_flags_a_monthly_bar_written_over_a_daily_one(fresh_db):
    rows = _month(fresh_db, 'MNTH')
    others = rows[1:]
    _month(fresh_db, 'MNTH', {'high': max(r['high'] for r in others) + 1,
                              'low': min(r['low'] for r in others) - 1,
                              'volume': sum(r['volume'] for r in others) * 1.05})
    found = {f.check: f for f in V.check_price_cadence()}
    assert found['monthly bar on the 1st'].examples == [('MNTH', '2021-03-01')]


def test_audit_ignores_a_real_event_that_falls_on_the_1st(fresh_db):
    """PANW's post-earnings gap of 2017-03-01 carried 8x normal volume — a real day."""
    _month(fresh_db, 'EVNT', {'high': 104.0, 'low': 97.0, 'volume': 8e6})
    # A dead listing the provider carries flat with no volume (HOT after the
    # Marriott deal) is its own month's high and low, trivially.
    _month(fresh_db, 'DEAD', volume=0.0, spread=0)
    assert 'monthly bar on the 1st' not in {f.check for f in V.check_price_cadence()}


def _member_series(db, ticker, closes, volume=1e6, start='2025-03-03'):
    """A SPY member across the whole series, one bar per session."""
    from core import market_calendar as MC
    days = [d for d in pd.date_range(start, periods=len(closes) * 2).date
            if MC.is_trading_day(d)][:len(closes)]
    db.upsert(db.index_members, [{
        'index_symbol': 'SPY', 'ticker': ticker, 'as_of': d, 'source': 'nport',
        'confidence': 1.0, 'weight': 0.001} for d in (days[0], days[-1])])
    db.upsert(db.prices, [{
        'ticker': ticker, 'date': d, 'open': c, 'high': c, 'low': c, 'close': c,
        'adj_close': c, 'volume': volume} for d, c in zip(days, closes)])
    return days


def test_audit_flags_a_split_left_unrestated(fresh_db):
    """AVB: a 2.793 split restated for the month before it and no further."""
    days = _member_series(fresh_db, 'AVB', [195.0] * 20 + [195 / 2.793] * 20)
    fresh_db.upsert(fresh_db.splits, [
        {'ticker': 'AVB', 'date': days[30], 'ratio': 2.793}])
    found = {f.check: f for f in V.check_price_basis()}
    assert found['split left unrestated'].examples[0][0] == 'AVB'
    assert str(days[20]) in found['split left unrestated'].examples[0][1]


def test_a_restated_split_and_a_real_crash_pass(fresh_db):
    days = _member_series(fresh_db, 'SPLT', [70.0] * 40)        # fully restated
    fresh_db.upsert(fresh_db.splits, [
        {'ticker': 'SPLT', 'date': days[30], 'ratio': 2.793}])
    # An earnings collapse that stays collapsed: no split, no reversal.
    _member_series(fresh_db, 'CRSH', [100.0] * 20 + [54.0] * 20)
    assert V.check_price_basis() == []


def test_audit_flags_a_one_bar_spike(fresh_db):
    _member_series(fresh_db, 'SPKE', [65.0] * 10 + [184.0] + [64.0] * 10)
    # FOSL 2020-06-08: +54% in a squeeze and most of it gone the next day.
    _member_series(fresh_db, 'FOSL', [5.25] * 10 + [8.10] + [5.03] * 10)
    found = {f.check: f for f in V.check_price_basis()}
    assert [e[0] for e in found['one-bar price spike'].examples] == ['SPKE']


def test_audit_flags_a_member_priced_by_another_security(fresh_db):
    """PARA: Yahoo's symbol now quotes a $100,000 instrument trading 5 a day."""
    _member_series(fresh_db, 'PARA', [98_000.0] * 30, volume=5)
    _member_series(fresh_db, 'AAPL', [190.0] * 30)
    [f] = V.check_member_prices()
    assert [e[0] for e in f.examples] == ['PARA']


def test_audit_flags_a_macro_series_that_stopped(fresh_db):
    from datetime import timedelta
    fresh_db.upsert(fresh_db.macro, [
        {'series_id': 'DGS10', 'date': date.today() - timedelta(days=20), 'value': 5.0},
        {'series_id': 'VIXCLS', 'date': date.today() - timedelta(days=1), 'value': 20.0}])
    [f] = V.check_macro_freshness()
    assert f.count == 1 and f.examples[0][0] == 'DGS10'


def test_ingest_reports_tickers_the_fetch_did_not_bring_current(fresh_db, monkeypatch):
    from data import sync as SY
    from data import yahoo
    days = _last_sessions(3)
    monkeypatch.setattr(yahoo, 'update_prices', lambda ts: (
        _priced(fresh_db, 'AAPL', days), _priced(fresh_db, 'NVDA', days[:-1]), 0)[-1])
    said = []
    res = SY._sync_one('prices', ['AAPL', 'NVDA'], index=None, force=True,
                       emit=said.append)
    assert res.failed_keys == ['NVDA']
    assert 'NVDA' in res.detail and any('⚠️ prices' in s for s in said)


def test_lineage_asks_edgar_for_a_count_it_accepts(monkeypatch):
    """EDGAR began rejecting count=1 with HTTP 400 — every lookup failed."""
    from data import sec
    seen = {}
    monkeypatch.setattr(sec, 'cik_for', lambda t: None)
    monkeypatch.setattr(sec.http, 'fetch_text',
                        lambda url, params=None, **kw: seen.update(params) or '')
    sec._lineage_cache.pop('ZZZZ', None)
    sec.cik_lineage('ZZZZ')
    assert seen['count'] in {str(n) for n in (10, 20, 30, 40, 50, 60, 70, 80,
                                              90, 100, 500)}


# ─────────────────────────────────────────────
# PROVIDER PROFILES AND THE ENVIRONMENT
# ─────────────────────────────────────────────

def _profiles(db, day, tickers, pe=20.0):
    db.upsert(db.profile_snapshots, [{
        'ticker': t, 'snapshot_date': pd.Timestamp(day).date(),
        'market_cap': 1e10, 'trailing_pe': pe, 'forward_pe': pe,
        'beta': None if pe is None else 1.0} for t in tickers])


def test_audit_flags_profiles_that_stopped(fresh_db):
    """After 2026-11-06 only market-cap fills landed, with every field blank."""
    names = [f'T{i:02d}' for i in range(40)]
    _snapshot(fresh_db, 'SPY', '2026-08-01', names, 'wiki_revision')
    _profiles(fresh_db, '2026-11-06', names)
    for day in ('2026-12-03', '2026-12-07'):            # market-cap fills only
        _profiles(fresh_db, day, names[:30], pe=None)
    [f] = V.check_profile_freshness('SPY', date(2026, 12, 8))
    assert f.check == 'provider profiles stopped'
    assert f.examples == [('SPY', 'last covering snapshot 2026-11-06')]


def test_a_recent_partial_snapshot_still_counts(fresh_db):
    names = [f'T{i:02d}' for i in range(40)]
    _snapshot(fresh_db, 'SPY', '2026-08-01', names, 'wiki_revision')
    _profiles(fresh_db, '2026-11-30', names[:25])
    assert V.check_profile_freshness('SPY', date(2026, 12, 8)) == []


def test_audit_flags_a_package_older_than_required(tmp_path):
    from importlib import metadata
    req = tmp_path / 'requirements.txt'
    pandas_now = metadata.version('pandas')
    req.write_text('# providers\n'
                   f'pandas>={pandas_now}      # met\n'
                   'pandas>=999.0\n'
                   'surely-not-a-real-package>=1.0\n'
                   '# anthropic>=0.40.0  commented out: optional\n')
    [f] = V.check_dependencies(req)
    assert f.examples == [('pandas', f'{pandas_now} installed, needs >=999.0'),
                          ('surely-not-a-real-package', 'not installed')]
