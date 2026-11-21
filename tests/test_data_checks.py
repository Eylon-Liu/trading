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
