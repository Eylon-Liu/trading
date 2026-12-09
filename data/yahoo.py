"""
Yahoo Finance provider — prices and profile snapshots.

Prices go through the chart API directly rather than yfinance. During probing,
`yfinance.download` failed with YFRateLimitError while a direct call to
`query1.finance.yahoo.com/v8/finance/chart` returned 251 clean bars in the
same second, so the direct endpoint is primary and yfinance is the fallback.

Everything is written to SQLite and refreshed incrementally: a second run over
the same tickers issues no network calls at all.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

import config
from core import db, http
from core import market_calendar as MC

log = logging.getLogger(__name__)

CHART_URL = 'https://query1.finance.yahoo.com/v8/finance/chart/{ticker}'


# ─────────────────────────────────────────────
# PRICES
# ─────────────────────────────────────────────

def _parse_splits(payload: dict, ticker: str) -> list[dict]:
    """
    Split events from a chart response.

    The chart call already asks for `events=div,split`; the result was being
    discarded. Without it a share count filed before a split is multiplied by a
    price quoted after one, which is how a company that split 10-for-1 came to
    show a tenth of its real market cap at every earlier date.
    """
    try:
        events = payload['chart']['result'][0].get('events') or {}
    except (KeyError, IndexError, TypeError):
        return []

    out = []
    for ev in (events.get('splits') or {}).values():
        try:
            num = float(ev['numerator'])
            den = float(ev['denominator'])
            when = pd.to_datetime(int(ev['date']), unit='s', utc=True)
        except (KeyError, TypeError, ValueError):
            continue
        if den <= 0 or num <= 0:
            continue
        out.append({'ticker': ticker, 'date': when.tz_convert(None).date(),
                    'ratio': num / den})
    return out


def update_splits(tickers: list[str], period: str = '10y') -> int:
    """Fetch and store split history. Returns rows written."""
    tickers = sorted({t for t in tickers if t})
    if not tickers:
        return 0

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
        futures = {
            pool.submit(http.fetch_json, CHART_URL.format(ticker=t),
                        category='prices',
                        params={'range': period, 'interval': '1d',
                                'events': 'div,split'}): t
            for t in tickers
        }
        for fut in as_completed(futures):
            t = futures[fut]
            try:
                payload = fut.result()
            except Exception as exc:              # noqa: BLE001
                log.debug('split fetch failed for %s: %s', t, exc)
                continue
            if payload:
                rows.extend(_parse_splits(payload, t))

    if not rows:
        return 0
    written = db.upsert(db.splits, rows)
    log.info('splits: %d events across %d tickers',
             written, len({r['ticker'] for r in rows}))
    return written


def split_factors(tickers: list[str], as_of: date | str | None = None
                  ) -> pd.DataFrame:
    """
    Cumulative split ratio applying *after* each date, per ticker.

    Returns the raw event rows; callers scale a share count filed on date D by
    the product of every ratio dated after D, which restates it onto the same
    basis the price series already uses.
    """
    if not tickers:
        return pd.DataFrame(columns=['ticker', 'date', 'ratio'])
    ph = ','.join(f':t{i}' for i in range(len(tickers)))
    params: dict = {f't{i}': t for i, t in enumerate(tickers)}
    clause = ''
    if as_of is not None:
        params['d'] = str(pd.to_datetime(as_of).date())
        clause = 'AND date <= :d'
    return db.read_sql(
        f'SELECT ticker, date, ratio FROM splits '
        f'WHERE ticker IN ({ph}) {clause} ORDER BY ticker, date',
        params, parse_dates=['date'])


def _parse_chart(payload: dict, ticker: str) -> pd.DataFrame:
    """Turn a chart-API response into an OHLCV frame."""
    try:
        result = payload['chart']['result'][0]
    except (KeyError, IndexError, TypeError):
        return pd.DataFrame()

    stamps = result.get('timestamp') or []
    if not stamps:
        return pd.DataFrame()
    granularity = (result.get('meta') or {}).get('dataGranularity')
    if granularity and granularity != '1d':
        # range=max is answered with monthly bars even when interval=1d is
        # asked for. Stored as daily they put a month's range and volume on
        # the 1st — 110,000 such rows had to be removed in December 2026.
        log.warning('%s: chart returned %s bars, not daily — discarded',
                    ticker, granularity)
        return pd.DataFrame()

    quote = (result.get('indicators', {}).get('quote') or [{}])[0]
    adj = (result.get('indicators', {}).get('adjclose') or [{}])
    adj_close = adj[0].get('adjclose') if adj else None

    df = pd.DataFrame({
        'date': pd.to_datetime(stamps, unit='s', utc=True).tz_convert(None).normalize(),
        'open': quote.get('open'),
        'high': quote.get('high'),
        'low': quote.get('low'),
        'close': quote.get('close'),
        'volume': quote.get('volume'),
    })
    df['adj_close'] = adj_close if adj_close is not None else df['close']
    df['ticker'] = ticker

    df = df.dropna(subset=['close']).drop_duplicates(subset=['date'], keep='last')
    df = df.sort_values('date').reset_index(drop=True)
    return _drop_unfinished_bar(df, result.get('meta') or {})


def _drop_unfinished_bar(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    """
    Remove the trailing bar when the payload says its session was still live.

    During market hours the chart API returns today's bar with the latest
    trade as its close. Stored under the same (ticker, date) key as a final
    bar, it was never replaced: the next check found a bar for that date and
    called the ticker current, so an intraday print became the permanent
    close. `regularMarketTime` is the time of the last trade the payload
    reflects; a bar is final only once that reaches the session's close.
    """
    if df.empty:
        return df
    stamp = meta.get('regularMarketTime')
    if not stamp:
        return df
    try:
        traded = pd.Timestamp(int(stamp), unit='s', tz='UTC')
    except (TypeError, ValueError):
        return df
    last_day = df['date'].iloc[-1].date()
    if not MC.is_trading_day(last_day):
        return df
    if traded < _session_end(meta, last_day) - pd.Timedelta(minutes=1):
        return df.iloc[:-1]
    return df


def _session_end(meta: dict, day: date) -> pd.Timestamp:
    """
    When `day`'s regular session ends for this instrument, in UTC.

    Not every symbol keeps stock hours: ^TNX stops at 15:00 New York time, so
    measured against the 16:00 equity close its finished bar looked live and
    was dropped every day, leaving the 10-year yield a session behind.
    """
    regular = (meta.get('currentTradingPeriod') or {}).get('regular') or {}
    try:
        end = pd.Timestamp(int(regular['end']), unit='s', tz='UTC')
    except (KeyError, TypeError, ValueError):
        end = None
    if end is not None and end.tz_convert(MC.ET).date() == day:
        return end
    return pd.Timestamp(MC.session_close(day)).tz_convert('UTC')


def _chart(ticker: str, params: dict, ttl: int | None) -> pd.DataFrame:
    payload = http.fetch_json(CHART_URL.format(ticker=ticker), category='prices',
                              params=params, ttl=ttl)
    return _parse_chart(payload, ticker) if payload else pd.DataFrame()


def _forget(ticker: str, params: dict) -> None:
    """Drop a cached chart answer known to be incomplete, so the next run
    asks Yahoo again instead of re-reading it until the cache expires."""
    http.invalidate(CHART_URL.format(ticker=ticker), params, category='prices')


def _reaches(df: pd.DataFrame, target: date) -> bool:
    return not df.empty and df['date'].iloc[-1].date() >= target


def _daily_params(period: str, start: date | None) -> dict:
    """
    Chart query for daily bars.

    `range=max` comes back monthly whatever interval is requested, so a full
    history is asked for by start date, which Yahoo serves daily.
    """
    base = {'interval': '1d', 'events': 'div,split'}
    if start is None and period != 'max':
        return {'range': period, **base}
    first = 0 if start is None else int(pd.Timestamp(start - timedelta(days=7)).timestamp())
    tomorrow = pd.Timestamp(_today_et() + timedelta(days=1)).timestamp()
    return {'period1': first, 'period2': int(tomorrow), **base}


def _fetch_chart(ticker: str, period: str = '10y',
                 ttl: int | None = None,
                 target: date | None = None,
                 start: date | None = None) -> pd.DataFrame:
    """
    Primary path: the chart endpoint, with a yfinance fallback.

    `start` asks for every daily bar from that date on (`period` then only
    names the yfinance fallback's range).

    With `target`, the result should include that session's bar. Some hours
    after the close Yahoo blanks the newest bar of every multi-day range (the
    timestamp stays, OHLC turns null) while the one-day range still carries
    it complete — on 2026-12-04 NVDA, GS, HD and QCOM sat two sessions behind
    because of it. So a missing target is first taken from the one-day range,
    then from yfinance; when neither has it, the valid bars that did arrive
    are still returned rather than discarded. Either chart answer that lacks
    the target is dropped from the cache. Gaps that remain are filled from
    Massive in update_prices.
    """
    params = _daily_params(period, start)
    df = _chart(ticker, params, ttl)
    if target is None:
        return df if not df.empty else _yfinance_history(ticker, period)
    if _reaches(df, target):
        return df
    _forget(ticker, params)

    one_day = {'range': '1d', 'interval': '1d'}
    last = _chart(ticker, one_day, ttl)
    last = last[last['date'].dt.date == target] if not last.empty else last
    if last.empty:
        _forget(ticker, one_day)
    if not last.empty:
        df = (pd.concat([df, last], ignore_index=True)
              .drop_duplicates(subset=['date'], keep='last')
              .sort_values('date').reset_index(drop=True))
        if _reaches(df, target):
            return df

    log.debug('chart API for %s has no %s bar, trying yfinance', ticker, target)
    alt = _yfinance_history(ticker, period)
    if not alt.empty and (df.empty or alt['date'].iloc[-1] > df['date'].iloc[-1]):
        return alt
    return df


def _yfinance_history(ticker: str, period: str) -> pd.DataFrame:
    """
    Fallback daily history, held to the chart path's rules.

    It used to skip them. For a delisted name Yahoo keeps serving one bar
    rebuilt from the stale quote and stamped with the current morning's
    time: the chart path drops it as unfinished, yfinance passed it through,
    and AES — acquired, last session 2026-12-01 — was "priced" on Dec 3 and
    Dec 4 and stayed in the screens.
    """
    try:
        import yfinance as yf
        tk = yf.Ticker(ticker)
        hist = tk.history(period=period, auto_adjust=False)
        if hist is None or hist.empty:
            return pd.DataFrame()
        meta = getattr(tk, 'history_metadata', None) or {}
        hist = hist.reset_index()
        out = pd.DataFrame({
            'ticker': ticker,
            'date': pd.to_datetime(hist['Date']).dt.tz_localize(None).dt.normalize(),
            'open': hist.get('Open'), 'high': hist.get('High'),
            'low': hist.get('Low'), 'close': hist.get('Close'),
            'adj_close': hist.get('Adj Close', hist.get('Close')),
            'volume': hist.get('Volume'),
        })
        out = out.dropna(subset=['close']).sort_values('date').reset_index(drop=True)
    except Exception as exc:                      # noqa: BLE001 - provider is flaky by nature
        log.debug('yfinance fallback failed for %s: %s', ticker, exc)
        return pd.DataFrame()
    if len(out) > 3 and out['date'].diff().dt.days.median() > 5:
        log.warning('%s: yfinance returned bars %s days apart, not daily — discarded',
                    ticker, out['date'].diff().dt.days.median())
        return pd.DataFrame()
    return _drop_unfinished_bar(out, meta)


def _existing_ranges(tickers: list[str]) -> dict[str, tuple[date, date]]:
    """Oldest and newest stored bar per ticker, in one query."""
    if not tickers:
        return {}
    ph = ','.join(f':t{i}' for i in range(len(tickers)))
    df = db.read_sql(
        f'SELECT ticker, MIN(date) AS lo, MAX(date) AS hi FROM prices '
        f'WHERE ticker IN ({ph}) GROUP BY ticker',
        {f't{i}': t for i, t in enumerate(tickers)})
    out = {}
    for _i, r in df.iterrows():
        if pd.isna(r['hi']):
            continue
        out[r['ticker']] = (pd.to_datetime(r['lo']).date(),
                            pd.to_datetime(r['hi']).date())
    return out


# Yahoo range buckets, each paired with a calendar-day span comfortably
# shorter than what the range returns. The margin guarantees the response
# reaches back past the newest stored bar, so every incremental fetch
# overlaps at least one bar already in the store — which is what lets a
# split or dividend re-basing be detected at all.
_RANGES = ((3, '5d'), (25, '1mo'), (80, '3mo'), (170, '6mo'),
           (350, '1y'), (720, '2y'), (1800, '5y'), (3600, '10y'))


def _today_et() -> date:
    return datetime.now(MC.ET).date()


def _relisted(df: pd.DataFrame, last_stored: date) -> bool:
    """
    The provider's history starts long after the stored one ends.

    Every fetch is sized to reach back past the newest stored bar (see
    `_RANGES`), and a halted stock still has its pre-halt bars. A response
    that begins weeks after the stored history means the symbol now names a
    different listing: CSRA, bought out in April 2018, had a 2026 bar of an
    unrelated $25 security appended to it.
    """
    first = df['date'].iloc[0].date()
    return (first - last_stored).days > RELIST_GAP_DAYS


RELIST_GAP_DAYS = 30


def _ends_before(df: pd.DataFrame, last_stored: date) -> bool:
    """
    The provider's newest bar is older than the newest stored one.

    The provider has dropped the listing: what it still serves is a bar
    rebuilt from a stale quote. AVB, gone after 2026-08-24, came back as a
    single 2026-08-14 bar on the pre-split basis, 180% above its neighbours.
    """
    return df['date'].iloc[-1].date() < last_stored


def _period_for(last: date | None, full_period: str,
                target: date | None = None) -> str | None:
    """
    Smallest range that closes the gap to `target`, or None when current.

    `target` is the last *completed* session. The previous version compared
    against the calendar date and skipped any gap of one day, which meant an
    evening run never fetched that day's close: on Tuesday at 18:30 the newest
    bar was Monday's, the gap was one day, and Tuesday's bar was not requested
    until Wednesday — so every evening screen ran on the previous close.
    """
    if last is None:
        return full_period
    target = target or MC.last_completed_session()
    if last >= target:
        return None
    gap = (_today_et() - last).days
    for days, period in _RANGES:
        if gap <= days:
            return period
    return full_period


# Tolerances for deciding the provider has re-based its history. A split
# moves every earlier close by the split ratio; a dividend moves every earlier
# adj_close by (1 - D/P), as little as a few hundredths of a percent.
_CLOSE_TOL = 0.005
_ADJ_TOL = 2e-4


def _basis_changed(fresh: pd.DataFrame, stored: pd.DataFrame) -> bool:
    """
    True when bars present in both frames disagree beyond rounding.

    Yahoo restates the *whole* history after a split (close) or dividend
    (adj_close). Upserting only the new bars left everything older on the
    previous basis: a 10-for-1 split read as a 90% one-day crash in every
    momentum and volatility factor, and each dividend since the first ingest
    was silently dropped from total return.
    """
    if fresh.empty or stored.empty:
        return False
    a = fresh[['date', 'close', 'adj_close']].copy()
    b = stored[['date', 'close', 'adj_close']].copy()
    a['date'] = pd.to_datetime(a['date']).dt.normalize()
    b['date'] = pd.to_datetime(b['date']).dt.normalize()
    both = a.merge(b, on='date', suffixes=('_new', '_old')).dropna(
        subset=['close_new', 'close_old'])
    if both.empty:
        return False

    def rel(new, old):
        old = old.astype(float).replace(0, np.nan)
        return ((new.astype(float) / old) - 1).abs()

    if (rel(both['close_new'], both['close_old']) > _CLOSE_TOL).any():
        return True
    adj = both.dropna(subset=['adj_close_new', 'adj_close_old'])
    return bool((rel(adj['adj_close_new'], adj['adj_close_old']) > _ADJ_TOL).any())


def _stored_bars(ticker: str, start: date) -> pd.DataFrame:
    return db.read_sql(
        'SELECT date, close, adj_close FROM prices '
        'WHERE ticker = :t AND date >= :s ORDER BY date',
        {'t': ticker, 's': str(start)}, parse_dates=['date'])


def _to_rows(df: pd.DataFrame, ticker: str) -> list[dict]:
    rows = [{
        'ticker': r['ticker'], 'date': r['date'].date(),
        'open': _f(r['open']), 'high': _f(r['high']), 'low': _f(r['low']),
        'close': _f(r['close']), 'adj_close': _f(r['adj_close']),
        'volume': _f(r['volume']),
    } for _i, r in df.iterrows()]
    return _validate_bars(rows, ticker)


def _cache_ttl(target: date) -> int:
    """
    Seconds a cached chart payload stays usable: only if written after the
    target session's bar was final. An entry cached at 14:00 would otherwise
    be served at 17:00 and its intraday bar stored as the close.
    """
    published = MC.session_published(target)
    age = (datetime.now(MC.ET) - published).total_seconds()
    return max(60, int(age))


def update_prices(tickers: list[str], period: str = '10y',
                  force: bool = False) -> int:
    """
    Fetch and store daily bars, skipping tickers already current.

    Three rules keep the store consistent:

      * only *completed* sessions are written — a bar for a session still
        trading is dropped, never stored as if final;
      * every incremental fetch overlaps stored bars, and if the provider
        has re-based them (split, dividend, correction) the ticker's whole
        history is re-fetched so old and new bars share one basis;
      * when that re-fetch fails, the new bars are not written either:
        consistent-but-stale beats current-but-mixed.

    Returns the number of rows written.
    """
    tickers = sorted({t for t in tickers if t})
    reused = [t for t in tickers if t in config.REUSED_SYMBOLS]
    for t in reused:
        log.info('prices: %s not fetched — %s', t, config.REUSED_SYMBOLS[t])
    tickers = [t for t in tickers if t not in config.REUSED_SYMBOLS]
    if not tickers:
        return 0

    target = MC.last_completed_session()
    have = _existing_ranges(tickers)
    jobs: list[tuple[str, str]] = []
    for t in tickers:
        _lo, hi = have.get(t, (None, None))
        p = period if force else _period_for(hi, period, target)
        if p:
            jobs.append((t, p))

    skipped = len(tickers) - len(jobs)
    if skipped:
        log.info('prices: %d/%d tickers already current', skipped, len(tickers))
    if not jobs:
        return 0

    ttl = 0 if force else _cache_ttl(target)
    target_ts = pd.Timestamp(target)

    def completed(df: pd.DataFrame) -> pd.DataFrame:
        return df[df['date'] <= target_ts] if not df.empty else df

    written = 0
    rebase: dict[str, pd.DataFrame] = {}
    no_fill: set[str] = set()
    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
        futures = {pool.submit(_fetch_chart, t, p, ttl, target): t
                   for t, p in jobs}
        for fut in as_completed(futures):
            t = futures[fut]
            try:
                df = completed(fut.result())
            except Exception as exc:              # noqa: BLE001
                log.warning('price fetch failed for %s: %s', t, exc)
                db.record_ingest('prices', t, error=str(exc)[:200])
                continue
            if df.empty:
                continue
            if t in have and _relisted(df, have[t][1]):
                log.warning('prices: %s history ends %s but the provider\'s starts %s '
                            '— a different listing under the same symbol; not appended',
                            t, have[t][1], df['date'].iloc[0].date())
                db.record_ingest('prices', t, error='provider history starts after the '
                                 'stored one ends — symbol reused; not appended')
                no_fill.add(t)
                continue
            if t in have and _ends_before(df, have[t][1]):
                log.warning('prices: %s provider history ends %s, before the stored '
                            '%s — a delisted name\'s leftover quote; not written',
                            t, df['date'].iloc[-1].date(), have[t][1])
                db.record_ingest('prices', t, error='provider history ends before the '
                                 'stored one — delisted; not written')
                no_fill.add(t)
                continue
            if t in have and not force:
                stored = _stored_bars(t, df['date'].min().date())
                if _basis_changed(df, stored):
                    rebase[t] = df
                    continue
            rows = _to_rows(df, t)
            if not rows:
                continue
            written += db.upsert(db.prices, rows)
            db.record_ingest('prices', t, rows=len(rows))

    if rebase:
        log.info('prices: %d ticker(s) re-based by the provider (split, '
                 'dividend or correction) — refetching full history: %s',
                 len(rebase), ', '.join(sorted(rebase)))
    for t, recent in sorted(rebase.items()):
        try:
            full = completed(_fetch_chart(t, 'max', ttl=0, target=target,
                                          start=have[t][0]))
        except Exception as exc:                  # noqa: BLE001
            full = pd.DataFrame()
            log.warning('full refetch failed for %s: %s', t, exc)
        # The refetch must agree with the fresh incremental bars; anything
        # else (an empty response, a stale cached payload) is not written.
        if full.empty or _basis_changed(full, recent):
            log.warning('prices: %s history re-based by the provider but the '
                        'full refetch did not match — kept stored bars', t)
            no_fill.add(t)
            db.record_ingest('prices', t,
                             error='history re-based by provider; full '
                                   'refetch failed — kept stored bars')
            continue
        rows = _to_rows(full, t)
        if rows:
            written += db.upsert(db.prices, rows)
            db.record_ingest('prices', t, rows=len(rows))

    # Nothing the fetch refused is filled from Massive either: a symbol now
    # naming another listing, a delisted name, or a history on a basis the
    # provider has since replaced, which bars on the new basis would mix.
    written += _fill_gaps(sorted(t for t, _p in jobs if t not in no_fill), target)
    log.info('prices: wrote %d rows across %d tickers', written, len(jobs))
    return written


# Each missing session is one Massive request, at 5 a minute on the free
# plan. A run fills at most this many, oldest first, so a longer gap closes
# over successive runs.
_GAP_FILL_SESSIONS = 5
# A gap that starts further back than this is a delisting or a long halt, not
# a provider hiccup; it is left alone so it does not cost requests every run.
_GAP_FILL_LOOKBACK = 15
# A filled close this far from the stored close is more likely a split the
# store has not been restated for than a real move; leave it for Yahoo.
# Massive's bars are split-adjusted, so a 2-for-1 split shows as a move of
# about -50% and a 3-for-2 as -33%: a 50% bound let both through. A real
# move this large is rare enough that waiting for Yahoo costs little.
_GAP_FILL_MAX_MOVE = 0.25


def _missing_sessions(last: date, target: date) -> list[date]:
    """
    The oldest sessions after `last`, up to `target`, to ask Massive for.

    Oldest first, never the newest alone: filling only the newest would move
    the newest stored bar past a hole the incremental fetch never goes back
    for.
    """
    out: list[date] = []
    d = MC.next_trading_day(last)
    while d <= target:
        out.append(d)
        d = MC.next_trading_day(d)
    if len(out) > _GAP_FILL_LOOKBACK:
        return []
    return out[:_GAP_FILL_SESSIONS]


def _gapless_prefix(bars: pd.DataFrame, wanted: list[date]) -> pd.DataFrame:
    """The bars for wanted[0], wanted[1], … up to the first one missing."""
    have = set(bars['date'].dt.date)
    keep: list[date] = []
    for d in wanted:
        if d not in have:
            break
        keep.append(d)
    return bars[bars['date'].dt.date.isin(keep)]


def _fill_gaps(tickers: list[str], target: date) -> int:
    """
    Fill sessions Yahoo left empty from Massive, then record what is still
    missing as an ingest error instead of a silent success.

    Only tickers that already have history are filled: a first load needs
    Yahoo's full, dividend-adjusted series.
    """
    from data import massive

    have = _existing_ranges(tickers)
    missing = {t: _missing_sessions(hi, target)
               for t, (_lo, hi) in have.items() if hi < target}
    missing = {t: ds for t, ds in missing.items() if ds}
    if not missing:
        return 0

    written = 0
    filled = massive.fill_bars(missing) if massive.enabled() else {}
    for t, bars in filled.items():
        # A session Massive does not serve yet (before 8:15 PM ET) or did not
        # have ends the fill there, so no hole is left behind it.
        bars = _gapless_prefix(bars, missing[t])
        if bars.empty:
            continue
        last_close = _stored_close(t, have[t][1])
        first = float(bars['close'].iloc[0])
        if not last_close:
            log.warning('prices: no stored close for %s on %s to check the '
                        'massive bars against — not filled', t, have[t][1])
            continue
        if abs(first / last_close - 1) > _GAP_FILL_MAX_MOVE:
            log.warning('prices: massive close for %s (%.2f) is %.0f%% from '
                        'the stored %.2f — not filled', t, first,
                        abs(first / last_close - 1) * 100, last_close)
            continue
        rows = _to_rows(bars, t)
        if rows:
            written += db.upsert(db.prices, rows)
            db.record_ingest('prices', t, rows=len(rows))

    have = _existing_ranges(list(missing))
    still = sorted(t for t, (_lo, hi) in have.items() if hi < target)
    for t in still:
        db.record_ingest('prices', t,
                         error=f'no bar for {target} from Yahoo'
                               + (' or Massive' if massive.enabled() else ''))
    if filled or still:
        log.info('prices: %d ticker(s) behind %s; filled %d from Massive%s',
                 len(missing), target, len(missing) - len(still),
                 f'; still missing: {", ".join(still)}' if still else '')
    if still and not massive.enabled():
        log.info('prices: set MASSIVE_API_KEY to fill these from a second '
                 'provider')
    return written


def _stored_close(ticker: str, day: date) -> float | None:
    px = db.read_sql('SELECT close FROM prices WHERE ticker = :t AND date = :d',
                     {'t': ticker, 'd': str(day)})
    if px.empty or px['close'].iloc[0] is None:
        return None
    return float(px['close'].iloc[0])


def _f(v) -> float | None:
    """Coerce to a finite float, else None (SQL NULL)."""
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _validate_bars(rows: list[dict], ticker: str) -> list[dict]:
    """
    Drop structurally impossible bars before they reach the database.

    A bar where close > high or close < low cannot be real — it is a provider
    glitch that, once stored, contaminates every momentum, volatility, and
    market-cap calculation for that name.
    """
    clean = []
    for r in rows:
        h, l, c, v = r.get('high'), r.get('low'), r.get('close'), r.get('volume')
        if c is None:
            continue
        if h is not None and c > h * 1.001:
            log.debug('%s %s: close %.4f > high %.4f — bar dropped',
                      ticker, r.get('date'), c, h)
            continue
        if l is not None and l > 0 and c < l * 0.999:
            log.debug('%s %s: close %.4f < low %.4f — bar dropped',
                      ticker, r.get('date'), c, l)
            continue
        if v is not None and v < 0:
            log.debug('%s %s: negative volume %s — bar dropped',
                      ticker, r.get('date'), v)
            continue
        if c <= 0:
            log.debug('%s %s: non-positive close %.4f — bar dropped',
                      ticker, r.get('date'), c)
            continue
        if not MC.is_trading_day(r['date']):
            log.debug('%s %s: no session that day — bar dropped',
                      ticker, r.get('date'))
            continue
        clean.append(r)
    dropped = len(rows) - len(clean)
    if dropped:
        log.warning('%s: dropped %d/%d bars that failed sanity checks',
                    ticker, dropped, len(rows))
    return clean


# ─────────────────────────────────────────────
# PRICE READS  (all point-in-time gated)
# ─────────────────────────────────────────────

_PRICE_COLUMNS = frozenset({
    'open', 'high', 'low', 'close', 'adj_close', 'volume',
})


def price_history(tickers: list[str], start: date | str | None = None,
                  end: date | str | None = None,
                  field: str = 'adj_close') -> pd.DataFrame:
    """Wide frame of `field`, indexed by date with one column per ticker."""
    if field not in _PRICE_COLUMNS:
        raise ValueError(f'unknown price column {field!r}; '
                         f'expected one of {sorted(_PRICE_COLUMNS)}')
    if not tickers:
        return pd.DataFrame()

    placeholders = ','.join(f':t{i}' for i in range(len(tickers)))
    params: dict = {f't{i}': t for i, t in enumerate(tickers)}
    clauses = [f'ticker IN ({placeholders})']
    if start:
        clauses.append('date >= :start')
        params['start'] = str(pd.to_datetime(start).date())
    if end:
        clauses.append('date <= :end')
        params['end'] = str(pd.to_datetime(end).date())

    df = db.read_sql(
        f'SELECT ticker, date, {field} AS v FROM prices '
        f'WHERE {" AND ".join(clauses)} ORDER BY date',
        params, parse_dates=['date'])
    if df.empty:
        return pd.DataFrame()
    return df.pivot_table(index='date', columns='ticker', values='v', aggfunc='last')


def adjusted_ohlc(tickers: list[str], start: date | str | None = None,
                  end: date | str | None = None
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    High, low and close all expressed on the adjusted-close basis.

    Yahoo returns `high`/`low` unadjusted while `adj_close` is back-adjusted
    for splits and dividends. Comparing a stop derived from the adjusted price
    against a raw high is meaningless — for CVX in early 2023 the raw high was
    $174.63 against an adjusted close of $150.55, so every level sat far below
    the bar and appeared to trigger instantly. Scaling by adj_close/close puts
    the whole bar on one basis.

    Returns (high, low, close), each a wide date x ticker frame.
    """
    raw = _ohlc_raw(tickers, start, end)
    if raw.empty:
        empty = pd.DataFrame()
        return empty, empty, empty

    close = raw.pivot_table(index='date', columns='ticker', values='close', aggfunc='last')
    adj = raw.pivot_table(index='date', columns='ticker', values='adj_close', aggfunc='last')
    high = raw.pivot_table(index='date', columns='ticker', values='high', aggfunc='last')
    low = raw.pivot_table(index='date', columns='ticker', values='low', aggfunc='last')

    if close.empty or adj.empty:
        return high, low, adj

    ratio = (adj / close.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    ratio = ratio.ffill().bfill().fillna(1.0)

    common = ratio.columns
    if not high.empty:
        high = high[high.columns.intersection(common)].mul(ratio, fill_value=np.nan)
    if not low.empty:
        low = low[low.columns.intersection(common)].mul(ratio, fill_value=np.nan)

    return high, low, adj


def adjusted_bars(tickers: list[str], start=None, end=None
                  ) -> dict[str, pd.DataFrame]:
    """
    Open, high, low and close as wide date x ticker frames, all on the
    adjusted-close basis — what a bar-by-bar trade simulation needs. The
    open is required to fill market orders and to price a gap through a
    stop honestly (at the open, not at the stop).
    """
    if not tickers:
        e = pd.DataFrame()
        return {'open': e, 'high': e, 'low': e, 'close': e}
    ph = ','.join(f':t{i}' for i in range(len(tickers)))
    params: dict = {f't{i}': t for i, t in enumerate(tickers)}
    clauses = [f'ticker IN ({ph})']
    if start:
        clauses.append('date >= :start')
        params['start'] = str(pd.to_datetime(start).date())
    if end:
        clauses.append('date <= :end')
        params['end'] = str(pd.to_datetime(end).date())
    raw = db.read_sql(
        f'SELECT ticker, date, open, high, low, close, adj_close FROM prices '
        f'WHERE {" AND ".join(clauses)} ORDER BY date', params,
        parse_dates=['date'])
    if raw.empty:
        e = pd.DataFrame()
        return {'open': e, 'high': e, 'low': e, 'close': e}
    raw['ratio'] = (raw['adj_close'] / raw['close'].replace(0, np.nan)).fillna(1.0)
    out = {}
    for col in ('open', 'high', 'low'):
        raw[f'a_{col}'] = raw[col] * raw['ratio']
        out[col] = raw.pivot_table(index='date', columns='ticker',
                                   values=f'a_{col}', aggfunc='last')
    out['close'] = raw.pivot_table(index='date', columns='ticker',
                                   values='adj_close', aggfunc='last')
    return out


def _ohlc_raw(tickers: list[str], start=None, end=None) -> pd.DataFrame:
    """Single SQL read for high, low, close, adj_close — replaces 4 queries."""
    if not tickers:
        return pd.DataFrame()
    placeholders = ','.join(f':t{i}' for i in range(len(tickers)))
    params: dict = {f't{i}': t for i, t in enumerate(tickers)}
    clauses = [f'ticker IN ({placeholders})']
    if start:
        clauses.append('date >= :start')
        params['start'] = str(pd.to_datetime(start).date())
    if end:
        clauses.append('date <= :end')
        params['end'] = str(pd.to_datetime(end).date())
    return db.read_sql(
        f'SELECT ticker, date, high, low, close, adj_close FROM prices '
        f'WHERE {" AND ".join(clauses)} ORDER BY date',
        params, parse_dates=['date'])


def bulk_ohlc(tickers: list[str], start=None, end=None
              ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Pre-load all OHLC data and return pre-pivoted, adjusted wide frames.

    Returns (adj_close, adj_high, adj_low, raw_close) — all wide date × ticker.
    Designed for backtests that will slice this data many times by date.
    """
    raw = _ohlc_raw(tickers, start, end)
    if raw.empty:
        e = pd.DataFrame()
        return e, e, e, e

    adj_close = raw.pivot_table(index='date', columns='ticker',
                                values='adj_close', aggfunc='last')
    close = raw.pivot_table(index='date', columns='ticker',
                            values='close', aggfunc='last')
    high = raw.pivot_table(index='date', columns='ticker',
                           values='high', aggfunc='last')
    low = raw.pivot_table(index='date', columns='ticker',
                          values='low', aggfunc='last')

    ratio = (adj_close / close.replace(0, np.nan)).replace(
        [np.inf, -np.inf], np.nan)
    ratio = ratio.ffill().bfill().fillna(1.0)
    common = ratio.columns
    if not high.empty:
        high = high[high.columns.intersection(common)].mul(
            ratio, fill_value=np.nan)
    if not low.empty:
        low = low[low.columns.intersection(common)].mul(
            ratio, fill_value=np.nan)

    return adj_close, high, low, close


def price_and_ohlc(tickers: list[str], start=None, end=None
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
                              pd.DataFrame]:
    """All price frames from one DB read: (adj_close, adj_high, adj_low, adj_close_for_atr).

    Replaces the pattern of calling ``price_history`` then ``adjusted_ohlc``
    separately, which issued two overlapping SQL queries for the same tickers
    and date range.
    """
    raw = _ohlc_raw(tickers, start, end)
    if raw.empty:
        empty = pd.DataFrame()
        return empty, empty, empty, empty

    adj_close = raw.pivot_table(index='date', columns='ticker',
                                values='adj_close', aggfunc='last')
    close = raw.pivot_table(index='date', columns='ticker',
                            values='close', aggfunc='last')
    high = raw.pivot_table(index='date', columns='ticker',
                           values='high', aggfunc='last')
    low = raw.pivot_table(index='date', columns='ticker',
                          values='low', aggfunc='last')

    if close.empty or adj_close.empty:
        return adj_close, high, low, adj_close

    ratio = (adj_close / close.replace(0, np.nan)).replace(
        [np.inf, -np.inf], np.nan)
    ratio = ratio.ffill().bfill().fillna(1.0)

    common = ratio.columns
    if not high.empty:
        high = high[high.columns.intersection(common)].mul(
            ratio, fill_value=np.nan)
    if not low.empty:
        low = low[low.columns.intersection(common)].mul(
            ratio, fill_value=np.nan)

    return adj_close, high, low, adj_close


def last_close(prices: pd.DataFrame) -> pd.Series:
    """
    Pure: last observed close per ticker from a price frame.

    No I/O — hand it a frame and it returns a series. Separating this from the
    read makes it testable without a database and lets the caller decide how
    much history to load.
    """
    if prices is None or prices.empty:
        return pd.Series(dtype=float)
    return prices.ffill().iloc[-1]


# Enough sessions to survive a long weekend, a holiday, and a halted ticker.
_LAST_CLOSE_LOOKBACK_DAYS = 30


def latest_prices(tickers: list[str], as_of: date | str,
                  lookback_days: int = _LAST_CLOSE_LOOKBACK_DAYS,
                  field: str = 'adj_close') -> pd.Series:
    """
    Last close at or before `as_of` — never peeks past it.

    Bounded to a short window. Without a start date this read pulled every bar
    ever stored — at S&P 500 scale roughly 1.2 million rows — to use only the
    final one, which cost about 2.3 seconds on every universe resolution.

    Use `field='close'` for market-cap estimation from SEC share counts — those
    counts are the actual filing-date figure, not split-adjusted, so multiplying
    by adj_close produces a result that is wrong by the split ratio.
    """
    start = pd.to_datetime(as_of) - timedelta(days=lookback_days)
    px = price_history(tickers, start=start, end=as_of, field=field)
    if px.empty:
        px = price_history(tickers, end=as_of, field=field)
    return last_close(px)


def dollar_adv(tickers: list[str], as_of: date | str,
               window: int | None = None) -> pd.Series:
    """Average daily dollar volume over `window` sessions ending at `as_of`."""
    window = window or config.ADV_WINDOW
    start = pd.to_datetime(as_of) - timedelta(days=window * 3)
    close = price_history(tickers, start=start, end=as_of, field='close')
    vol = price_history(tickers, start=start, end=as_of, field='volume')
    if close.empty or vol.empty:
        return pd.Series(dtype=float)
    common = close.columns.intersection(vol.columns)
    return (close[common] * vol[common]).tail(window).mean()


# ─────────────────────────────────────────────
# PROFILE SNAPSHOTS
# ─────────────────────────────────────────────
#
# `.info` is a *current* snapshot with no history, so it can never be
# backfilled. It powers the live screen and accumulates a forward
# point-in-time record from the day the app first runs; historical factors
# come from SEC filings instead.

_INFO_FIELDS = {
    'market_cap': 'marketCap', 'trailing_pe': 'trailingPE',
    'forward_pe': 'forwardPE', 'price_to_book': 'priceToBook',
    'trailing_eps': 'trailingEps', 'forward_eps': 'forwardEps',
    'revenue_growth': 'revenueGrowth', 'earnings_growth': 'earningsGrowth',
    'roe': 'returnOnEquity', 'roa': 'returnOnAssets',
    'debt_to_equity': 'debtToEquity', 'current_ratio': 'currentRatio',
    'gross_margin': 'grossMargins', 'operating_margin': 'operatingMargins',
    'profit_margin': 'profitMargins', 'dividend_yield': 'dividendYield',
    'payout_ratio': 'payoutRatio', 'beta': 'beta',
    'shares_out': 'sharesOutstanding',
}


class ProfilesRefused(RuntimeError):
    """Yahoo answered the profile requests with nothing usable."""


class _RateLimited(Exception):
    pass


def _fetch_info(ticker: str) -> dict | None:
    try:
        import yfinance as yf
        info = yf.Ticker(ticker).info or {}
        return info if info.get('symbol') or info.get('shortName') else None
    except Exception as exc:                      # noqa: BLE001
        if type(exc).__name__ == 'YFRateLimitError' or 'Too Many Requests' in str(exc):
            raise _RateLimited(str(exc)) from exc
        log.debug('info failed for %s: %s', ticker, exc)
        return None


def update_profiles(tickers: list[str], snapshot_date: date | None = None) -> int:
    """
    Snapshot provider metrics and refresh the securities table.

    Raises ProfilesRefused, after storing whatever did come back, when Yahoo
    rate-limits the requests or answers none of them. After the 2026-11-06
    snapshot every run stored nothing (HTTP 429 when checked on 2026-12-08)
    and still logged a success with 0 rows, so the P/E columns sat empty for
    a month with nothing reporting it. After the
    first 429 the remaining tickers are not requested: the 429 applies to all
    of them, and requesting them anyway only keeps the block in place.
    """
    snapshot_date = snapshot_date or date.today()
    tickers = sorted({t for t in tickers if t})
    if not tickers:
        return 0

    have = db.read_sql(
        'SELECT DISTINCT ticker FROM profile_snapshots WHERE snapshot_date = :d',
        {'d': str(snapshot_date)})
    todo = [t for t in tickers if t not in set(have['ticker'])]
    if not todo:
        log.info('profiles: all %d already snapshotted for %s', len(tickers), snapshot_date)
        return 0

    refused = threading.Event()

    def fetch(ticker: str) -> dict | None:
        if refused.is_set():
            return None
        try:
            return _fetch_info(ticker)
        except _RateLimited:
            refused.set()
            return None

    snaps, secs = [], []
    with ThreadPoolExecutor(max_workers=max(2, config.MAX_WORKERS // 2)) as pool:
        futures = {pool.submit(fetch, t): t for t in todo}
        for fut in as_completed(futures):
            t = futures[fut]
            info = fut.result()
            if not info:
                continue

            row = {'ticker': t, 'snapshot_date': snapshot_date}
            for col, key in _INFO_FIELDS.items():
                row[col] = _f(info.get(key))
            snaps.append(row)

            # Enrich the securities row rather than replacing it. The SEC-derived
            # classification (data/sec.update_securities) is the authoritative
            # source; `.info` only fills gaps, because when Yahoo throttles it
            # returns nothing and would otherwise overwrite good sectors with
            # "Unknown".
            sector = config.normalize_sector(info.get('sector'))
            enriched = {'ticker': t}
            if info.get('longName') or info.get('shortName'):
                enriched['name'] = info.get('longName') or info.get('shortName')
            if sector != 'Unknown':
                enriched['sector'] = sector
            if info.get('industry'):
                enriched['industry'] = info['industry']
            if info.get('exchange'):
                enriched['exchange'] = info['exchange']
            if info.get('country'):
                enriched['country'] = info['country']
                enriched['is_adr'] = int(info['country'] != 'United States')
            if len(enriched) > 1:
                enriched['last_updated'] = datetime.utcnow()
                secs.append(enriched)

    n = db.upsert(db.profile_snapshots, snaps)
    if secs:
        _enrich_securities(secs)
    log.info('profiles: %d snapshots (%d requested)', n, len(todo))
    if refused.is_set() or not snaps:
        why = ('Yahoo rate-limited the requests (HTTP 429)' if refused.is_set()
               else 'Yahoo returned no profile for any ticker')
        msg = f'{why}: {len(snaps)} of {len(todo)} stored'
        log.warning('profiles: %s', msg)
        db.record_ingest('profiles', str(snapshot_date), error=msg)
        raise ProfilesRefused(msg)
    db.record_ingest('profiles', str(snapshot_date), rows=n)
    return n


def _enrich_securities(rows: list[dict]) -> None:
    """Merge partial updates into securities without nulling absent columns."""
    for r in rows:
        sets = [f'{k} = :{k}' for k in r if k != 'ticker']
        if not sets:
            continue
        try:
            with db.connect() as conn:
                from sqlalchemy import text
                conn.execute(
                    text(f'UPDATE securities SET {", ".join(sets)} '
                         f'WHERE ticker = :ticker'), r)
        except Exception as exc:                   # noqa: BLE001
            log.debug('securities enrich failed for %s: %s', r.get('ticker'), exc)


def profile_asof(tickers: list[str], as_of: date | str) -> pd.DataFrame:
    """Most recent snapshot at or before `as_of`, one row per ticker."""
    if not tickers:
        return pd.DataFrame()
    placeholders = ','.join(f':t{i}' for i in range(len(tickers)))
    params: dict = {f't{i}': t for i, t in enumerate(tickers)}
    params['ts'] = str(pd.to_datetime(as_of).date())

    df = db.read_sql(f"""
        SELECT p.* FROM profile_snapshots p
        JOIN (
            SELECT ticker, MAX(snapshot_date) AS d FROM profile_snapshots
            WHERE ticker IN ({placeholders}) AND snapshot_date <= :ts
            GROUP BY ticker
        ) m ON p.ticker = m.ticker AND p.snapshot_date = m.d
    """, params, parse_dates=['snapshot_date'])
    return df.set_index('ticker') if not df.empty else pd.DataFrame()
