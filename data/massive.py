"""
Massive (formerly Polygon.io) — an independent source for daily bars.

Used only to fill gaps Yahoo leaves. Yahoo's chart API sometimes returns the
newest session's bar with null OHLC values after the close, and the yfinance
fallback reads that same endpoint, so it cannot help: on Dec 7 2026, 30 of
~480 names had no close. Massive is a different provider.

One grouped-daily request returns that session's bar for every US stock, so
filling any number of tickers costs one request per missing session.

Free Stocks Basic plan:
  * 5 requests a minute (config.RATE_LIMITS paces the host);
  * end-of-day only: a session is served from 8:15 PM ET that day, and an
    earlier request is refused with 403. `available()` checks this so we never
    ask too early.

The key is sent in an Authorization header, not the query string, so it
never appears in a logged URL, an exception message or a cache file name.
Set MASSIVE_API_KEY in .env. Without it nothing here runs.
"""

from __future__ import annotations

import json
import logging
from datetime import date, datetime, time

import pandas as pd

import config
from core import http
from core import market_calendar as MC

log = logging.getLogger(__name__)

GROUPED_URL = ('https://api.massive.com/v2/aggs/grouped/locale/us/market/'
               'stocks/{day}')

# A session reaches the Basic plan 15 minutes after after-hours trading ends
# at 8:00 PM ET.
BASIC_PUBLISH_TIME = time(20, 15)


def enabled() -> bool:
    return bool(config.MASSIVE_API_KEY)


def available(day: date, now: datetime | None = None) -> bool:
    """True once the Basic plan serves `day`'s bars."""
    now = now.astimezone(MC.ET) if now else datetime.now(MC.ET)
    return now >= datetime.combine(day, BASIC_PUBLISH_TIME, tzinfo=MC.ET)


def grouped_daily(day: date) -> pd.DataFrame:
    """
    Every US stock's bar for session `day`, split-adjusted, in the store's
    column layout with tickers in the store's (Yahoo) spelling. Empty on any
    failure.
    """
    if not enabled():
        return pd.DataFrame()
    raw = http.fetch(
        GROUPED_URL.format(day=day.isoformat()), category='prices',
        params={'adjusted': 'true'},
        headers={'Authorization': f'Bearer {config.MASSIVE_API_KEY}'},
        # A past session's bars do not change; the default prices TTL is fine.
        retries=2,
    )
    if raw is None:
        return pd.DataFrame()
    try:
        payload = json.loads(raw)
    except (json.JSONDecodeError, UnicodeDecodeError):
        log.warning('massive: bad JSON for %s', day)
        return pd.DataFrame()
    results = payload.get('results') or []
    if not results:
        log.info('massive: no bars for %s (status %s)', day,
                 payload.get('status'))
        return pd.DataFrame()

    df = pd.DataFrame(results)
    if 'T' not in df or 'c' not in df:
        return pd.DataFrame()
    out = pd.DataFrame({
        # Massive writes class shares as BRK.B; this store uses BRK-B.
        'ticker': df['T'].astype(str).str.replace('.', '-', regex=False),
        'date': pd.Timestamp(day),
        'open': df.get('o'), 'high': df.get('h'), 'low': df.get('l'),
        'close': df['c'],
        'volume': df.get('v'),
    })
    # The newest bar is not yet moved by any later dividend, so its
    # dividend-adjusted close equals its close. If a dividend goes ex after
    # this session, Yahoo restates it and update_prices rewrites the history.
    out['adj_close'] = out['close']
    return out.dropna(subset=['close']).drop_duplicates('ticker', keep='last')


def fill_bars(missing: dict[str, list[date]],
              now: datetime | None = None) -> dict[str, pd.DataFrame]:
    """
    Bars for the given {ticker: [sessions]} gaps, one request per session.
    Sessions the Basic plan does not serve yet are skipped. Returns
    {ticker: frame} for the tickers something was found for.
    """
    if not enabled() or not missing:
        return {}
    days = sorted({d for ds in missing.values() for d in ds})
    found: dict[str, list[pd.DataFrame]] = {}
    for day in days:
        if not available(day, now):
            log.info('massive: %s is not served on the free plan until '
                     '8:15 PM ET', day)
            continue
        bars = grouped_daily(day)
        if bars.empty:
            continue
        wanted = {t for t, ds in missing.items() if day in ds}
        hit = bars[bars['ticker'].isin(wanted)]
        for t, rows in hit.groupby('ticker'):
            found.setdefault(t, []).append(rows)
    return {t: pd.concat(fs, ignore_index=True).sort_values('date')
            for t, fs in found.items()}
