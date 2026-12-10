"""
Point-in-time index membership.

Using today's constituent list to score a past date is survivorship bias: the
list only contains names that survived, so any backtest built on it is quietly
loaded with winners. The original app had this bug in full — hardcoded Dow and
Russell lists, plus a Wikipedia scrape of the *current* table.

Three free sources, each with a different tradeoff:

  wiki_revision  MediaWiki revision API — fetch the constituents page as it
                 stood on any past date. Long history (~2007+), day-level
                 granularity, gives tickers directly. This is the spine.
  nport          The ETF's own filed holdings (SEC N-PORT). Authoritative and
                 carries real weights, but quarterly, 2019+, and lags the
                 period end by ~2 months. Holdings identify securities by
                 name/CUSIP/ISIN with no ticker, so it is used to validate and
                 weight rather than to enumerate.
  wiki_changes   The "Selected changes" table — cheap incremental deltas.

Rows land in index_members(index_symbol, ticker, as_of, source, confidence),
and `as_of` is always the date the membership was *knowable*, which for N-PORT
is the filing date and not the period end.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from lxml import etree

import config
from core import db, http

log = logging.getLogger(__name__)

WIKI_API = 'https://en.wikipedia.org/w/api.php'
WIKI_REV = 'https://en.wikipedia.org/w/index.php'
NPORT_NS = {'n': 'http://www.sec.gov/edgar/nport'}

# Header labels that identify the ticker column across the various pages and
# across a decade of edits to them.
_TICKER_HEADERS = {'symbol', 'ticker', 'ticker symbol', 'symbol/ticker'}
_TICKER_RE = re.compile(r'^[A-Z][A-Z0-9]{0,5}([.\-][A-Z])?$')


# ─────────────────────────────────────────────
# TICKER NORMALIZATION
# ─────────────────────────────────────────────

def normalize_ticker(raw: str | None) -> str | None:
    """
    Canonicalize to the Yahoo convention (BRK.B -> BRK-B).

    Returns None for anything that does not look like a ticker, which keeps
    footnote markers and stray table text out of the universe.
    """
    if not raw:
        return None
    t = str(raw).strip().upper()
    t = re.sub(r'\[.*?\]', '', t)            # strip Wikipedia footnote markers
    t = t.replace('.', '-').replace('​', '').strip()
    if not t or not _TICKER_RE.match(t):
        return None
    return t


# ─────────────────────────────────────────────
# TICKER CHANGES
# ─────────────────────────────────────────────

# Same company, new symbol. A historical constituent list names the symbol
# of its day, but prices and filings are stored under today's — so without
# this map Meta (FB until 2022), Elevance (ANTM), RTX (UTX) and two dozen
# others silently vanished from every backtest date before their rename,
# which both shrinks the universe and removes some of its largest names.
#
# Only genuine symbol changes of a continuing listing belong here. A company
# that was acquired (XLNX, ATVI, PXD…) or failed (SIVB, FRC) has no current
# symbol and is correctly absent; mapping it to its acquirer would hand the
# acquirer's history to a different business.
TICKER_RENAMES: dict[str, str] = {
    'FB': 'META', 'ANTM': 'ELV', 'ABC': 'COR', 'BLL': 'BALL', 'RE': 'EG',
    'PEAK': 'DOC', 'FLT': 'CPAY', 'FBHS': 'FBIN', 'WLTW': 'WTW',
    'NLOK': 'GEN', 'LB': 'BBWI', 'COG': 'CTRA', 'HFC': 'DINO',
    'CTL': 'LUMN', 'MYL': 'VTRS', 'UTX': 'RTX', 'ADS': 'BFH', 'GPS': 'GAP',
    'PKI': 'RVTY', 'ARNC': 'HWM', 'CDAY': 'DAY', 'VIAC': 'PARA',
    'DISCA': 'WBD', 'DISCK': 'WBD', 'BK': 'BNY', 'MMC': 'MRSH', 'FI': 'FISV',
    'EQR': 'VMRK', 'PSKY': 'SKYD',
}


def current_symbol(ticker: str) -> str:
    """Today's symbol for a constituent named by an older one."""
    seen = set()
    while ticker in TICKER_RENAMES and ticker not in seen:
        seen.add(ticker)
        ticker = TICKER_RENAMES[ticker]
    return ticker


def current_symbols(tickers) -> list[str]:
    """Map a list through `current_symbol`, de-duplicated, order kept."""
    return list(dict.fromkeys(current_symbol(t) for t in tickers))


# Corporate-form words that carry no identifying information. Deliberately
# excludes bare single letters: "A O Smith" and "BF-B" need theirs.
_CORP_STOPWORDS = {
    'inc', 'incorporated', 'corp', 'corporation', 'co', 'company', 'the',
    'plc', 'ltd', 'limited', 'holdings', 'holding', 'group', 'class', 'cl',
    'sa', 'nv', 'ag', 'lp', 'llc', 'lc', 'trust', 'adr', 'and', 'of', 'new',
    'com', 'cos', 'companies', 'intl', 'international',
}

# States a filer's SEC name may end with ("VERTEX PHARMACEUTICALS INC / MA",
# "US BANCORP DE"), when the slashes around them are missing or spaced.
_STATE_SUFFIXES = {
    'de', 'ma', 'md', 'ny', 'nj', 'pa', 'oh', 'va', 'mn', 'wa', 'ca', 'tx',
    'ga', 'fl', 'nc', 'ct', 'il', 'mi', 'wi', 'in', 'tn', 'mo', 'or', 'az',
}


def _normalize_company(name: str) -> str:
    """
    Squash a company name to a matchable key for N-PORT reconciliation.

    N-PORT and the SEC ticker file disagree in four systematic ways, all
    handled here: SEC appends a state-of-incorporation suffix ("APPLIED
    MATERIALS INC /DE"), one side writes "&" where the other writes "and",
    SEC uses surname-first legal ordering ("SMITH A O CORP" vs "A O Smith
    Corp"), and corporate-form words vary freely. Sorting the surviving
    tokens makes word order irrelevant.
    """
    n = (name or '').lower()
    n = re.sub(r'\s*[/\\]\s*[a-z]{2}\s*[/\\]?\s*$', ' ', n)  # /de, /ma/, \de\, / ma
    n = n.replace('&', ' and ')
    n = re.sub(r'\bclass\s+[abc]\b', ' ', n)         # "class a", not bare "a"
    n = re.sub(r"['’]", '', n)                   # McDonald's / MCDONALDS
    n = re.sub(r'\bpublic\s+(ltd|limited)\b', ' plc ', n)   # CRH PUBLIC LTD CO
    n = re.sub(r'[^a-z0-9 ]', ' ', n)

    words = n.split()
    if len(words) > 2 and words[-1] in _STATE_SUFFIXES:
        words = words[:-1]
    # Initials come as one token on one side and as letters on the other:
    # "WW Grainger" / "W.W. GRAINGER", "DR Horton" / "HORTON D R".
    tokens = [t for t in _join_initials(words) if t not in _CORP_STOPWORDS]
    return ' '.join(sorted(set(tokens)))


def _join_initials(words: list[str]) -> list[str]:
    """Runs of single letters as one token: ['w', 'w', 'grainger'] -> ['ww', 'grainger']."""
    out: list[str] = []
    run = ''
    for w in words:
        if len(w) == 1 and w.isalpha():
            run += w
            continue
        if run:
            out.append(run)
            run = ''
        out.append(w)
    if run:
        out.append(run)
    return out


# ─────────────────────────────────────────────
# SOURCE 1 — MEDIAWIKI REVISIONS (the spine)
# ─────────────────────────────────────────────

def _revision_at(page: str, as_of: date) -> tuple[int, datetime] | None:
    """Latest revision id of `page` at or before `as_of`."""
    payload = http.fetch_json(
        WIKI_API, category='members',
        params={
            'action': 'query', 'prop': 'revisions', 'titles': page,
            'rvlimit': 1, 'rvdir': 'older', 'rvprop': 'ids|timestamp',
            'rvstart': f'{as_of.isoformat()}T23:59:59Z', 'format': 'json',
        },
    )
    if not payload:
        return None
    try:
        pages = payload['query']['pages']
        revs = next(iter(pages.values())).get('revisions') or []
        if not revs:
            return None
        rev = revs[0]
        ts = datetime.strptime(rev['timestamp'], '%Y-%m-%dT%H:%M:%SZ')
        return int(rev['revid']), ts
    except (KeyError, StopIteration, ValueError) as exc:
        log.warning('revision lookup failed for %s @ %s: %s', page, as_of, exc)
        return None


def _parse_constituent_table(html: str) -> list[str]:
    """
    Pull tickers out of a constituents page.

    Deliberately structural rather than keyed on `id="constituents"`: that id
    did not exist on older revisions, and the whole point here is reading
    decade-old markup.
    """
    soup = BeautifulSoup(html, 'lxml')
    best: list[str] = []

    for table in soup.find_all('table', {'class': 'wikitable'}):
        header_row = table.find('tr')
        if not header_row:
            continue
        headers = [th.get_text(' ', strip=True).lower()
                   for th in header_row.find_all(['th', 'td'])]

        col = next((i for i, h in enumerate(headers) if h in _TICKER_HEADERS), None)
        if col is None:
            col = next((i for i, h in enumerate(headers)
                        if 'symbol' in h or 'ticker' in h), None)
        if col is None:
            continue

        found: list[str] = []
        for tr in table.find_all('tr')[1:]:
            cells = tr.find_all(['td', 'th'])
            if len(cells) <= col:
                continue
            t = normalize_ticker(cells[col].get_text(' ', strip=True))
            if t:
                found.append(t)

        # A constituents table beats a "recent changes" table, which also has
        # a Symbol column but far fewer rows.
        if len(found) > len(best):
            best = found

    # Preserve order, drop duplicates.
    seen, out = set(), []
    for t in best:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


class MembershipUnreadable(RuntimeError):
    """The index's constituent list could not be read from its source."""


def wiki_pages(index_symbol: str) -> tuple[str, ...]:
    """The Wikipedia pages the index's list has lived on, newest first."""
    pages = config.INDEX_WIKI_PAGE.get(index_symbol) or ()
    return (pages,) if isinstance(pages, str) else tuple(pages)


def members_from_wiki(index_symbol: str, as_of: date) -> list[str]:
    """
    Constituents of `index_symbol` as its Wikipedia list recorded them on `as_of`.

    Tries each page the list has lived on, newest first, and takes the first
    whose table has a plausible number of names. A page that exists but has
    no such table (the Dow's article after its list moved out) is skipped
    rather than read as an index with no members.
    """
    floor = 0.8 * config.INDEX_SIZE.get(index_symbol, (1, None))[0]
    for page in wiki_pages(index_symbol):
        rev = _revision_at(page, as_of)
        if rev is None:
            continue
        # A given revision's content is immutable, so cache it forever.
        html = http.fetch_text(WIKI_REV, params={'oldid': rev[0]},
                               category='members', ttl=-1)
        tickers = _parse_constituent_table(html) if html else []
        if len(tickers) >= floor:
            return tickers
        log.info('%s: %r on %s lists %d names, not a constituents list',
                 index_symbol, page, as_of, len(tickers))
    return []


# ─────────────────────────────────────────────
# SOURCE 2 — SEC N-PORT (authoritative, lagged)
# ─────────────────────────────────────────────

def _cusip_to_ticker_map() -> dict[str, str]:
    """
    Name-key -> ticker for exchange-listed companies, from the SEC ticker file.

    Normalising drops words like "Corp" and "Group", so unrelated filers can
    share a key: "Target Corp" (TGT, NYSE) and "Target Group Inc." (CBDY, an
    OTC penny stock) both become "target", and CBDY entered the S&P 500 at
    a 0.09% weight. Index ETFs hold only listed shares, so OTC and
    exchange-less tickers are never candidates.

    The SEC file carries today's names only, while a fund keeps filing under
    the old one for a while: Franklin Resources became Franklin Templeton in
    August 2026 and SPY's holdings still said Franklin Resources, which would
    have dropped BEN from the index. Former names of the companies already in
    the store are added, without overriding any current name.
    """
    payload = http.fetch_json('https://www.sec.gov/files/company_tickers_exchange.json',
                              category='members', ttl=60 * 60 * 24 * 7)
    if not payload:
        return {}
    cols = {f: i for i, f in enumerate(payload.get('fields', []))}
    out = {}
    for row in payload.get('data', []):
        if row[cols['exchange']] in (None, 'OTC'):
            continue
        key = _normalize_company(row[cols['name']] or '')
        tk = normalize_ticker(row[cols['ticker']])
        if key and tk:
            out.setdefault(key, tk)

    listed = set(out.values())
    try:
        former = db.read_sql('SELECT ticker, former_names FROM securities '
                             'WHERE former_names IS NOT NULL')
    except Exception as exc:                       # noqa: BLE001
        log.debug('former names unavailable: %s', exc)
        former = pd.DataFrame(columns=['ticker', 'former_names'])
    for r in former.itertuples():
        tk = normalize_ticker(r.ticker)
        if tk not in listed:
            continue
        for name in str(r.former_names).split('|'):
            key = _normalize_company(name)
            if key:
                out.setdefault(key, tk)
    return out


def nport_holdings(index_symbol: str, max_filings: int = 40) -> pd.DataFrame:
    """
    Holdings from the ETF's N-PORT filings, keyed on the *filing* date.

    N-PORT identifies securities by name, CUSIP, and ISIN but never by ticker,
    so names are reconciled against the SEC ticker file. Unmatched names are
    reported rather than silently dropped.
    """
    cik = config.INDEX_ETF_CIK.get(index_symbol)
    if not cik:
        return pd.DataFrame()

    subs = http.fetch_json(f'https://data.sec.gov/submissions/CIK{cik}.json',
                           category='submissions')
    if not subs:
        return pd.DataFrame()

    recent = subs.get('filings', {}).get('recent', {})
    forms = recent.get('form', [])
    idxs = [i for i, f in enumerate(forms) if str(f).startswith('NPORT-P')][:max_filings]
    if not idxs:
        return pd.DataFrame()

    series_filter = config.INDEX_ETF_SERIES.get(index_symbol)

    name_map = _cusip_to_ticker_map()
    rows, unmatched, skipped_series = [], 0, 0

    for i in idxs:
        acc_raw = recent['accessionNumber'][i]
        acc = acc_raw.replace('-', '')
        filed = pd.to_datetime(recent['filingDate'][i]).date()
        period = pd.to_datetime(recent['reportDate'][i]).date()

        url = (f'https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc}'
               f'/primary_doc.xml')
        raw = http.fetch(url, category='members', ttl=-1)  # immutable filing
        if not raw:
            continue

        try:
            root = etree.fromstring(raw)
        except etree.XMLSyntaxError as exc:
            log.warning('bad N-PORT XML %s: %s', acc_raw, exc)
            continue

        if series_filter:
            sname = (root.findtext('.//n:seriesName', namespaces=NPORT_NS)
                     or root.findtext('.//n:seriesNm', namespaces=NPORT_NS)
                     or '')
            if series_filter.lower() not in sname.lower():
                skipped_series += 1
                continue

        for sec in root.findall('.//n:invstOrSec', NPORT_NS):
            name = (sec.findtext('n:name', namespaces=NPORT_NS) or '').strip()
            asset_cat = sec.findtext('n:assetCat', namespaces=NPORT_NS)
            if asset_cat and asset_cat != 'EC':      # equity common only
                continue

            ticker = name_map.get(_normalize_company(name))
            if not ticker:
                unmatched += 1
                continue

            try:
                pct = float(sec.findtext('n:pctVal', namespaces=NPORT_NS) or 'nan')
            except ValueError:
                pct = float('nan')

            rows.append({
                'index_symbol': index_symbol, 'ticker': ticker,
                'as_of': filed,               # knowable date, not period end
                'period_end': period, 'source': 'nport',
                'confidence': 1.0, 'weight': pct,
            })

    if unmatched:
        log.info('%s N-PORT: %d holdings unmatched to a ticker', index_symbol, unmatched)
    if skipped_series:
        log.info('%s N-PORT: %d filings skipped (different series)', index_symbol, skipped_series)
    if not rows:
        return pd.DataFrame()
    # A dual-class company is one holding line per class under one name
    # ("Alphabet Inc" twice), and both lines map to the same ticker. The rows
    # used to overwrite each other, so FOXA carried the Class B line's weight.
    # One ticker per company keeps it from being ranked twice; its weight is
    # the company's total.
    df = pd.DataFrame(rows)
    keys = ['index_symbol', 'ticker', 'as_of', 'period_end', 'source', 'confidence']
    return df.groupby(keys, as_index=False, dropna=False)['weight'].sum(min_count=1)


# ─────────────────────────────────────────────
# BACKFILL & READ
# ─────────────────────────────────────────────

def _membership_changed(index_symbol: str, source: str, as_of: date,
                        tickers: list[str]) -> bool:
    """
    True when `tickers` differs from the newest stored snapshot before `as_of`.

    Also true when there is no prior snapshot — the first observation is always
    worth keeping.
    """
    prior = db.read_sql("""
        SELECT MAX(as_of) AS d FROM index_members
        WHERE index_symbol = :i AND source = :s AND as_of < :t
    """, {'i': index_symbol, 's': source, 't': as_of.isoformat()})

    if prior.empty or pd.isna(prior.iloc[0]['d']):
        return True

    previous = db.read_sql("""
        SELECT ticker FROM index_members
        WHERE index_symbol = :i AND source = :s AND as_of = :d
    """, {'i': index_symbol, 's': source, 'd': prior.iloc[0]['d']})

    return set(previous['ticker']) != set(tickers)


def backfill(index_symbol: str, start: date, end: date | None = None,
             freq: str = 'ME') -> int:
    """
    Snapshot membership at each period end between `start` and `end`.

    Writes wiki_revision rows for every date and, where the ETF files them,
    N-PORT rows too. Both live in the table; disagreements surface through
    `compare_sources` rather than being silently reconciled.
    """
    end = end or date.today()
    stamps = pd.date_range(start=start, end=end, freq=freq)
    if len(stamps) == 0 or stamps[-1].date() < end:
        stamps = stamps.append(pd.DatetimeIndex([pd.Timestamp(end)]))

    written = 0
    skipped = 0
    read_latest = False
    for ts in stamps:
        as_of = ts.date()
        tickers = members_from_wiki(index_symbol, as_of)
        if not tickers:
            continue
        read_latest = read_latest or as_of == end

        # Only snapshot when the constituent set actually changed. An index
        # reconstitutes a few times a year, so a daily pull would otherwise
        # write ~500 identical rows a day — roughly 180k rows a year saying
        # nothing. Resolution is unaffected: members_asof takes the most
        # recent snapshot at or before a date, and the most recent *change* is
        # exactly the state on that date.
        if not _membership_changed(index_symbol, 'wiki_revision', as_of, tickers):
            skipped += 1
            continue

        written += db.upsert(db.index_members, [{
            'index_symbol': index_symbol, 'ticker': t, 'as_of': as_of,
            'source': 'wiki_revision', 'confidence': 0.9, 'weight': None,
        } for t in tickers])
        log.info('%s @ %s -> %d members (changed)', index_symbol, as_of,
                 len(tickers))

    if skipped:
        log.info('%s: %d snapshot(s) unchanged, not stored', index_symbol,
                 skipped)

    filed = nport_holdings(index_symbol)
    nport = _without_stored_duplicates(index_symbol, filed)
    if not nport.empty:
        written += db.upsert(db.index_members, [
            {k: v for k, v in r.items() if k != 'period_end'}
            for r in nport.to_dict('records')
        ])
        log.info('%s N-PORT -> %d holding rows', index_symbol, len(nport))

    # Reading nothing is a failure, not "unchanged". Recorded as a success,
    # it kept the Dow's list at its 2026-08-10 snapshot for four months with
    # nothing to say the refresh had stopped confirming it.
    if wiki_pages(index_symbol):
        unread = None if read_latest else (
            f'no constituents list readable on Wikipedia for {end} '
            f'(tried {", ".join(wiki_pages(index_symbol))})')
    else:
        unread = None if not filed.empty else (
            f'no N-PORT holdings readable for {index_symbol}')
    if unread:
        db.record_ingest('members', index_symbol, error=unread)
        raise MembershipUnreadable(unread)

    db.record_ingest('members', index_symbol, rows=written)
    return written


def _without_stored_duplicates(index_symbol: str, nport: pd.DataFrame) -> pd.DataFrame:
    """
    Drop re-parsed holdings that a stored snapshot already holds by another ticker.

    Every ingest re-parses the recent filings, and the name map moves with
    renames: "Equity Residential" was EQR when its snapshots were stored and
    maps to VMRK (Vivmark Residential) now. Upserting the new answer beside
    the stored one put the company in 27 snapshots twice. A stored row
    describes the snapshot in the symbols of its day, and current_symbol
    maps them to today's, so it wins. The same holding is recognised by its
    current symbol or by a weight equal to twelve digits.
    """
    if nport.empty:
        return nport
    stored = db.read_sql(
        "SELECT ticker, as_of, weight FROM index_members "
        "WHERE index_symbol = :i AND source = 'nport'", {'i': index_symbol})
    if stored.empty:
        return nport
    stored['as_of'] = pd.to_datetime(stored['as_of']).dt.date
    seen: dict = {}
    for r in stored.itertuples():
        snap = seen.setdefault(r.as_of, {'tickers': set(), 'symbols': set(), 'weights': []})
        snap['tickers'].add(r.ticker)
        snap['symbols'].add(current_symbol(r.ticker))
        if r.weight is not None and np.isfinite(r.weight):
            snap['weights'].append(r.weight)

    def duplicate(r) -> bool:
        snap = seen.get(r.as_of)
        if snap is None or r.ticker in snap['tickers']:
            return False
        if current_symbol(r.ticker) in snap['symbols']:
            return True
        w = r.weight
        return w is not None and np.isfinite(w) and any(
            abs(w - x) <= 1e-12 * abs(w) for x in snap['weights'])

    dup = nport.apply(duplicate, axis=1)
    if dup.any():
        log.info('%s N-PORT: %d re-parsed holding(s) already stored under another '
                 'ticker, kept as stored', index_symbol, int(dup.sum()))
    return nport[~dup]


def members_asof(index_symbol: str, as_of: date | str,
                 source: str = 'auto') -> list[str]:
    """
    Constituents of `index_symbol` as knowable on `as_of` — the point-in-time
    read every caller should use.

    Takes the most recent snapshot at or before `as_of`. Because N-PORT rows
    are stamped with the filing date, respecting the ~2-month reporting lag
    falls out of the same comparison rather than needing a special case.

    `auto` enumerates from the Wikipedia revisions wherever the index has
    them, and from N-PORT only where it does not (QQQ, IWM). N-PORT is for
    validating and weighting: a filing describes holdings two months before
    the date it is stamped with, so as the newest snapshot it replaced a
    newer membership with an older one, and the holdings its names fail to
    match drop out. SPY's filing of 2026-11-25 (holdings at 09-30) made the
    S&P 500 479 names for the screens of Dec 5-8 — no McDonald's, Lowe's,
    TJX or Vertex, and none of October's additions.
    """
    as_of = pd.to_datetime(as_of).date()
    chosen_date, chosen_src = snapshot_of(index_symbol, as_of, source)
    if chosen_date is None:
        return []
    rows = db.read_sql("""
        SELECT DISTINCT ticker FROM index_members
        WHERE index_symbol = :idx AND as_of = :d AND source = :s
        ORDER BY ticker
    """, {'idx': index_symbol, 'd': str(chosen_date), 's': chosen_src})
    return sorted(current_symbols(rows['ticker'].tolist()))


def snapshot_of(index_symbol: str, as_of: date | str,
                source: str = 'auto') -> tuple[date | None, str | None]:
    """The (date, source) of the snapshot members_asof reads for `as_of`."""
    as_of = pd.to_datetime(as_of).date()
    if source == 'auto':
        has_wiki = db.read_sql(
            "SELECT 1 FROM index_members WHERE index_symbol = :idx "
            "AND source = 'wiki_revision' AND as_of <= :ts LIMIT 1",
            {'idx': index_symbol, 'ts': as_of.isoformat()})
        source = 'wiki_revision' if not has_wiki.empty else 'nport'
    src_clause = 'AND source = :src'
    params = {'idx': index_symbol, 'ts': as_of.isoformat(), 'src': source}

    snap = db.read_sql(f"""
        SELECT as_of, source FROM index_members
        WHERE index_symbol = :idx AND as_of <= :ts {src_clause}
        ORDER BY as_of DESC LIMIT 1
    """, params)
    if snap.empty:
        return None, None
    return pd.to_datetime(snap.iloc[0]['as_of']).date(), snap.iloc[0]['source']


# 8-K items that together mean the company was taken over and its shares
# delisted: change in control (5.01) and notice of delisting (3.01). AES and
# Bio-Techne filed both on 2026-12-02, the day after their last session.
ACQUIRED_ITEMS = ('3.01', '5.01')


def staleness(index_symbol: str, as_of: date | None = None) -> list[dict]:
    """
    Signs that the stored membership of `index_symbol` is out of date on `as_of`.

    Each is {'kind', 'ticker', 'detail'}; empty when the list is current.
      refresh   the list was not confirmed against its source within
                MEMBERS_MAX_AGE_DAYS, or the last refresh failed
      acquired  a member filed an 8-K reporting a change in control and a
                delisting notice after the snapshot was taken
      stopped   a member has had no bar for PRICE_STALE_SESSIONS sessions
                while the index's ETF has. Only names the routine prices every
                day (QUANT_INDEX members): the Russell 2000's are not priced,
                and 38 with a few bars from August read as delisted.
    A membership list that is behind keeps companies that no longer trade
    and misses the ones that replaced them, in every screen of the day.
    """
    from core import market_calendar as MC
    as_of = as_of or date.today()
    out: list[dict] = []

    log_row = db.read_sql(
        "SELECT last_success, last_error FROM ingest_log "
        "WHERE source = 'members' AND key = :k", {'k': index_symbol},
        parse_dates=['last_success'])
    error = None if log_row.empty else log_row['last_error'].iloc[0]
    failing = f' — refresh failing: {error}' if isinstance(error, str) and error else ''
    if log_row.empty or pd.isna(log_row['last_success'].iloc[0]):
        out.append({'kind': 'refresh', 'ticker': index_symbol,
                    'detail': 'never confirmed against its source' + failing})
    else:
        # Stored in UTC; the day ends in New York. Compared as dates, a
        # refresh at 19:00 ET was already "tomorrow" and looked a day newer.
        seen = log_row['last_success'].iloc[0].to_pydatetime()
        day_end = (datetime.combine(as_of, datetime.max.time(), ZoneInfo(config.QUANT_TZ))
                   .astimezone(timezone.utc).replace(tzinfo=None))
        if day_end - seen > timedelta(days=config.MEMBERS_MAX_AGE_DAYS):
            out.append({'kind': 'refresh', 'ticker': index_symbol,
                        'detail': f'last confirmed {seen:%Y-%m-%d}' + failing})
        elif failing:
            out.append({'kind': 'refresh', 'ticker': index_symbol,
                        'detail': f'last refresh failed: {error}'})

    snap, _src = snapshot_of(index_symbol, as_of)
    names = members_asof(index_symbol, as_of)
    if snap is None or not names:
        return out
    ph = ','.join(f':t{i}' for i in range(len(names)))
    params = {f't{i}': t for i, t in enumerate(names)}

    item_clause = ' AND '.join(f"items LIKE '%{i}%'" for i in ACQUIRED_ITEMS)
    gone = db.read_sql(
        f"SELECT ticker, MIN(filing_date) AS filed FROM sec_filings "
        f"WHERE ticker IN ({ph}) AND form LIKE '8-K%' AND {item_clause} "
        f"AND filing_date > :snap AND filing_date <= :asof GROUP BY ticker",
        {**params, 'snap': str(snap), 'asof': str(as_of)})
    for r in gone.itertuples():
        out.append({'kind': 'acquired', 'ticker': r.ticker,
                    'detail': f'change-of-control and delisting 8-K filed '
                              f'{str(r.filed)[:10]}, after the {snap} list'})

    priced = (set(names) if index_symbol == config.QUANT_INDEX
              else set(names) & set(members_asof(config.QUANT_INDEX, as_of)))
    if not priced:
        return out
    ph = ','.join(f':p{i}' for i in range(len(priced)))
    params = {f'p{i}': t for i, t in enumerate(sorted(priced))}
    etf = db.read_sql('SELECT MAX(date) AS d FROM prices WHERE ticker = :t AND date <= :a',
                      {'t': index_symbol, 'a': str(as_of)})
    if etf.empty or pd.isna(etf['d'].iloc[0]):
        return out
    cutoff = pd.to_datetime(etf['d'].iloc[0]).date()
    for _ in range(config.PRICE_STALE_SESSIONS - 1):
        cutoff = MC.previous_trading_day(cutoff)
    last = db.read_sql(
        f"SELECT ticker, MAX(date) AS d FROM prices WHERE ticker IN ({ph}) "
        f"AND date <= :a GROUP BY ticker HAVING MAX(date) < :c",
        {**params, 'a': str(as_of), 'c': str(cutoff)})
    flagged = {o['ticker'] for o in out}
    for r in last.itertuples():
        if r.ticker not in flagged:
            out.append({'kind': 'stopped', 'ticker': r.ticker,
                        'detail': f'no bar since {str(r.d)[:10]}'})
    return out


def compare_sources(index_symbol: str, as_of: date | str) -> dict:
    """
    Cross-validate the crowd-sourced spine against the ETF's own filing.

    Surfaced in the Data tab: disagreement is information, so it is reported
    rather than resolved behind the scenes.
    """
    wiki = set(members_asof(index_symbol, as_of, source='wiki_revision'))
    nport = set(members_asof(index_symbol, as_of, source='nport'))
    if not wiki or not nport:
        return {'comparable': False, 'wiki_n': len(wiki), 'nport_n': len(nport)}

    both = wiki & nport
    return {
        'comparable': True,
        'wiki_n': len(wiki), 'nport_n': len(nport),
        'agree_n': len(both),
        'agreement_pct': round(100 * len(both) / max(len(wiki | nport), 1), 1),
        'wiki_only': sorted(wiki - nport)[:25],
        'nport_only': sorted(nport - wiki)[:25],
    }


def latest_members(index_symbol: str) -> list[str]:
    """Today's constituents, fetching and storing them if absent."""
    today = date.today()
    existing = members_asof(index_symbol, today)
    if existing:
        return existing

    tickers = members_from_wiki(index_symbol, today)
    if tickers:
        db.upsert(db.index_members, [{
            'index_symbol': index_symbol, 'ticker': t, 'as_of': today,
            'source': 'wiki_revision', 'confidence': 0.9, 'weight': None,
        } for t in tickers])
    return tickers


def coverage(index_symbol: str) -> pd.DataFrame:
    """Snapshot dates held per source — for the Data tab."""
    return db.read_sql("""
        SELECT source, COUNT(DISTINCT as_of) AS snapshots,
               MIN(as_of) AS earliest, MAX(as_of) AS latest,
               COUNT(*) AS rows
        FROM index_members WHERE index_symbol = :idx
        GROUP BY source ORDER BY source
    """, {'idx': index_symbol})
