"""
SEC EDGAR provider — point-in-time fundamentals, corporate events, insiders.

This is the backbone of the whole system. Every fact EDGAR returns carries a
`filed` date, which is what makes honest backtesting possible: we can ask what
was *knowable* on a given day rather than what was ultimately true.

Three streams:
  companyfacts  XBRL financial facts -> sec_facts (one row per concept /
                period / filing, so restatements accumulate rather than
                overwrite)
  submissions   filing index -> sec_filings + corporate_events. 8-K item codes
                are already structured, so corporate events need no NLP.
  Form 4        insider transactions -> insider_txns

No API key. SEC asks for a descriptive User-Agent and throttles at 10 req/s;
core.http handles both.
"""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta

import numpy as np
import pandas as pd
from lxml import etree

import config
from core import db, http

log = logging.getLogger(__name__)

FACTS_URL = 'https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json'
SUBS_URL = 'https://data.sec.gov/submissions/CIK{cik}.json'
ARCHIVE = 'https://www.sec.gov/Archives/edgar/data/{cik}/{acc}'

# Reverse lookup: XBRL tag -> our concept name, per namespace.
_TAG_TO_CONCEPT = {
    tag: concept
    for concept, tags in config.SEC_TAG_MAP.items()
    for tag in tags
}
_DEI_TAG_TO_CONCEPT = {
    tag: concept
    for concept, tags in config.SEC_DEI_TAG_MAP.items()
    for tag in tags
}
NAMESPACES = (('us-gaap', _TAG_TO_CONCEPT), ('dei', _DEI_TAG_TO_CONCEPT))


# ─────────────────────────────────────────────
# TICKER <-> CIK
# ─────────────────────────────────────────────

_cik_cache: dict[str, str] | None = None


def ticker_cik_map() -> dict[str, str]:
    """Ticker -> zero-padded 10-digit CIK, from the SEC's own file."""
    global _cik_cache
    if _cik_cache is not None:
        return _cik_cache

    payload = http.fetch_json('https://www.sec.gov/files/company_tickers.json',
                              category='members', ttl=60 * 60 * 24 * 7)
    out: dict[str, str] = {}
    if payload:
        for row in payload.values():
            tk = str(row.get('ticker', '')).upper().replace('.', '-')
            if tk:
                out[tk] = str(row['cik_str']).zfill(10)
    _cik_cache = out
    log.info('CIK map: %d tickers', len(out))
    return out


def cik_for(ticker: str) -> str | None:
    """The CIK currently registered against this ticker."""
    return ticker_cik_map().get(str(ticker).upper().replace('.', '-'))


_lineage_cache: dict[str, list[str]] = {}
_CIK_RE = re.compile(r'CIK=(\d{10})')


# A predecessor stops reporting when its successor starts: Bunge's old CIK
# filed its last 10-Q in October 2023 and the new one its first a month later.
# A CIK still reporting years into the current registrant's history is a
# different company that once used the ticker. Physicians Realty filed as DOC
# until its 2024 merger into Healthpeak, which then took the ticker, and the
# union put two REITs' share counts in one series.
LINEAGE_OVERLAP_DAYS = 365
_REPORT_FORMS = ('10-K', '10-Q', '20-F', '40-F')


def _report_span(cik: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """First and last periodic report this CIK filed, from its submissions."""
    recent = ((_submissions(cik) or {}).get('filings') or {}).get('recent') or {}
    dates = [d for f, d in zip(recent.get('form', []), recent.get('filingDate', []))
             if str(f).split('/')[0] in _REPORT_FORMS]
    if not dates:
        return None
    ds = pd.to_datetime(dates)
    return ds.min(), ds.max()


def _is_predecessor(cik: str, primary: str, ticker: str) -> bool:
    """True unless `cik` kept reporting well into `primary`'s own history."""
    old, new = _report_span(cik), _report_span(primary)
    if old is None or new is None:
        return True                   # cannot tell; keep the history
    if old[1] <= new[0] + pd.Timedelta(days=LINEAGE_OVERLAP_DAYS):
        return True
    log.warning('%s: CIK %s reported until %s, years into CIK %s (from %s) — '
                'a different company that once used the ticker; excluded',
                ticker, cik, old[1].date(), primary, new[0].date())
    return False


def cik_lineage(ticker: str) -> list[str]:
    """
    Every CIK that has filed under this ticker, newest registrant first.

    A single CIK is not enough. When a company reorganizes under a holding
    company it becomes a *successor issuer*: a brand-new CIK takes over the
    ticker while the entire filing history stays behind on the old one.
    ExxonMobil did exactly this in July 2026 — `company_tickers.json` maps XOM
    to CIK 2115436 ("ExxonMobil Holdings Corp", 28 filings, 5 weeks old),
    while CIK 34088 ("EXXON MOBIL CORP") holds a thousand filings of history.
    Trusting the ticker file alone silently reduced XOM to 56 facts and made
    every fundamental NaN.

    The two sources disagree usefully: `company_tickers.json` knows who files
    *today*, and EDGAR's company browse knows who holds the *history*. We take
    the union and let the point-in-time gate pick the right row per date.
    """
    key = str(ticker).upper().replace('.', '-')
    if key in _lineage_cache:
        return _lineage_cache[key]

    ciks: list[str] = []
    primary = cik_for(key)
    if primary:
        ciks.append(primary)

    # EDGAR answers HTTP 400 unless `count` is one of 10, 20, ... 100, 500;
    # `count=1` was accepted until late November 2026, then failed every call.
    atom = http.fetch_text(
        'https://www.sec.gov/cgi-bin/browse-edgar', category='lineage',
        ttl=60 * 60 * 24 * 90,
        params={'action': 'getcompany', 'CIK': key, 'type': '10-K',
                'dateb': '', 'owner': 'include', 'count': '10', 'output': 'atom'},
    )
    if atom:
        for found in _CIK_RE.findall(atom):
            if found not in ciks:
                ciks.append(found)
    if primary and len(ciks) > 1:
        ciks = [primary] + [c for c in ciks[1:]
                            if _is_predecessor(c, primary, key)]

    if len(ciks) > 1:
        log.info('%s spans %d CIKs (successor-issuer reorg): %s',
                 key, len(ciks), ciks)

    _lineage_cache[key] = ciks
    return ciks


# ─────────────────────────────────────────────
# COMPANYFACTS -> POINT-IN-TIME FACTS
# ─────────────────────────────────────────────

def _fact_rows(cik: str, ticker: str, payload: dict) -> list[dict]:
    """
    Flatten companyfacts into rows, keeping only the concepts we model.

    Both `start` and `end` are preserved. That matters: AAPL's FY2026 Q3
    NetIncomeLoss returns two facts sharing an end date of 2026-06-27 —
    29,789M for the quarter and 101,464M for the nine months to date. Without
    the span you cannot tell them apart, and every TTM figure built on them
    would be wrong.
    """
    facts_by_ns = payload.get('facts') or {}
    rows: list[dict] = []

    for namespace, tag_map in NAMESPACES:
        node_set = facts_by_ns.get(namespace) or {}
        for tag, concept in tag_map.items():
            node = node_set.get(tag)
            if not node:
                continue
            for unit, facts in (node.get('units') or {}).items():
                for f in facts:
                    end = f.get('end')
                    filed = f.get('filed')
                    val = f.get('val')
                    if not end or not filed or val is None:
                        continue
                    rows.append({
                        'cik': cik, 'tag': tag, 'unit': unit,
                        'period_start': _d(f.get('start')) or _d(end),
                        'period_end': _d(end),
                        'filed': _d(filed),
                        'form': f.get('form') or '',
                        'ticker': ticker, 'concept': concept,
                        'fy': f.get('fy'), 'fp': f.get('fp'),
                        'val': float(val),
                    })
    return rows


def _d(s):
    if not s:
        return None
    try:
        return pd.to_datetime(s).date()
    except (ValueError, TypeError):
        return None


def update_facts(tickers: list[str]) -> int:
    """
    Download and store XBRL facts for each ticker.

    Fetches every CIK in the ticker's lineage, so a company that reorganized
    under a new holding company keeps its pre-reorg history.
    """
    jobs: list[tuple[str, str]] = []
    missing: list[str] = []
    for t in sorted(set(tickers)):
        ciks = cik_lineage(t)
        if not ciks:
            missing.append(t)
            continue
        jobs.extend((t, c) for c in ciks)

    if missing:
        log.info('no CIK for %d tickers (likely non-US): %s',
                 len(missing), missing[:8])

    written = 0
    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
        futures = {
            pool.submit(http.fetch_json, FACTS_URL.format(cik=cik),
                        category='sec_facts'): (t, cik)
            for t, cik in jobs
        }
        for fut in as_completed(futures):
            ticker, cik = futures[fut]
            try:
                payload = fut.result()
            except Exception as exc:              # noqa: BLE001
                log.warning('companyfacts failed for %s: %s', ticker, exc)
                db.record_ingest('sec_facts', ticker, error=str(exc)[:200])
                continue
            if not payload:
                continue
            rows = _fact_rows(cik, ticker, payload)
            if rows:
                written += db.upsert(db.sec_facts, rows)
                db.record_ingest('sec_facts', f'{ticker}:{cik}', rows=len(rows))
                log.info('facts %s (CIK %s): %d rows', ticker, cik, len(rows))

    return written


# ─────────────────────────────────────────────
# SUBMISSIONS -> FILINGS + 8-K CORPORATE EVENTS
# ─────────────────────────────────────────────

def _submissions(cik: str) -> dict | None:
    return http.fetch_json(SUBS_URL.format(cik=cik), category='submissions')


def update_securities(tickers: list[str]) -> int:
    """
    Populate the securities table (name, sector, industry, exchange, country)
    from SEC submissions.

    Deliberately not sourced from yfinance `.info`: that endpoint is the most
    heavily rate-limited provider in the stack and returned nothing during this
    project's first full ingest, which left every name classified "Unknown" and
    silently collapsed the sector-relative z-scores into a single bucket. SEC
    submissions cost a request we already make and never throttle.
    """
    from data.classify import industry_from_description, sector_from_sic

    rows = []
    jobs = [(t, cik_lineage(t)) for t in sorted(set(tickers))]

    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
        futures = {}
        for ticker, ciks in jobs:
            if not ciks:
                continue
            # The first CIK is the current registrant and carries today's
            # classification; later ones are predecessors.
            futures[pool.submit(_submissions, ciks[0])] = (ticker, ciks[0])

        for fut in as_completed(futures):
            ticker, cik = futures[fut]
            payload = fut.result()
            if not payload:
                continue

            addresses = payload.get('addresses') or {}
            business = addresses.get('business') or {}
            exchanges = payload.get('exchanges') or []

            rows.append({
                'ticker': ticker, 'cik': cik,
                'name': payload.get('name') or ticker,
                'sector': sector_from_sic(payload.get('sic')),
                'industry': industry_from_description(payload.get('sicDescription')),
                'exchange': exchanges[0] if exchanges else None,
                'country': business.get('country') or 'US',
                'is_adr': 0,
                'former_names': '|'.join(
                    f['name'] for f in payload.get('formerNames') or []
                    if f.get('name')) or None,
                'first_seen': date.today(),
                'last_updated': pd.Timestamp.utcnow().to_pydatetime().replace(tzinfo=None),
            })

    n = db.upsert(db.securities, rows)
    log.info('securities: classified %d names from SEC SIC codes', n)
    db.record_ingest('securities', str(date.today()), rows=n)
    return n


def update_filings(tickers: list[str], forms: tuple[str, ...] =
                   ('8-K', '10-K', '10-Q', '4')) -> int:
    """
    Store the filing index and derive corporate events from 8-K item codes.

    The SEC has already classified these, so an executive departure or a
    restructuring charge is a lookup rather than an NLP problem.
    """
    jobs = [(t, c) for t in sorted(set(tickers)) for c in cik_lineage(t)]
    written = 0

    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
        futures = {pool.submit(_submissions, cik): (t, cik) for t, cik in jobs}
        for fut in as_completed(futures):
            ticker, cik = futures[fut]
            payload = fut.result()
            if not payload:
                continue

            recent = (payload.get('filings') or {}).get('recent') or {}
            n = len(recent.get('accessionNumber', []))
            if not n:
                continue

            filing_rows, event_rows = [], []
            for i in range(n):
                form = recent['form'][i]
                if forms and not any(form == f or form.startswith(f + '/')
                                     for f in forms):
                    continue

                acc = recent['accessionNumber'][i]
                filed = _d(recent['filingDate'][i])
                items = (recent.get('items') or [''] * n)[i] or ''

                filing_rows.append({
                    'accession': acc, 'cik': cik, 'ticker': ticker,
                    'form': form, 'items': items, 'filing_date': filed,
                    'report_date': _d((recent.get('reportDate') or [''] * n)[i]),
                    'primary_doc': (recent.get('primaryDocument') or [''] * n)[i],
                })

                # Original 8-Ks only. An 8-K/A amends a filing already counted;
                # deriving events from it made an amended results release
                # weeks later look like a second earnings announcement.
                if form == '8-K' and items:
                    for code in {c.strip() for c in items.split(',') if c.strip()}:
                        mapped = config.EIGHTK_ITEMS.get(code)
                        if not mapped:
                            continue
                        category, subtype = mapped
                        event_rows.append({
                            'ticker': ticker, 'filed': filed, 'accession': acc,
                            'item_code': code, 'category': category,
                            'subtype': subtype, 'detail': None,
                        })

            if filing_rows:
                written += db.upsert(db.sec_filings, filing_rows)
            if event_rows:
                db.upsert(db.corporate_events, event_rows)
            db.record_ingest('filings', ticker, rows=len(filing_rows))
            log.info('filings %s: %d filings, %d events',
                     ticker, len(filing_rows), len(event_rows))

    return written


# ─────────────────────────────────────────────
# FORM 4 -> INSIDER TRANSACTIONS
# ─────────────────────────────────────────────

F4_NS_STRIP = re.compile(r'\sxmlns="[^"]+"')
_XSL_PREFIX = re.compile(r'^xsl[^/]*/', re.I)


def _raw_form_doc(primary_doc: str | None) -> str:
    """
    Strip EDGAR's XSL rendering prefix to reach the machine-readable filing.

    A Form 4's `primaryDocument` is reported as `xslF345X06/form4.xml`, which
    is the *styled HTML view* — fetching it returns a `<!DOCTYPE html>` page
    that no XML parser will accept. The raw XML sits at the same accession
    path with the prefix removed.
    """
    doc = str(primary_doc or 'form4.xml')
    return _XSL_PREFIX.sub('', doc)


# Bump when _parse_form4 changes what it stores. Rows written by an older
# version are re-parsed from the cached filing on the next insider sync.
INSIDER_PARSE_VERSION = 2

_TRUE = {'1', 'true', 'y', 'yes'}

# Footnote / remarks language marking a transaction as plan mechanics rather
# than a decision. Qualified ESPP purchases are exempt from Section 16
# reporting, but non-qualified plans, dividend reinvestment, 401(k) and
# deferred-compensation purchases, and sell-to-cover sales do appear — coded
# P or S — and say what they are in a footnote.
_PLAN_PATTERNS = re.compile(
    r'employee stock purchase|\bespp\b|dividend reinvest|\bdrip\b|401\s*\(?k\)?'
    r'|deferred compensation|sell[- ]to[- ]cover|sold to cover'
    r'|(?:satisfy|cover)\w*\s+(?:the\s+)?(?:\w+\s+)?tax\s+withholding',
    re.I)
_PLAN_10B51 = re.compile(r'10b5\s*-\s*1', re.I)


def _is_true(v: str | None) -> bool:
    return (v or '').strip().lower() in _TRUE


def _parse_form4(raw: bytes, ticker: str, cik: str, acc: str,
                 filed: date) -> list[dict]:
    """
    Extract non-derivative transactions from a Form 4 ownership document.

    Beyond reading the table, four things decide whether a row means what the
    insider factor assumes it means:

      * **Issuer.** A company's EDGAR submissions also list Form 4s it filed
        as a *reporting owner* of another company — a 10% holder's purchases
        of someone else's stock. Those are dropped unless the issuer CIK is
        this filing's company.
      * **Rule 10b5-1.** Since April 2023 the form carries a checkbox
        (`aff10b5One`, written 0/1 or true/false) for trades under a
        pre-arranged plan. Scheduled months ahead, they say nothing about
        today; the remarks and footnotes are also read, since the box is one
        per form and older forms only say so in text. Flag `10b5-1`.
      * **Plan mechanics.** Footnotes identifying ESPP, DRIP, 401(k),
        deferred-comp or sell-to-cover rows. Flag `plan`.
      * **Exercise sales.** An S on the same day as an M (option exercise)
        in the same filing is the cashless leg of the exercise. Flag
        `exercise`.

    Rows sharing (insider, date, code, direction) are summed. A sale executed
    in several lots is reported as several rows at different prices, and the
    table's key would otherwise keep only the last lot.
    """
    try:
        text = raw.decode('utf-8', errors='replace')
        text = F4_NS_STRIP.sub('', text, count=1)   # Form 4 namespacing is inconsistent
        root = etree.fromstring(text.encode('utf-8'))
    except (etree.XMLSyntaxError, ValueError):
        return []

    issuer_cik = (root.findtext('.//issuer/issuerCik') or '').strip()
    if issuer_cik and cik and issuer_cik.isdigit() and str(cik).strip().isdigit() \
            and int(issuer_cik) != int(cik):
        return []                                  # filed as owner of another issuer

    owner = root.findtext('.//reportingOwnerId/rptOwnerName') or 'unknown'
    roles = []
    for tag, label in (('isDirector', 'Director'), ('isOfficer', 'Officer'),
                       ('isTenPercentOwner', '10% Owner')):
        if _is_true(root.findtext(f'.//reportingOwnerRelationship/{tag}')):
            roles.append(label)
    title = root.findtext('.//reportingOwnerRelationship/officerTitle')
    if title:
        roles.append(title.strip())

    footnotes = {fn.get('id'): ' '.join(fn.itertext())
                 for fn in root.findall('.//footnotes/footnote')}
    remarks = root.findtext('.//remarks') or ''
    form_flags = set()
    if _is_true(root.findtext('.//aff10b5One')) or _PLAN_10B51.search(remarks):
        form_flags.add('10b5-1')

    parsed = []
    for order, txn in enumerate(root.findall('.//nonDerivativeTransaction')):
        code = (txn.findtext('.//transactionCoding/transactionCode') or '').strip()
        if not code:
            continue
        txn_date = _d(txn.findtext('.//transactionDate/value')) or filed
        shares = _num(txn.findtext('.//transactionShares/value'))
        price = _num(txn.findtext('.//transactionPricePerShare/value'))
        acq_disp = (txn.findtext('.//transactionAcquiredDisposedCode/value') or '').strip()
        post_txn = _num(txn.findtext(
            './/postTransactionAmounts/sharesOwnedFollowingTransaction/value'))
        if shares is not None and acq_disp == 'D':
            shares = -abs(shares)

        flags = set(form_flags)
        notes = ' '.join(footnotes.get(ref.get('id'), '')
                         for ref in txn.iter('footnoteId'))
        if _PLAN_10B51.search(notes):
            flags.add('10b5-1')
        if _PLAN_PATTERNS.search(notes):
            flags.add('plan')
        parsed.append({'order': order, 'code': code, 'date': txn_date,
                       'dir': acq_disp, 'shares': shares, 'price': price,
                       'post': post_txn, 'flags': flags})

    exercise_days = {p['date'] for p in parsed if p['code'] == 'M'}
    merged: dict[tuple, dict] = {}
    for p in parsed:
        if p['code'] == 'S' and p['date'] in exercise_days:
            p['flags'].add('exercise')
        key = (p['date'], p['code'], p['dir'])
        m = merged.setdefault(key, {'shares': None, 'value': None, 'post': None,
                                    'flags': set(), 'last': -1})
        if p['shares'] is not None:
            m['shares'] = (m['shares'] or 0.0) + p['shares']
            if p['price']:
                m['value'] = (m['value'] or 0.0) + abs(p['shares']) * p['price']
        if p['order'] > m['last']:
            m['last'], m['post'] = p['order'], p['post']
        m['flags'] |= p['flags']

    rows = []
    for (txn_date, code, _dir), m in merged.items():
        shares, value = m['shares'], m['value']
        price = (value / abs(shares)) if (value and shares) else None
        rows.append({
            'accession': acc, 'ticker': ticker, 'insider': owner[:120],
            'txn_date': txn_date, 'txn_code': code,
            'cik': cik, 'filed': filed, 'role': ', '.join(roles)[:120] or None,
            'shares': shares, 'price': price, 'value': value,
            'post_txn_shares': m['post'],
            'flags': ','.join(sorted(m['flags'])) or None,
            'parse_version': INSIDER_PARSE_VERSION,
        })
    return rows


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def update_insiders(tickers: list[str], lookback_days: int = 1460,
                    max_per_ticker: int = 250) -> int:
    """
    Parse recent Form 4 filings into individual transactions.

    Bounded deliberately: AAPL alone has 587 Form 4s on file, so an unbounded
    backfill across a large universe would be tens of thousands of requests.
    The window covers the horizon the insider factor uses: 180 days of
    trades, classified against the three prior years (routine vs.
    opportunistic), so four years in all. Filings parsed by an older parser
    version are re-parsed from the HTTP cache — no network — and their old
    rows replaced, so a parser fix reaches stored history.
    """
    cutoff = date.today() - timedelta(days=lookback_days)
    written = 0

    for ticker in sorted(set(tickers)):
        if not cik_lineage(ticker):
            continue

        # Join back to the filing's own CIK: Form 4s for a company that
        # reorganized are split across the lineage.
        pending = db.read_sql("""
            SELECT accession, filing_date, primary_doc, cik FROM sec_filings
            WHERE ticker = :t AND form = '4' AND filing_date >= :c
            ORDER BY filing_date DESC LIMIT :n
        """, {'t': ticker, 'c': str(cutoff), 'n': max_per_ticker})
        if pending.empty:
            continue

        stored = db.read_sql(
            'SELECT accession, MIN(COALESCE(parse_version, 0)) AS v '
            'FROM insider_txns WHERE ticker = :t GROUP BY accession',
            {'t': ticker})
        done = set(stored.loc[stored['v'] >= INSIDER_PARSE_VERSION, 'accession'])
        stale = set(stored['accession']) - done

        jobs = [r for _i, r in pending.iterrows() if r['accession'] not in done]
        if not jobs:
            continue

        rows: list[dict] = []
        with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as pool:
            futures = {}
            for r in jobs:
                acc_clean = r['accession'].replace('-', '')
                url = (ARCHIVE.format(cik=int(r['cik']), acc=acc_clean)
                       + '/' + _raw_form_doc(r['primary_doc']))
                futures[pool.submit(http.fetch, url, category='submissions',
                                    ttl=-1)] = r
            for fut in as_completed(futures):
                r = futures[fut]
                raw = fut.result()
                if not raw:
                    continue
                rows.extend(_parse_form4(
                    raw, ticker, r['cik'], r['accession'],
                    pd.to_datetime(r['filing_date']).date()))

        redo = [r['accession'] for r in jobs if r['accession'] in stale]
        with db.connect() as conn:
            if redo:
                # Replace, not merge: a re-parse can legitimately produce
                # fewer rows (summed lots) or none (another issuer's filing).
                ph = ','.join(f':a{i}' for i in range(len(redo)))
                conn.execute(db.text(
                    f'DELETE FROM insider_txns WHERE ticker = :t AND accession IN ({ph})'),
                    {'t': ticker, **{f'a{i}': a for i, a in enumerate(redo)}})
            if rows:
                written += db.upsert(db.insider_txns, rows, conn=conn)
        if rows:
            log.info('insiders %s: %d transactions from %d filings (%d re-parsed)',
                     ticker, len(rows), len(jobs), len(redo))
        db.record_ingest('insiders', ticker, rows=len(rows))

    return written


# ─────────────────────────────────────────────
# READS  (point-in-time gated)
# ─────────────────────────────────────────────

def facts_asof(tickers: list[str], as_of: date | str,
               concepts: list[str] | None = None) -> pd.DataFrame:
    """
    Every fact knowable at `as_of`.

    Filters on `filed`, never `period_end` — the gap between them is real
    (AAPL's Q3 ending 2026-06-27 was not public until 2026-07-31) and ignoring
    it is the most common way a backtest silently cheats.
    """
    if not tickers:
        return pd.DataFrame()

    ph = ','.join(f':t{i}' for i in range(len(tickers)))
    params: dict = {f't{i}': t for i, t in enumerate(tickers)}
    params['ts'] = str(pd.to_datetime(as_of).date())

    clause = ''
    if concepts:
        cph = ','.join(f':c{i}' for i in range(len(concepts)))
        params.update({f'c{i}': c for i, c in enumerate(concepts)})
        clause = f'AND concept IN ({cph})'

    return _read_lean(f"""
        SELECT ticker, concept, tag, unit, period_start, period_end,
               filed, form, fy, fp, val
        FROM sec_facts
        WHERE ticker IN ({ph}) AND filed <= :ts {clause}
        ORDER BY ticker, concept, period_end, filed
    """, params, parse_dates=['period_start', 'period_end', 'filed'],
        text_columns=('ticker', 'concept', 'tag', 'unit', 'form', 'fp'))


def _read_lean(sql: str, params: dict, parse_dates: list[str],
               text_columns: tuple[str, ...], chunk_rows: int = 200_000) -> pd.DataFrame:
    """
    A large, repetitive query result without the memory spike.

    Two million fact rows hold only a few thousand distinct strings (500
    tickers, ~100 concepts, a handful of forms), but the driver hands back a
    separate Python string for every cell: the S&P 500 frame took 0.8 GB and
    2 GB at the peak of loading it, which is what made the daily routine need
    2.5 GB. Reading in chunks bounds the peak, and pointing every equal value
    at one shared string shrinks the frame about fivefold. Values, dtypes and
    row order are exactly what a plain read returns.
    """
    import sys
    from sqlalchemy import text as _text

    pool: dict[str, str] = {}
    parts = []
    with db.get_engine().connect() as conn:
        for chunk in pd.read_sql(_text(sql), conn, params=params,
                                 parse_dates=parse_dates, chunksize=chunk_rows):
            for col in text_columns:
                if col not in chunk.columns:
                    continue
                codes, uniques = pd.factorize(chunk[col], use_na_sentinel=True)
                shared = np.empty(len(uniques) + 1, dtype=object)
                for i, u in enumerate(uniques):
                    shared[i] = pool.setdefault(u, sys.intern(u)) if isinstance(u, str) else u
                shared[-1] = None                       # code -1 → missing
                chunk[col] = shared[codes]
            parts.append(chunk)
    if not parts:
        return db.read_sql(sql, params, parse_dates=parse_dates)
    return pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]


def events_asof(tickers: list[str], as_of: date | str,
                lookback_days: int = 90) -> pd.DataFrame:
    """8-K corporate events filed in the window ending at `as_of`."""
    if not tickers:
        return pd.DataFrame()
    end = pd.to_datetime(as_of).date()
    start = end - timedelta(days=lookback_days)

    ph = ','.join(f':t{i}' for i in range(len(tickers)))
    params: dict = {f't{i}': t for i, t in enumerate(tickers)}
    params.update({'lo': str(start), 'hi': str(end)})

    return db.read_sql(f"""
        SELECT ticker, filed, item_code, category, subtype, accession
        FROM corporate_events
        WHERE ticker IN ({ph}) AND filed BETWEEN :lo AND :hi
        ORDER BY filed DESC
    """, params, parse_dates=['filed'])


FRAMES = ('https://data.sec.gov/api/xbrl/frames/dei/'
          'EntityCommonStockSharesOutstanding/shares/{frame}.json')


def _recent_frames(as_of: date, back: int = 4) -> list[str]:
    """Quarterly instant-frame identifiers, newest first."""
    q = pd.Timestamp(as_of).to_period('Q')
    return [f'CY{p.year}Q{p.quarter}I' for p in
            (q - i for i in range(back))]


def share_counts_via_frames(as_of: date | str | None = None,
                            back: int = 4) -> pd.DataFrame:
    """
    Cover-page share counts for the whole market, a few calls in total.

    The frames endpoint returns one concept for every filer in a period —
    3,386 companies in a single request — where companyfacts costs one request
    per ticker. Several quarters are merged because a filer appears in the
    frame matching its own fiscal calendar, not everyone's.

    Multi-class filers are absent by construction: their per-class counts are
    dimensioned facts, and no frame carries those. Berkshire's newest
    undimensioned count anywhere in SEC XBRL is from 2011.

    Returns (cik, ticker, shares, filed, frame), newest per CIK.
    """
    as_of = pd.to_datetime(as_of or date.today()).date()
    rows: list[dict] = []
    for frame in _recent_frames(as_of, back):
        payload = http.fetch_json(FRAMES.format(frame=frame),
                                  category='submissions', ttl=6 * 3600)
        for r in (payload or {}).get('data', []):
            val, cik = r.get('val'), r.get('cik')
            if not val or cik is None:
                continue
            rows.append({'cik': f'{int(cik):010d}', 'shares': float(val),
                         'frame': frame, 'end': r.get('end'),
                         'accession': r.get('accn')})

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df['end'] = pd.to_datetime(df['end'], errors='coerce')
    # Newest observation per filer across the frames pulled.
    df = (df.sort_values('end').drop_duplicates('cik', keep='last')
            .reset_index(drop=True))

    known = db.read_sql('SELECT ticker, cik FROM securities WHERE cik IS NOT NULL')
    if known.empty:
        return df
    known['cik'] = known['cik'].astype(str).str.zfill(10)
    return df.merge(known, on='cik', how='inner')


def update_share_counts(as_of: date | str | None = None) -> int:
    """
    Refresh cover-page share counts for the whole market via frames.

    Four HTTP calls cover ~450 of the S&P 500, against one call per ticker
    through companyfacts. Rows are written into sec_facts under the same
    concept the per-ticker path uses, so every downstream read, cache key and
    point-in-time gate works unchanged.

    A frame row carries an accession but no filing date, and a point-in-time
    read needs one — so the accession is joined to sec_filings. Rows whose
    filing we have not indexed are skipped rather than given an estimated
    date: a guessed `filed` is exactly the kind of quiet fiction the rest of
    this pipeline exists to avoid.
    """
    df = share_counts_via_frames(as_of)
    if df.empty:
        return 0

    filings = db.read_sql(
        'SELECT accession, filing_date FROM sec_filings WHERE filing_date IS NOT NULL',
        parse_dates=['filing_date'])
    if filings.empty:
        log.info('share counts: no indexed filings to date them against')
        return 0

    merged = df.merge(filings, on='accession', how='inner')
    if merged.empty:
        return 0

    rows = [{
        'cik': r['cik'], 'tag': 'EntityCommonStockSharesOutstanding',
        'unit': 'shares',
        'period_start': r['end'].date(), 'period_end': r['end'].date(),
        'filed': r['filing_date'].date(), 'form': 'FRAME',
        'ticker': r['ticker'], 'concept': 'shares_outstanding',
        'fy': None, 'fp': None, 'val': float(r['shares']),
    } for _i, r in merged.iterrows()]

    written = db.upsert(db.sec_facts, rows)
    log.info('share counts: %d tickers from %d frame rows', len(merged), len(df))
    db.record_ingest('share_counts', 'frames', rows=written)
    return written


def insiders_asof(tickers: list[str], as_of: date | str,
                  lookback_days: int = 180) -> pd.DataFrame:
    """Insider transactions filed in the window ending at `as_of`."""
    if not tickers:
        return pd.DataFrame()
    end = pd.to_datetime(as_of).date()
    start = end - timedelta(days=lookback_days)

    ph = ','.join(f':t{i}' for i in range(len(tickers)))
    params: dict = {f't{i}': t for i, t in enumerate(tickers)}
    params.update({'lo': str(start), 'hi': str(end)})

    return db.read_sql(f"""
        SELECT ticker, filed, txn_date, insider, role, txn_code,
               shares, price, value, post_txn_shares, flags
        FROM insider_txns
        WHERE ticker IN ({ph}) AND filed BETWEEN :lo AND :hi
        ORDER BY filed DESC
    """, params, parse_dates=['filed', 'txn_date'])
