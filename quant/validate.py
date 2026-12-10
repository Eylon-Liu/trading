"""
Data-validity checks over the whole store.

Two different failures matter here and they need different treatment:

  *missing*  a factor we could not compute. Handled already — the coverage
             floor drops a name scored on too little, so a gap costs breadth
             rather than correctness.

  *wrong*    a number that is present, plausible-looking, and false. Far more
             dangerous, because winsorization clips it into a believable range
             and it then ranks a company on a fiction. Erie Indemnity carried
             an earnings yield of 899 — 89,900% — because its only share count
             was a 2,542-share partial class from 2021.

So the checks below look for the second kind: values outside what the
arithmetic can produce for a real company, share counts that an independent
derivation contradicts, and figures too old to describe the business now.

Every check reports rather than repairs. Silently patching data is how a
store becomes untrustworthy; the run should say what it does not know.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config
from core import db

log = logging.getLogger(__name__)


# Bounds are set by arithmetic, not taste: a ratio outside these cannot
# describe a going concern, so a value here is a data fault rather than an
# unusual company.
BOUNDS: dict[str, tuple[float, float]] = {
    'EARNINGS_YIELD': (-1.0, 1.0),        # |E/P| > 100% means mcap is wrong
    'FCF_YIELD': (-1.0, 1.0),
    'SALES_YIELD': (0.0, 20.0),           # 20x sales-to-mcap is already absurd
    'BOOK_TO_MARKET': (-5.0, 20.0),
    'ROE': (-10.0, 10.0),
    'ROIC': (-10.0, 10.0),
    'GROSS_PROFITABILITY': (-5.0, 5.0),
    'NET_MARGIN': (-10.0, 5.0),
    'OPERATING_MARGIN': (-10.0, 5.0),
    'DEBT_TO_EQUITY': (-50.0, 50.0),
    'NET_DEBT_TO_EQUITY': (-50.0, 50.0),  # negative is the net-cash case
    'FCF_CONVERSION': (-50.0, 50.0),      # explodes when net income nears zero
    'CURRENT_RATIO': (0.0, 100.0),
    'PIOTROSKI_F': (0.0, 9.0),
    'MARKET_CAP': (1e7, 1e14),            # $10M to $100T
    'EPS_CAGR_3Y': (-1.0, 10.0),          # -100% to 10x/yr compounding
    'EQUITY_CAGR_3Y': (-1.0, 10.0),
    'EARNINGS_SURPRISE': (-100.0, 100.0), # in units of its own sd
    'RETURN_1M': (-1.0, 10.0),            # -100% is a total loss; 10x in a month
    'RETURN_6M': (-1.0, 50.0),
}


@dataclass
class Finding:
    check: str
    severity: str            # 'error' | 'warning' | 'info'
    count: int
    detail: str
    examples: list = field(default_factory=list)


def check_factor_bounds(factors: pd.DataFrame) -> list[Finding]:
    """Values outside what the arithmetic can produce for a real company."""
    out = []
    for col, (lo, hi) in BOUNDS.items():
        if col not in factors.columns:
            continue
        s = pd.to_numeric(factors[col], errors='coerce').dropna()
        bad = s[(s < lo) | (s > hi)]
        if len(bad):
            out.append(Finding(
                f'{col} out of range', 'error', len(bad),
                f'{len(bad)} value(s) outside [{lo:g}, {hi:g}] — the inputs '
                f'behind these are wrong, not merely unusual.',
                [(t, round(float(v), 3)) for t, v in bad.head(5).items()]))
    return out


def check_infinities(factors: pd.DataFrame) -> list[Finding]:
    """±inf survives a division by something that rounded to zero."""
    num = factors.select_dtypes(include=[np.number])
    mask = np.isinf(num.to_numpy())
    if not mask.any():
        return []
    cols = num.columns[mask.any(axis=0)].tolist()
    return [Finding('infinite values', 'error', int(mask.sum()),
                    f'Infinities in {", ".join(cols[:6])}. A denominator '
                    f'reached zero and was not guarded.', cols[:6])]


def check_coverage(factors: pd.DataFrame,
                   floor: float = 0.5) -> list[Finding]:
    """Factors missing for most of the universe are not usable for ranking."""
    if factors.empty:
        return []
    num = factors.select_dtypes(include=[np.number])
    frac = num.notna().mean()
    thin = frac[frac < floor].sort_values()
    if thin.empty:
        return []
    return [Finding(
        'thin factor coverage', 'warning', len(thin),
        f'{len(thin)} factor(s) present for under {floor:.0%} of names. A '
        f'sector z-score built on a handful of observations is noise.',
        [(f, f'{v:.0%}') for f, v in thin.head(6).items()])]


def check_price_sanity() -> list[Finding]:
    """Non-positive prices, and bars dated in the future."""
    out = []
    bad = db.read_sql(
        'SELECT COUNT(*) n FROM prices WHERE close <= 0 OR close IS NULL')
    if not bad.empty and int(bad.iloc[0]['n']):
        out.append(Finding('non-positive prices', 'error',
                           int(bad.iloc[0]['n']),
                           'Prices at or below zero cannot be real.'))
    ahead = db.read_sql('SELECT COUNT(*) n FROM prices WHERE date > :d',
                        {'d': str(date.today())})
    if not ahead.empty and int(ahead.iloc[0]['n']):
        out.append(Finding('future-dated bars', 'error',
                           int(ahead.iloc[0]['n']),
                           'Bars dated after today would leak into any '
                           'point-in-time read.'))
    return out


def check_price_freshness() -> list[Finding]:
    """
    Names still being priced whose newest bar misses the last session.

    "Still being priced" is the followed set (index members, watchlist,
    positions, index ETFs), not every ticker with a recent bar: a name that
    left the index stops being fetched, and on 2026-12-09 six such names
    (two acquired, four moved out of the S&P 500) read as missing closes.
    """
    from core import market_calendar as MC
    from quant import portfolio as PF
    target = MC.last_completed_session()
    df = db.read_sql(
        "SELECT ticker, MAX(date) AS last FROM prices WHERE date >= :since "
        "AND ticker NOT LIKE '^%' GROUP BY ticker HAVING MAX(date) < :t "
        "ORDER BY last, ticker",
        {'since': str(target - timedelta(days=14)), 't': str(target)},
        parse_dates=['last'])
    followed = PF.followed_names()
    out = []
    if followed is not None:
        df = df[df['ticker'].isin(followed)]
        priced = set(db.read_sql('SELECT DISTINCT ticker FROM prices')['ticker'])
        never = sorted(set(followed) - priced)
        if never:
            out.append(Finding(
                'followed names never priced', 'error', len(never),
                f'{len(never)} name(s) the routine follows (index members, '
                f'watchlist, positions) have no price bar at all. They are '
                f'missing from every screen without a gap warning, since a '
                f'gap needs an earlier bar to be behind.',
                [(t, 'no bars') for t in never[:8]]))
    if not df.empty:
        out.append(Finding(
            'prices behind the last session', 'warning', len(df),
            f'{len(df)} followed name(s) have no bar for {target}. A provider '
            f'gap is refetched on the next ingest; a name that stopped trading '
            f'is left out of screens after a few sessions.',
            [(r.ticker, str(r.last.date())) for r in df.head(8).itertuples()]))
    return out


def check_price_cadence() -> list[Finding]:
    """
    Bars that cannot be daily: dated on a day with no session, spaced a month
    apart, or carrying a month's volume on the 1st. All three are what a
    monthly series stored as daily looks like.
    """
    from core import market_calendar as MC
    out = []
    days = db.read_sql('SELECT date, COUNT(*) AS n FROM prices GROUP BY date',
                       parse_dates=['date'])
    closed = days[~days['date'].dt.date.map(MC.is_trading_day)]
    if not closed.empty:
        out.append(Finding(
            'bars on days without a session', 'error', int(closed['n'].sum()),
            'Daily bars dated on weekends or exchange holidays — a monthly or '
            'mis-dated series stored as daily.',
            [(str(r.date.date()), f'{r.n} bars') for r in closed.tail(6).itertuples()]))
    sparse = db.read_sql("""
        SELECT ticker, date, gap FROM (
            SELECT ticker, date, julianday(date) - julianday(
                LAG(date) OVER (PARTITION BY ticker ORDER BY date)) AS gap
            FROM prices WHERE ticker NOT LIKE '^%')
        WHERE gap >= 27""")
    if not sparse.empty:
        per = sparse.groupby('ticker').size().sort_values(ascending=False)
        out.append(Finding(
            'monthly-spaced bars', 'warning', len(sparse),
            f'{len(sparse)} bar(s) follow a gap of four weeks or more. A run '
            f'of them is a monthly series; a single one after years of '
            f'nothing is usually another listing that reused the symbol.',
            [(t, f'{n} gaps') for t, n in per.head(6).items()]))
    # A monthly bar written over the 1st's daily bar spans the whole month:
    # its high and low are the month's extremes and its volume is the
    # month's total. Volume alone is not enough — IPOs, index adds, mergers
    # and earnings gaps that land on the 1st carry six times normal volume
    # too, and fifteen of them were flagged once the real ones were gone.
    monthly = db.read_sql("""
        WITH firsts AS (
            SELECT ticker, date, high, low, volume, substr(date, 1, 7) AS m
            FROM prices
            WHERE strftime('%d', date) = '01' AND ticker NOT LIKE '^%'),
        rest AS (
            SELECT p.ticker, substr(p.date, 1, 7) AS m, MAX(p.high) AS hi,
                   MIN(p.low) AS lo, SUM(p.volume) AS vol, COUNT(*) AS n
            FROM prices p JOIN (SELECT DISTINCT ticker, m FROM firsts) f
              ON f.ticker = p.ticker AND f.m = substr(p.date, 1, 7)
            WHERE strftime('%d', p.date) <> '01'
            GROUP BY p.ticker, substr(p.date, 1, 7))
        SELECT f.ticker, f.date FROM firsts f
        JOIN rest r ON r.ticker = f.ticker AND r.m = f.m
        WHERE r.n >= 5 AND f.high >= r.hi AND f.low <= r.lo
          AND f.volume > 0 AND f.volume >= 0.5 * r.vol""")
    if not monthly.empty:
        out.append(Finding(
            'monthly bar on the 1st', 'error', len(monthly),
            f'{len(monthly)} bar(s) on the 1st of a month span the whole '
            f'month\'s range and carry its volume — a monthly bar written '
            f'over a daily one.',
            [(r.ticker, str(r.date)[:10]) for r in monthly.tail(6).itertuples()]))
    return out


# A one-day move within this factor of a recorded split's ratio, near that
# split, is the split itself left unrestated in the stored history.
SPLIT_MATCH_TOL = 1.05
SPLIT_MATCH_DAYS = 90
# A bar this far from both neighbours, which agree with each other, is a
# glitch: a real move does not undo itself overnight to the cent. FOSL's
# +54% squeeze on 2020-06-08 (10M shares, an intraday range covering it)
# was real and sits below this.
SPIKE_MOVE = 1.6
SPIKE_RETURN = 1.1


def check_price_basis() -> list[Finding]:
    """
    Breaks in a member's price history that no trade made.

    AVB carried a 2.793 split on 2026-08-17 that reached the store only for
    the month before it: bars from 07-17 were restated, everything earlier
    was not, and one bar on 08-14 was back on the old basis. The series
    "fell" 65% on 07-17, "rose" 180% on 08-14 and "fell" 65% again on 08-17,
    its valuation ratios read 2.8x cheap, and a value screen picked it.
    Each bar was well formed; only its neighbours show it is wrong.

    Only names while they are index members (with a margin) are checked:
    that is when a bar can reach a screen or a backtest.
    """
    moves = db.read_sql("""
        WITH m AS (SELECT ticker, MIN(as_of) AS a, MAX(as_of) AS b
                   FROM index_members GROUP BY ticker),
        p AS (
            SELECT ticker, date, close,
                   LAG(close) OVER w AS prev, LEAD(close) OVER w AS next
            FROM prices
            WHERE close > 0 AND ticker IN (SELECT ticker FROM m)
            WINDOW w AS (PARTITION BY ticker ORDER BY date))
        SELECT p.ticker, p.date, p.prev, p.close, p.next
        FROM p JOIN m ON m.ticker = p.ticker
        WHERE p.prev > 0 AND (p.close >= 1.25 * p.prev OR p.close <= 0.8 * p.prev)
          AND p.date BETWEEN date(m.a, '-30 day') AND date(m.b, '+95 day')
    """, parse_dates=['date'])
    if moves.empty:
        return []
    moves['lr'] = np.log(moves['close'] / moves['prev'])
    out = []

    back = np.log(moves['next'] / moves['prev']).abs()
    spikes = moves[(moves['lr'].abs() >= np.log(SPIKE_MOVE))
                   & (back <= np.log(SPIKE_RETURN))]
    if not spikes.empty:
        out.append(Finding(
            'one-bar price spike', 'error', len(spikes),
            f'{len(spikes)} bar(s) sit {SPIKE_MOVE - 1:.0%} or more away from '
            f'both neighbours, which agree with each other: a bar from another '
            f'basis or another security, not a trade.',
            [(r.ticker, f'{r.date.date()} {r.prev:.2f}→{r.close:.2f}→{r.next:.2f}')
             for r in spikes.tail(6).itertuples()]))

    splits = db.read_sql('SELECT ticker, date, ratio FROM splits WHERE ratio > 0',
                         parse_dates=['date'])
    if not splits.empty:
        near = moves.merge(splits, on='ticker', suffixes=('', '_split'))
        near = near[(near['date'] - near['date_split']).abs()
                    <= pd.Timedelta(days=SPLIT_MATCH_DAYS)]
        size = np.log(near['ratio']).abs()
        hit = near[(size >= np.log(1.25))
                   & ((near['lr'].abs() - size).abs() <= np.log(SPLIT_MATCH_TOL))]
        hit = hit.drop_duplicates(['ticker', 'date'])
        if not hit.empty:
            out.append(Finding(
                'split left unrestated', 'error', len(hit),
                f'{len(hit)} one-day move(s) match a recorded split of the same '
                f'name: part of its history is on the pre-split basis. Every '
                f'return across the break, and every ratio priced off it, is '
                f'wrong by the split ratio.',
                [(r.ticker, f'{r.date.date()} {np.exp(r.lr) - 1:+.0%} '
                            f'(split {r.date_split.date()} {r.ratio:.4g})')
                 for r in hit.tail(6).itertuples()]))
    return out


# An S&P 500, Nasdaq-100 or Dow member trades millions of shares a day. A
# series averaging this little while the name was a member is another
# security's: Yahoo's PARA, after Paramount became PSKY, is a thinly traded
# instrument quoted near $100,000, and it stood in for Paramount for three
# years of membership.
MEMBER_MIN_AVG_VOLUME = 20_000


def check_member_prices() -> list[Finding]:
    """Large-index members whose stored bars cannot be the member's."""
    df = db.read_sql("""
        WITH m AS (SELECT ticker, MIN(as_of) AS a, MAX(as_of) AS b
                   FROM index_members WHERE index_symbol IN ('SPY', 'QQQ', 'DIA')
                   GROUP BY ticker)
        SELECT p.ticker, COUNT(*) AS n, AVG(p.volume) AS vol,
               MIN(p.close) AS lo, MAX(p.close) AS hi
        FROM prices p JOIN m ON m.ticker = p.ticker AND p.date BETWEEN m.a AND m.b
        GROUP BY p.ticker
        HAVING COUNT(*) >= 20 AND AVG(p.volume) < :v
    """, {'v': MEMBER_MIN_AVG_VOLUME})
    if df.empty:
        return []
    return [Finding(
        'member priced by another security', 'error', len(df),
        f'{len(df)} index member(s) average under {MEMBER_MIN_AVG_VOLUME:,} '
        f'shares a day across their membership — not a large-cap stock. The '
        f'symbol now belongs to something else and its bars stand in for the '
        f'member in every screen and backtest of that period.',
        [(r.ticker, f'{r.vol:,.0f}/day, {r.lo:,.2f}–{r.hi:,.2f}')
         for r in df.head(6).itertuples()])]


# How many names each index resolves to, give or take dual-class lines and a
# pending change. Outside the range the membership read is broken, not the
# index: from 2026-12-05 the S&P 500 resolved to 479 names.
INDEX_SIZE = config.INDEX_SIZE
# Share of a fund's weight its filed holdings must match to a ticker. Below
# this, members are missing from the snapshot (McDonald's, Lowe's and 19
# others were, 1.97% of SPY) or matched to the wrong company.
NPORT_MIN_MATCHED_WEIGHT = 99.0


def check_index_resolution(as_of: date | None = None) -> list[Finding]:
    """The universe each index resolves to today, and how well filings match."""
    from data import members as M
    as_of = as_of or date.today()
    out = []
    wrong = []
    for idx, (lo, hi) in INDEX_SIZE.items():
        n = len(M.members_asof(idx, as_of))
        if n and not lo <= n <= hi:
            wrong.append((idx, f'{n} names, expected {lo}–{hi}'))
    if wrong:
        out.append(Finding(
            'index resolves to the wrong size', 'error', len(wrong),
            f'{len(wrong)} index universe(s) resolve to a number of members the '
            f'index cannot have. Every screen on it is missing names or '
            f'carries ones that left.', wrong))

    filed = db.read_sql("""
        SELECT m.index_symbol, m.as_of, SUM(m.weight) AS w, COUNT(*) AS n
        FROM index_members m
        JOIN (SELECT index_symbol, MAX(as_of) AS d FROM index_members
              WHERE source = 'nport' GROUP BY index_symbol) last
          ON last.index_symbol = m.index_symbol AND last.d = m.as_of
        WHERE m.source = 'nport' GROUP BY m.index_symbol, m.as_of""")
    low = filed[filed['w'] < NPORT_MIN_MATCHED_WEIGHT]
    if not low.empty:
        out.append(Finding(
            'filed holdings unmatched', 'warning', len(low),
            f'The newest N-PORT filing of {len(low)} fund(s) matches under '
            f'{NPORT_MIN_MATCHED_WEIGHT:g}% of its weight to tickers. The rest '
            f'are holdings the name map misses; their weights, and the index '
            f'weight checks built on them, are incomplete.',
            [(r.index_symbol, f'{r.as_of} {r.w:.2f}% in {r.n} names')
             for r in low.itertuples()]))
    return out


def check_membership_current(as_of: date | None = None) -> list[Finding]:
    """
    Each tracked index's membership is current: confirmed against its source
    in the last MEMBERS_MAX_AGE_DAYS, with no member acquired or stopped
    trading since the list was taken (members.staleness).

    AES and Bio-Techne were taken over on 2026-12-01 and stayed in the stored
    S&P 500 until a hand refresh on 12-08; the Dow's list sat at 08-10 for
    four months because reading no table was logged as a success.
    """
    from data import members as M
    labels = {
        'refresh': ('membership not confirmed', 'error',
                    'index list(s) not confirmed against their source recently. '
                    'Screens of those indexes read a list that may have changed.'),
        'acquired': ('member acquired after the list', 'error',
                     'member(s) filed a change-of-control and delisting 8-K after '
                     'the stored list was taken: the company is gone, and its '
                     'replacement is missing from every screen.'),
        'stopped': ('member stopped trading', 'warning',
                    'member(s) have had no bar for several sessions while the '
                    'index ETF has: delisted or halted, and the list may be '
                    'out of date.'),
    }
    found: dict[str, list] = {k: [] for k in labels}
    for idx in config.TRACKED_INDEXES:
        for p in M.staleness(idx, as_of):
            found[p['kind']].append((idx if p['ticker'] == idx else f'{idx}:{p["ticker"]}',
                                     p['detail']))
    out = []
    for kind, rows in found.items():
        if rows:
            check, severity, text = labels[kind]
            out.append(Finding(check, severity, len(rows), f'{len(rows)} {text}', rows[:8]))
    return out


# FRED publishes daily series a business day or two late; past this the
# series has stopped updating rather than lagging.
MACRO_MAX_LAG_DAYS = 7


def check_macro_freshness(as_of: date | None = None) -> list[Finding]:
    """FRED series whose newest observation is too old to be a publication lag."""
    as_of = as_of or date.today()
    df = db.read_sql('SELECT series_id, MAX(date) AS last FROM macro '
                     'GROUP BY series_id', parse_dates=['last'])
    if df.empty:
        return []
    age = (pd.Timestamp(as_of) - df['last']).dt.days
    stale = df[age > MACRO_MAX_LAG_DAYS]
    if stale.empty:
        return []
    return [Finding(
        'stale macro series', 'warning', len(stale),
        f'{len(stale)} FRED series have no observation in the last '
        f'{MACRO_MAX_LAG_DAYS} days; the regime flags built on them are out '
        f'of date.',
        [(r.series_id, str(r.last.date())) for r in stale.itertuples()])]


# Yahoo profiles are best effort: full snapshots came every 1-13 days from
# September to November. Two weeks without one means the source has stopped.
PROFILE_MAX_AGE_DAYS = 14
PROFILE_MIN_COVERAGE = 0.5


def check_profile_freshness(index_symbol: str = 'SPY',
                            as_of: date | None = None) -> list[Finding]:
    """
    The newest Yahoo profile snapshot that covers most of the index.

    Yahoo is the only source of the P/E multiples and beta. The market-cap
    fill for names SEC cannot supply writes to the same table every day, so a
    day with rows is not a day with profiles: a row counts only if one of
    those fields is filled. After the 2026-11-06 snapshot the table got 6-10
    market-cap rows a day and nothing else while the ingest logged success.
    """
    from data import members as M
    as_of = as_of or date.today()
    names = set(M.members_asof(index_symbol, as_of))
    if not names:
        return []
    df = db.read_sql(
        'SELECT ticker, snapshot_date FROM profile_snapshots '
        'WHERE snapshot_date <= :d AND (trailing_pe IS NOT NULL '
        'OR forward_pe IS NOT NULL OR beta IS NOT NULL)',
        {'d': str(as_of)}, parse_dates=['snapshot_date'])
    per_day = df[df['ticker'].isin(names)].groupby('snapshot_date')['ticker'].nunique()
    covered = per_day[per_day >= PROFILE_MIN_COVERAGE * len(names)]
    last = covered.index.max() if not covered.empty else None
    if last is not None and (pd.Timestamp(as_of) - last).days <= PROFILE_MAX_AGE_DAYS:
        return []
    when = str(last.date()) if last is not None else 'never'
    return [Finding(
        'provider profiles stopped', 'warning', 1,
        f'No Yahoo profile snapshot has covered {index_symbol} since {when}. '
        f'Forward and trailing P/E and beta are blank on the Intel page; no '
        f'strategy scores them. The ingest log for "profiles" says why.',
        [(index_symbol, f'last covering snapshot {when}')])]


def check_dependencies(requirements: Path | None = None) -> list[Finding]:
    """
    Installed packages older than requirements.txt asks for.

    yfinance 0.2.55 stayed installed under a `>=0.2.60` requirement. Yahoo
    refused its profile requests, and nothing checked the version.
    """
    from importlib import metadata
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except ImportError:                              # pragma: no cover
        return []
    import config
    path = requirements or config.ROOT / 'requirements.txt'
    if not path.exists():
        return []
    short = []
    for line in path.read_text().splitlines():
        line = line.split('#', 1)[0].strip()
        if not line:
            continue
        try:
            req = Requirement(line)
        except InvalidRequirement:
            continue
        try:
            have = metadata.version(req.name)
        except metadata.PackageNotFoundError:
            short.append((req.name, 'not installed'))
            continue
        if req.specifier and not req.specifier.contains(have, prereleases=True):
            short.append((req.name, f'{have} installed, needs {req.specifier}'))
    if not short:
        return []
    return [Finding(
        'packages older than required', 'warning', len(short),
        f'{len(short)} package(s) do not meet requirements.txt. Run '
        f'`pip install -r requirements.txt`; a provider library behind its '
        f'minimum can fail without an error.',
        short)]


def check_filing_dates() -> list[Finding]:
    """A fact filed before the period it reports on is impossible."""
    bad = db.read_sql(
        'SELECT COUNT(*) n FROM sec_facts WHERE filed < period_end')
    n = int(bad.iloc[0]['n']) if not bad.empty else 0
    if not n:
        return []
    return [Finding(
        'filed before period end', 'info', n,
        f'{n} fact(s) carry a period end after their filing date. Inspected: '
        f'these are forward-dated instants and legacy 2009-2010 rows, about '
        f'0.002% of the store. Not a look-ahead risk — reads gate on `filed`, '
        f'so a fact that was filed was public regardless of the period it '
        f'describes.')]


def check_stale_shares(as_of: date | None = None) -> list[Finding]:
    """Names whose newest share count is too old to describe them now."""
    as_of = as_of or date.today()
    df = db.read_sql("""
        SELECT ticker, MAX(filed) AS newest FROM sec_facts
        WHERE concept IN ('shares_outstanding','shares_diluted','shares_basic')
        GROUP BY ticker
    """, parse_dates=['newest'])
    if df.empty:
        return []
    age = (pd.Timestamp(as_of) - df['newest']).dt.days
    stale = df[age > 500].assign(days=age[age > 500])
    if stale.empty:
        return []
    return [Finding(
        'stale share counts', 'warning', len(stale),
        f'{len(stale)} name(s) have no share count filed in the last 500 '
        f'days, so their market cap — and every yield built on it — is not '
        f'computed. They are excluded rather than estimated.',
        [(r.ticker, f'{int(r.days)}d') for r in stale.head(6).itertuples()])]


def check_survivorship(preset: str = 'SPY',
                       as_of: date | str | None = None) -> list[Finding]:
    """
    How much of a historical index is unreachable because it no longer trades.

    Point-in-time membership answers "who was in the index then", and that part
    is stored correctly. It does not answer "can we price them now" — the price
    provider drops tickers once they are acquired, merged or delisted, so the
    names that vanish are exactly the ones that failed or were taken out. A
    backtest built on what remains is scored on a population selected for
    having survived, which inflates every strategy equally and silently.

    Reported as an error rather than a warning because, unlike a missing
    factor, nothing downstream can compensate for it.
    """
    as_of = pd.to_datetime(as_of or date.today()).date()
    if as_of >= date.today():
        return []

    mem = db.read_sql("""
        SELECT DISTINCT ticker FROM index_members
        WHERE UPPER(index_symbol) = UPPER(:p)
          AND as_of = (SELECT MAX(as_of) FROM index_members
                       WHERE UPPER(index_symbol) = UPPER(:p) AND as_of <= :d)
    """, {'p': preset, 'd': str(as_of)})
    if mem.empty:
        return [Finding('survivorship', 'warning', 0,
                        f'no stored {preset} membership at or before {as_of} — '
                        f'cannot measure survivorship')]

    # Same mapping as the backtest gate: a renamed listing (ANTM -> ELV) still
    # trades and is priced under today's symbol, so it is not a survivorship gap.
    from data.members import current_symbols
    tickers = current_symbols(mem['ticker'].tolist())
    ph = ','.join(f':t{i}' for i in range(len(tickers)))
    params: dict = {f't{i}': t for i, t in enumerate(tickers)}
    params['a'] = str(as_of - timedelta(days=60))
    params['b'] = str(as_of + timedelta(days=30))
    priced = db.read_sql(
        f'SELECT DISTINCT ticker FROM prices '
        f'WHERE ticker IN ({ph}) AND date BETWEEN :a AND :b', params)

    gone = sorted(set(tickers) - set(priced['ticker']))
    if not gone:
        return []
    pct = len(gone) / len(tickers)
    return [Finding(
        'survivorship', 'error' if pct > 0.05 else 'warning', len(gone),
        f'{len(gone)} of {len(tickers)} {preset} members at {as_of} '
        f'({pct*100:.0f}%) have no price history — delisted, acquired or '
        f'renamed. A backtest starting {as_of} can only pick from survivors, '
        f'which overstates the return of every strategy equally.',
        gone[:12])]


def check_split_coverage() -> list[Finding]:
    """
    Share-count jumps with no split on record.

    Prices are restated retroactively after a split; filed share counts are
    not. The two are only comparable because `adjust_shares_for_splits`
    restates the counts, and that correction can only apply to splits we know
    about. A split we never fetched leaves the old behaviour in place for that
    name: its market cap reads low by the split ratio at every earlier date,
    every yield reads high by the same factor, and it rises to the top of any
    valuation-driven screen. That is how Lam Research came to show a P/E of 1.5.

    A jump between consecutive filings that is not organic — no buyback halves
    a share count, no issuance doubles it in a quarter — and has no matching
    split record is therefore an uncorrected split.
    """
    shares = db.read_sql("""
        SELECT ticker, period_end, val FROM sec_facts
        WHERE concept = 'shares_diluted' AND period_end >= '2015-01-01'
        ORDER BY ticker, period_end
    """, parse_dates=['period_end'])
    if shares.empty:
        return []
    shares = shares.drop_duplicates(['ticker', 'period_end'])

    try:
        known = db.read_sql('SELECT ticker, date FROM splits',
                            parse_dates=['date'])
    except Exception:                              # noqa: BLE001
        known = pd.DataFrame(columns=['ticker', 'date'])

    suspects = []
    for ticker, g in shares.groupby('ticker'):
        vals = g['val'].to_numpy()
        ends = g['period_end'].to_numpy()
        for i in range(len(vals) - 1):
            if vals[i] <= 0:
                continue
            ratio = float(vals[i + 1] / vals[i])
            if not _near_split_ratio(ratio):
                continue
            when = pd.Timestamp(ends[i + 1])
            near = known[(known['ticker'] == ticker)
                         & (known['date'] - when).abs().le(pd.Timedelta(days=200))]
            if near.empty:
                suspects.append((ticker, f'{str(when.date())} {ratio:.2f}x'))

    if not suspects:
        return []
    return [Finding(
        'share-count discontinuity', 'info', len(suspects),
        f'{len(suspects)} share-count jump(s) near a split ratio have no split '
        f'on record. Treat as a prompt to look, not a defect: a share count '
        f'cannot distinguish a 2-for-1 split from a merger that doubled the '
        f'count, and only the first needs correcting. The split table is '
        f'fetched from the provider for the whole universe, so a genuinely '
        f'missing split is unlikely — the market-cap agreement check is the '
        f'reliable detector, because it compares against a figure derived a '
        f'different way.',
        suspects[:8])]


# How close a filed share-count change must come to an explanation (the
# event's ratio, or no change at all) to confirm it. Weeks of buybacks or
# vesting move a count a few percent; a merger moves it tens.
SPLIT_CONFIRM_TOL = 0.10
# Below this an event barely moves the count, and ordinary issuance can
# imitate it in either direction.
SPLIT_JUDGE_RATIO = 1.25


def _shares_around(g: pd.DataFrame, when: pd.Timestamp) -> float:
    """Ratio of the first count filed after `when` to the last filed before."""
    before = g[(g['filed'] < when) & (g['filed'] >= when - pd.Timedelta(days=400))]
    after = g[(g['filed'] > when) & (g['filed'] <= when + pd.Timedelta(days=200))]
    if before.empty or after.empty:
        return np.nan
    b = before.sort_values(['filed', 'period_end']).iloc[-1]['val']
    a = after.sort_values(['filed', 'period_end']).iloc[0]['val']
    return a / b if b > 0 else np.nan


def check_split_events() -> list[Finding]:
    """
    Every split on record against the share counts filed around it.

    The provider records a spin-off as a split, so its split table mixes the
    two, and the pipeline tells them apart by the ratio (is_share_split).
    The filings settle it independently: a split multiplies the share count
    by its ratio, a spin-off leaves it where it was. An event classified one
    way whose filings show the other is an error, because every share count
    filed before it is restated by the wrong factor. Treated as a spin-off,
    a real split leaves the old count against a price already divided by the
    ratio; treated as a split, a spin-off multiplies a count that never moved.
    """
    from quant.fundamentals import is_share_split
    events = db.read_sql('SELECT ticker, date, ratio FROM splits',
                         parse_dates=['date'])
    if events.empty:
        return []
    shares = db.read_sql("""
        SELECT ticker, concept, period_end, filed, val FROM sec_facts
        WHERE concept IN ('shares_outstanding', 'shares_diluted') AND val > 0
          AND form IN ('10-K', '10-Q', '10-K/A', '10-Q/A', '20-F', '40-F')
    """, parse_dates=['period_end', 'filed'])
    by_ticker = {k: g for k, g in shares.groupby(['ticker', 'concept'])}

    wrong, unclear, checked = [], [], 0
    tol = np.log(1 + SPLIT_CONFIRM_TOL)
    for e in events.itertuples():
        if not (np.isfinite(e.ratio) and e.ratio > 0):
            continue
        split = is_share_split(e.ratio)
        # Too small to tell "moved by the ratio" from "did not move", except
        # below 1, where a folded reverse split moves the count by a lot.
        if e.ratio >= 1 and np.log(e.ratio) < np.log(SPLIT_JUDGE_RATIO):
            continue
        obs = np.nan
        for concept in ('shares_outstanding', 'shares_diluted'):
            g = by_ticker.get((e.ticker, concept))
            if g is not None:
                obs = _shares_around(g, e.date)
                if np.isfinite(obs):
                    break
        if not np.isfinite(obs):
            continue
        checked += 1
        moved = abs(np.log(obs / e.ratio)) < tol       # the count took the ratio
        still = abs(np.log(obs)) < tol                  # the count never moved
        # A factor below 1 folds a reverse split into a spin-off: the count
        # moves by a whole fraction, and the rest of the ratio is the spin.
        k = round(1 / obs) if obs < 1 else 0
        folded = (not split and e.ratio < 1 and k >= 2
                  and abs(np.log(obs * k)) < tol and e.ratio * k > 1)
        label = f'{e.date.date()} {e.ratio:.4g} filed {obs:.3g}x'
        if split and still and not moved:
            wrong.append((e.ticker, f'{label}: a split the count never made'))
        elif not split and moved and not still:
            wrong.append((e.ticker, f'{label}: a split read as a spin-off'))
        elif not (moved if split else still or folded):
            unclear.append((e.ticker, label))

    out: list[Finding] = []
    if wrong:
        out.append(Finding(
            'split misread', 'error', len(wrong),
            f'{len(wrong)} split-table event(s) are classified against what the '
            f'filings show. Every share count filed before each one is restated '
            f'by the wrong factor, so its market cap and yields are wrong by '
            f'the ratio.', wrong[:8]))
    if unclear:
        out.append(Finding(
            'split unconfirmed', 'info', len(unclear),
            f'{len(unclear)} event(s) changed the share count by neither their '
            f'ratio nor nothing: usually a merger or large issuance in the same '
            f'quarter. Confirm by hand if the name screens oddly.',
            unclear[:8]))
    if checked and not wrong:
        out.append(Finding(
            'split events confirmed', 'info', checked,
            f'{checked} material split or spin-off event(s) checked against the '
            f'share counts filed around them; none is misclassified.'))
    return out


def check_index_duplicates() -> list[Finding]:
    """
    One fund holding stored under two tickers in the same snapshot.

    A fund's weights are given to twelve digits, so two holdings with the same
    weight are one holding matched twice, and two tickers of one company are
    one company ranked twice. Snapshots ingested with different name maps kept
    both answers: Brown-Forman sat in 27 S&P 500 snapshots as BF-A and BF-B,
    Molson Coors as TAP and TAP-A, Mid-America as MAA and MAAI.
    """
    df = db.read_sql("""
        SELECT a.index_symbol, a.as_of, a.ticker AS a, b.ticker AS b
        FROM index_members a
        JOIN index_members b
          ON a.index_symbol = b.index_symbol AND a.as_of = b.as_of
         AND a.source = b.source AND a.ticker < b.ticker
        LEFT JOIN securities sa ON sa.ticker = a.ticker
        LEFT JOIN securities sb ON sb.ticker = b.ticker
        WHERE a.source = 'nport'
          AND (ABS(a.weight - b.weight) <= 1e-12 * ABS(a.weight)
               OR (sa.cik IS NOT NULL AND sa.cik = sb.cik))
    """)
    if df.empty:
        return []
    pairs = df.groupby(['index_symbol', 'a', 'b']).size().sort_values(ascending=False)
    return [Finding(
        'duplicate index holding', 'error', len(df),
        f'{len(df)} snapshot row pair(s) hold one company under two tickers, '
        f'so it is in the universe twice. Keep the class the fund holds and '
        f'delete the other.',
        [(f'{i} {a}+{b}', f'{n} snapshots') for (i, a, b), n in pairs.head(8).items()])]


def check_ticker_lineage() -> list[Finding]:
    """
    Tickers whose stored filings come from two companies at once.

    A ticker's history may span CIKs when a company reorganizes under a new
    holding company, and then the old CIK stops reporting as the new one
    starts. A CIK that kept reporting years into the current registrant's
    history is another company that once used the ticker, and its facts
    interleave with the real ones: Physicians Realty's 135M shares sat in
    Healthpeak's DOC series beside its 467M.
    """
    df = db.read_sql("""
        SELECT f.ticker, f.cik, s.cik AS primary_cik,
               MIN(f.filed) AS first_filed, MAX(f.filed) AS last_filed
        FROM sec_facts f JOIN securities s ON s.ticker = f.ticker
        WHERE f.form IN ('10-K', '10-Q', '20-F', '40-F')
          AND f.ticker IN (SELECT ticker FROM sec_facts
                           GROUP BY ticker HAVING COUNT(DISTINCT cik) > 1)
        GROUP BY f.ticker, f.cik
    """, parse_dates=['first_filed', 'last_filed'])
    if df.empty:
        return []
    from data.sec import LINEAGE_OVERLAP_DAYS
    bad = []
    for ticker, g in df.groupby('ticker'):
        prim = g[g['cik'] == g['primary_cik']]
        if prim.empty:
            continue
        start = prim['first_filed'].iloc[0]
        for r in g[g['cik'] != g['primary_cik']].itertuples():
            overlap = (r.last_filed - start).days
            if overlap > LINEAGE_OVERLAP_DAYS:
                bad.append((ticker, f'CIK {r.cik.lstrip("0")} until '
                                    f'{r.last_filed.date()}, {overlap // 365}y overlap'))
    if not bad:
        return []
    return [Finding(
        'mixed company filings', 'error', len(bad),
        f'{len(bad)} ticker(s) hold facts from a second company that reported '
        f'alongside the current one, not before it. Its share counts and '
        f'statements interleave with the real ones. Delete that CIK\'s rows '
        f'and re-ingest; cik_lineage now excludes it.', bad[:8])]


# Splits are declared in simple ratios. Share counts are *weighted averages*
# over the period, so a split mid-quarter blends the two bases and the observed
# ratio lands near the declared one rather than on it — Lam Research's 10-for-1
# reads 9.88. The tolerance has to absorb that without becoming wide enough to
# swallow a merger.
# 3-for-2 and 5-for-2 are deliberately absent. They are rare in modern markets
# and their ratios sit exactly where ordinary equity issuance lands, so
# including them produced far more IPO and merger noise than real splits —
# Airbnb's first post-IPO quarter, Charter/Time Warner, Cigna/Express Scripts.
CANONICAL_SPLITS = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0,
                    15.0, 20.0, 25.0, 30.0)


def _near_split_ratio(ratio: float, tol: float = 0.06) -> bool:
    """True when a share-count ratio is close to a declared split ratio."""
    if not np.isfinite(ratio) or ratio <= 0:
        return False
    for canon in CANONICAL_SPLITS:
        for candidate in (canon, 1.0 / canon):
            if abs(ratio - candidate) <= tol * candidate:
                return True
    return False


def check_market_cap_agreement(factors: pd.DataFrame | None = None,
                               tolerance: float = 0.15,
                               sample: int = 0) -> list[Finding]:
    """
    Computed market cap against the provider's own figure.

    The two are derived completely differently — one is shares times price out
    of filings and bars, the other is published by the data vendor — so they
    fail independently. That makes disagreement the single most useful signal
    available about the share-count basis: a split, a wrong share class, or a
    units error moves the computed value and leaves the sourced one alone.

    Only names with a same-day snapshot can be checked, which today is a
    fraction of the index; it is an anchor, not a full audit.
    """
    if factors is None or factors.empty or 'MARKET_CAP' not in factors:
        return []

    snap = db.read_sql("""
        SELECT ticker, market_cap FROM profile_snapshots
        WHERE snapshot_date = (SELECT MAX(snapshot_date) FROM profile_snapshots)
          AND market_cap IS NOT NULL
    """)

    # Stored snapshots cover only the names an earlier gap-fill happened to
    # need, so on their own they check almost nothing. Ask the market-data
    # provider directly when the stored set is too thin to be an audit.
    if len(snap) < max(20, 0.1 * len(factors)) and sample:
        try:
            from data import marketdata as MD
            if MD.available():
                fetched = MD.fetch_market_caps(list(factors.index)[:sample])
                if not fetched.empty:
                    snap = pd.concat([snap, fetched[['ticker', 'market_cap']]],
                                     ignore_index=True).drop_duplicates('ticker')
        except Exception as exc:                   # noqa: BLE001
            log.debug('market cap fetch for validation failed: %s', exc)

    if snap.empty:
        return [Finding(
            'market cap unverified', 'warning', 0,
            'No provider market caps available, so the computed figure has '
            'nothing independent to check it against. Set FINNHUB_API_KEY or '
            'pull profiles from the Data tab.')]

    sourced = snap.set_index('ticker')['market_cap']
    computed = pd.to_numeric(factors['MARKET_CAP'], errors='coerce')
    pair = pd.concat([computed.rename('computed'), sourced.rename('sourced')],
                     axis=1).dropna()
    pair = pair[pair['sourced'] > 0]
    if pair.empty:
        return []

    pair['ratio'] = pair['computed'] / pair['sourced']
    bad = pair[(pair['ratio'] - 1.0).abs() > tolerance]
    if bad.empty:
        return [Finding(
            'market cap agreement', 'info', len(pair),
            f'All {len(pair)} checked names agree with the provider within '
            f'{tolerance:.0%} (median {pair["ratio"].median():.3f}x). Shares '
            f'and prices are on the same basis.')]
    return [Finding(
        'market cap disagreement', 'error', len(bad),
        f'{len(bad)} of {len(pair)} checked names differ from the provider by '
        f'more than {tolerance:.0%}. A ratio near a round number — 10, 4, 0.1 — '
        f'is an uncorrected split; an arbitrary one is usually a share class.',
        [(t, f"{r.ratio:.2f}x") for t, r in bad.head(6).iterrows()])]


# How far a member's market cap may sit from the size its fund weight implies.
# On the stored SPY and QQQ snapshots every genuine member fell within
# 0.09x-5.5x of its fund's median: float adjustment, share classes and a
# quarter's drift since the filing. The OTC shell matched as Target sat at
# 0.00001x. Between the two bands is a real company whose size has moved
# under its weight: a spin-off since the filing, or a wrong share count.
WEIGHT_WARN_RATIO = 10.0
WEIGHT_ERROR_RATIO = 100.0


def _usd(x: float) -> str:
    return f'${x / 1e9:.3g}B' if x >= 1e9 else f'${x / 1e6:.3g}M'


def check_index_weights(factors: pd.DataFrame | None = None,
                        min_names: int = 20) -> list[Finding]:
    """
    Each index member's market cap against the size its fund weight implies.

    N-PORT lists holdings by name, never by ticker, so every member is a name
    match, and a wrong match is a perfectly well-formed row. "Target Corp" and
    "Target Group Inc." reduce to the same name, and an OTC shell worth $0.6M
    sat in every stored S&P 500 snapshot as Target. The factor-bound checks
    saw its absurd ratios but not why: the company was the wrong one.

    In a cap-weighted fund a holding's weight is proportional to its market
    cap, so market cap per point of weight is close to one number across the
    whole fund. The two sides come from unrelated sources, the fund's filing
    and our shares times price, which makes a disagreement of orders of
    magnitude a mismatch rather than an unusual company. Every fund with
    N-PORT weights here (SPY, QQQ, IWM) is cap-weighted; DIA is price-weighted
    and has no stored weights.
    """
    if factors is None or factors.empty or 'MARKET_CAP' not in factors:
        return []
    mem = db.read_sql("""
        SELECT m.index_symbol, m.ticker, m.weight, m.as_of FROM index_members m
        JOIN (SELECT index_symbol, MAX(as_of) AS as_of FROM index_members
              WHERE source = 'nport' GROUP BY index_symbol) l
          ON l.index_symbol = m.index_symbol AND l.as_of = m.as_of
        WHERE m.source = 'nport' AND m.weight > 0
    """)
    if mem.empty:
        return []
    spun = _spinoffs_on_record()
    cap = pd.to_numeric(factors['MARKET_CAP'], errors='coerce')
    out: list[Finding] = []
    for index_symbol, g in mem.groupby('index_symbol'):
        off = _weight_outliers(g, cap, spun, pd.Timestamp.today(), min_names)
        out += _weight_findings(index_symbol, off,
                                lambda r: f'{_usd(r.cap)} vs {_usd(r.implied)} implied')
    return out


def check_index_weights_history(index_symbol: str = 'SPY',
                                min_names: int = 20) -> list[Finding]:
    """
    The weight check at every stored holdings snapshot, not only the latest.

    Each snapshot is compared with the market cap computed for its own filing
    date, so this audits more than the name match: a historical share count
    restated by the wrong split factor, two companies' filings interleaved
    under one ticker, or a units error in a filing all put a past market cap
    orders of magnitude from the fund's weight. It builds fundamentals once
    per snapshot, so it is slow (a few seconds each) and is not part of
    run_all.
    """
    from quant import factors as FA
    snaps = db.read_sql("""
        SELECT ticker, weight, as_of FROM index_members
        WHERE source = 'nport' AND weight > 0 AND UPPER(index_symbol) = UPPER(:i)
    """, {'i': index_symbol}, parse_dates=['as_of'])
    if snaps.empty:
        return []
    from data.members import current_symbols
    spun = _spinoffs_on_record()
    hits = []
    for when, g in snaps.groupby('as_of'):
        names = sorted(set(current_symbols(g['ticker'].tolist())))
        fund = FA.fundamental_factors(names, when.date())
        if fund.empty or 'MARKET_CAP' not in fund:
            continue
        off = _weight_outliers(g, fund['MARKET_CAP'], spun, when, min_names)
        hits.append(off.assign(when=when.date()))
    if not hits:
        return []
    return _weight_findings(f'historical {index_symbol}', pd.concat(hits),
                            lambda r: f'{r.when} {_usd(r.cap)} vs {_usd(r.implied)}')


def _spinoffs_on_record() -> pd.DataFrame:
    from quant.fundamentals import spinoffs
    return spinoffs(db.read_sql('SELECT ticker, date, ratio FROM splits'))


def _weight_outliers(g: pd.DataFrame, cap: pd.Series, spun: pd.DataFrame,
                     as_of: pd.Timestamp, min_names: int) -> pd.DataFrame:
    """One snapshot's members, with how far each is from its implied size."""
    from data.members import current_symbol
    # A weight from before a spin-off describes the company before it:
    # Corteva's matched its size with the seed business still inside. Put
    # the distributed value back before comparing. N-PORT is due 60 days
    # after the date its holdings describe.
    held = pd.Timestamp(g['as_of'].iloc[0]) - pd.Timedelta(days=60)
    since = spun[(spun['date'] > held) & (spun['date'] <= pd.Timestamp(as_of))]
    since = since.groupby('ticker')['ratio'].prod()
    sym = g['ticker'].map(current_symbol)
    g = g.assign(ticker=sym, cap=sym.map(cap) * sym.map(since).fillna(1.0))
    g = g[g['cap'] > 0]
    if len(g) < min_names:                   # too few to know the fund's scale
        return g.iloc[0:0].assign(implied=[], off=[])
    implied = g['weight'] * (g['cap'] / g['weight']).median()
    off = np.maximum(g['cap'] / implied, implied / g['cap'])
    return g.assign(implied=implied, off=off).sort_values('off', ascending=False)


def _weight_findings(label: str, g: pd.DataFrame, describe) -> list[Finding]:
    out: list[Finding] = []
    wrong = g[g['off'] >= WEIGHT_ERROR_RATIO]
    if not wrong.empty:
        out.append(Finding(
            'index member mismatch', 'error', len(wrong),
            f'{len(wrong)} {label} member(s) have a market cap more than '
            f'{WEIGHT_ERROR_RATIO:.0f}x away from what their fund weight '
            f'implies. Either the holding was matched to the wrong company by '
            f'name, or our share count for it is wrong by orders of magnitude.',
            [(r.ticker, describe(r)) for r in wrong.head(8).itertuples()]))
    moved = g[(g['off'] >= WEIGHT_WARN_RATIO) & (g['off'] < WEIGHT_ERROR_RATIO)]
    if not moved.empty:
        out.append(Finding(
            'index weight disagreement', 'warning', len(moved),
            f'{len(moved)} {label} member(s) differ from their fund weight by '
            f'{WEIGHT_WARN_RATIO:.0f}-{WEIGHT_ERROR_RATIO:.0f}x: a split or '
            f'spin-off read wrongly, or a wrong share count or price.',
            [(r.ticker, describe(r)) for r in moved.head(8).itertuples()]))
    return out


def run_all(factors: pd.DataFrame | None = None,
            as_of: date | None = None) -> list[Finding]:
    """Every check. Store-level ones always run; factor ones need a frame."""
    findings: list[Finding] = []
    for check in (check_price_sanity, check_price_freshness,
                  check_price_cadence, check_price_basis, check_member_prices,
                  check_index_resolution, check_membership_current,
                  check_macro_freshness,
                  check_profile_freshness, check_dependencies, check_filing_dates,
                  check_split_coverage, check_split_events,
                  check_ticker_lineage, check_index_duplicates):
        try:
            findings += check()
        except Exception as exc:                   # noqa: BLE001
            log.debug('%s failed: %s', check.__name__, exc)
    try:
        findings += check_stale_shares(as_of)
    except Exception as exc:                       # noqa: BLE001
        log.debug('stale share check failed: %s', exc)

    if factors is not None and not factors.empty:
        findings += check_factor_bounds(factors)
        findings += check_infinities(factors)
        findings += check_coverage(factors)
        for check in (check_market_cap_agreement, check_index_weights):
            try:
                findings += check(factors)
            except Exception as exc:               # noqa: BLE001
                log.debug('%s failed: %s', check.__name__, exc)

    order = {'error': 0, 'warning': 1, 'info': 2}
    return sorted(findings, key=lambda f: (order.get(f.severity, 3), -f.count))


def _example(e) -> str:
    # Most checks give (ticker, value) pairs; infinities and survivorship give
    # bare names, which the old `for t, v in` unpacked into an exception.
    return f'{e[0]}={e[1]}' if isinstance(e, tuple) and len(e) == 2 else str(e)


def to_frame(findings: list[Finding]) -> pd.DataFrame:
    if not findings:
        return pd.DataFrame()
    return pd.DataFrame([{
        'severity': f.severity, 'check': f.check, 'count': f.count,
        'examples': ', '.join(_example(e) for e in f.examples[:4]) or '—',
    } for f in findings])
