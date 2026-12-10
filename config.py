"""
Central configuration for the Quant Research Terminal.

Everything tunable lives here so strategy code never hardcodes a threshold.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

# Explicit path: cron and launchd start in another directory, and the
# scheduled email must read the same .env as an interactive run.
load_dotenv(Path(__file__).parent.resolve() / '.env')

# ─────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────

ROOT = Path(__file__).parent.resolve()
DB_DIR = ROOT / 'db'
CACHE_DIR = ROOT / 'cache'
REPORT_DIR = ROOT / 'reports' / 'out'
LOG_DIR = ROOT / 'logs'

for _d in (DB_DIR, CACHE_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# SQLAlchemy URL. Default is a local SQLite file; swap for a hosted libSQL/
# Postgres URL via the env var without touching any other code.
DATABASE_URL = os.environ.get('DATABASE_URL', f'sqlite:///{DB_DIR / "quant.sqlite"}')


# ─────────────────────────────────────────────
# DEMO MODE
# ─────────────────────────────────────────────
#
# A public demo runs without the login (QUANT_PASSWORD_HASH unset), so every
# visitor would be spending the owner's resources: ingestion fires hundreds
# of rate-limited SEC and Yahoo requests under the owner's SEC_USER_AGENT, the
# report builder can send mail through the owner's SMTP account to any
# address typed into the form, and each AI panel bills the owner's API key.
#
# DEMO_MODE closes those surfaces, keeps the shared portfolio and watch list
# read-only, and leaves everything that only reads the database untouched, so
# a published demo stays useful without being an open wallet. See
# deploy/README.md for what the demo can and cannot do.

DEMO_MODE = os.environ.get('DEMO_MODE', '').strip().lower() in ('1', 'true', 'yes')

# Backtests are CPU-bound and run inside the request, so a free-tier container
# with two cores needs a ceiling that a local machine does not.
DEMO_MAX_BACKTEST_YEARS = float(os.environ.get('DEMO_MAX_BACKTEST_YEARS', '3'))


# ─────────────────────────────────────────────
# TIMESTAMPS
# ─────────────────────────────────────────────

def utc_now() -> datetime:
    """Timezone-aware UTC timestamp for storage (naive after .replace)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def to_local(dt) -> datetime | None:
    """Convert a naive-UTC datetime to local time for display."""
    if dt is None:
        return None
    try:
        import pandas as pd
        if pd.isna(dt):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(dt, str):
        import pandas as pd
        dt = pd.to_datetime(dt)
    # Convert to a plain datetime so .astimezone() works uniformly
    if hasattr(dt, 'to_pydatetime'):
        dt = dt.to_pydatetime()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone().replace(tzinfo=None)


def local_fmt(dt, fmt: str = '%Y-%m-%d %H:%M') -> str:
    """Format a naive-UTC datetime as local time."""
    local = to_local(dt)
    return local.strftime(fmt) if local else '—'


# ─────────────────────────────────────────────
# HTTP / RATE LIMITING
# ─────────────────────────────────────────────

# SEC requires a descriptive User-Agent with contact info, and throttles at
# 10 req/s. We stay well under.
SEC_USER_AGENT = os.environ.get(
    'SEC_USER_AGENT', 'QuantResearchTerminal research@example.com'
)
BROWSER_USER_AGENT = 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36'

# Requests per second, per host. Yahoo is the fragile one — it rate-limited us
# during a handful of probe calls, so we keep the tap narrow and lean on cache.
RATE_LIMITS = {
    'data.sec.gov': 8.0,
    'www.sec.gov': 8.0,
    'efts.sec.gov': 5.0,
    'query1.finance.yahoo.com': 2.0,
    'query2.finance.yahoo.com': 2.0,
    'feeds.finance.yahoo.com': 2.0,
    'en.wikipedia.org': 5.0,
    'wikimedia.org': 5.0,
    'news.google.com': 2.0,
    'www.federalregister.gov': 5.0,
    'api.stlouisfed.org': 5.0,
    'fred.stlouisfed.org': 2.0,
    'api.nasdaq.com': 1.0,
    'finnhub.io': 1.0,
    'api.massive.com': 5 / 60,   # free Stocks Basic: 5 requests a minute
    '_default': 3.0,
}

HTTP_TIMEOUT = 30
HTTP_MAX_RETRIES = 4
HTTP_BACKOFF_BASE = 1.5  # seconds; exponential
CACHE_TTL_SECONDS = {
    'prices': 60 * 60 * 6,
    'sec_facts': 60 * 60 * 24 * 7,
    'submissions': 60 * 60 * 24,
    'lineage': 60 * 60 * 24 * 90,
    'profile': 60 * 60 * 12,
    'news': 60 * 30,
    'policy': 60 * 60 * 6,
    'members': 60 * 60 * 24 * 7,
    'macro': 60 * 60 * 6,
    'earnings': 60 * 60 * 12,
    '_default': 60 * 60,
}
CACHE_MAX_AGE_DAYS = {
    'submissions': 3,
    'lineage': 100,
    'sec_facts': 10,
    'prices': 3,
    'news': 3,
    'policy': 3,
    'macro': 3,
    'earnings': 3,
    '_default': 7,
}

MAX_WORKERS = 8  # concurrent fetches; SEC tolerates more than Yahoo


# ─────────────────────────────────────────────
# SECTOR NORMALIZATION  (fixes the silent gray-bar bug)
# ─────────────────────────────────────────────
#
# yfinance returns its own sector vocabulary ("Financial Services",
# "Consumer Cyclical"), while GICS — and the old SECTOR_COLORS dict — used
# "Financials" and "Consumer Discretionary". Unmapped names fell through to
# gray, which is why most bars rendered the same color. Normalize everything
# to GICS on the way in so downstream code only ever sees one vocabulary.

SECTOR_ALIASES = {
    # yfinance vocabulary -> GICS
    'technology': 'Information Technology',
    'information technology': 'Information Technology',
    'communication services': 'Communication Services',
    'consumer cyclical': 'Consumer Discretionary',
    'consumer discretionary': 'Consumer Discretionary',
    'consumer defensive': 'Consumer Staples',
    'consumer staples': 'Consumer Staples',
    'financial services': 'Financials',
    'financial': 'Financials',
    'financials': 'Financials',
    'healthcare': 'Health Care',
    'health care': 'Health Care',
    'industrials': 'Industrials',
    'industrial goods': 'Industrials',
    'basic materials': 'Materials',
    'materials': 'Materials',
    'energy': 'Energy',
    'utilities': 'Utilities',
    'real estate': 'Real Estate',
}

GICS_SECTORS = [
    'Information Technology',
    'Health Care',
    'Financials',
    'Consumer Discretionary',
    'Communication Services',
    'Industrials',
    'Consumer Staples',
    'Energy',
    'Utilities',
    'Materials',
    'Real Estate',
    'Unknown',
]


def normalize_sector(raw: str | None) -> str:
    """Map any provider's sector string onto the GICS vocabulary."""
    if not raw:
        return 'Unknown'
    return SECTOR_ALIASES.get(str(raw).strip().lower(), 'Unknown')


# ─────────────────────────────────────────────
# UNIVERSE / LIQUIDITY SCREENS
# ─────────────────────────────────────────────

INDEX_OPTIONS = {
    'SPY': 'S&P 500',
    'QQQ': 'NASDAQ 100',
    'DIA': 'Dow Jones 30',
    'IWM': 'Russell 2000 (sample)',
}

# CIKs of the ETF trusts, for authoritative N-PORT holdings.
INDEX_ETF_CIK = {
    'SPY': '0000884394',  # SPDR S&P 500 ETF Trust
    'QQQ': '0001067839',  # Invesco QQQ Trust, Series 1
    'IWM': '0001100663',  # iShares Trust
}

# Series names within multi-fund trusts. When set, only N-PORT filings whose
# <seriesName> matches are processed. Single-fund trusts (SPY, QQQ) need no
# filter because every filing belongs to the one fund.
INDEX_ETF_SERIES = {
    'IWM': 'iShares Russell 2000 ETF',
}

# Wikipedia pages carrying the constituent tables (used with the MediaWiki
# revision API to reconstruct point-in-time membership), newest home first.
# A list moves: the Dow's left its article after 2026-07-30 and the
# Nasdaq-100's moved too, so for months both read as no members and kept
# the last good snapshot. Older revisions are still read from the old page.
INDEX_WIKI_PAGE = {
    'SPY': ('List of S&P 500 companies',),
    'QQQ': ('List of NASDAQ-100 companies', 'Nasdaq-100'),
    'DIA': ('List of Dow Jones Industrial Average companies',
            'Dow Jones Industrial Average'),
}
# Indexes whose membership the daily run keeps current, whether or not the
# report screens them: a screen of any of them must not read a stale list.
TRACKED_INDEXES = ('SPY', 'QQQ', 'DIA', 'IWM')
# A membership list not confirmed against its source for this long is out of
# date: refreshed daily, so two days means the refresh is failing.
MEMBERS_MAX_AGE_DAYS = 2
# How many names each index resolves to, give or take dual-class lines and a
# pending change. Outside the range the membership read is broken, not the
# index: from 2026-12-05 the S&P 500 resolved to 479 names.
INDEX_SIZE = {'SPY': (495, 510), 'QQQ': (97, 104), 'DIA': (30, 30)}

# Defaults for the tradability screen. A signal you cannot fill is not a signal.
MIN_MARKET_CAP = 300_000_000     # USD
MIN_DOLLAR_ADV = 1_000_000       # USD, 20-day average
MIN_PRICE = 3.0                  # USD, avoids sub-penny microstructure
ADV_WINDOW = 20
# A name with no bar in this many sessions up to the screen date has stopped
# trading (acquired, delisted, halted); forward-filled, its last close would
# keep being scored as if current.
PRICE_STALE_SESSIONS = 3
# Former index members whose symbol the price provider now gives to another
# security, so a fetch would store that security's bars under the member's
# name. Never priced from the provider; quant/validate.check_member_prices
# finds new cases. Remove an entry if the symbol is reassigned to a company
# the store should price.
REUSED_SYMBOLS = {
    'PARA': 'Paramount Global trades as PSKY since August 2025; Yahoo\'s PARA '
            'is an unrelated instrument quoted near $100,000',
}


# ─────────────────────────────────────────────
# FACTOR CONSTRUCTION
# ─────────────────────────────────────────────

WINSORIZE_PCT = 0.01        # clip at 1st / 99th percentile before standardizing
MIN_SECTOR_MEMBERS = 5      # below this, fall back to size/sector regression
MIN_FACTOR_COVERAGE = 0.5   # a name needs >= half its factors to be scored
MAD_SCALE = 1.4826          # MAD -> sigma for a normal distribution

# Trading-day conventions. The old code used 35 rows for "1 month" (~7 weeks).
TRADING_DAYS = {
    '1W': 5, '1M': 21, '3M': 63, '6M': 126,
    '1Y': 252, '2Y': 504, '3Y': 756, '5Y': 1260,
}


# ─────────────────────────────────────────────
# BACKTEST
# ─────────────────────────────────────────────

BENCHMARK_TICKER = 'SPY'
RISK_FREE_RATE = 0.05             # annual fallback when no FRED T-bill data is stored
# Largest share of a shortlist or backtest portfolio that one sector may
# take. A ranking is sector-relative, but its very top can still be one
# theme: in spring 2026 thirteen of the twenty highest momentum scores were
# semiconductor and memory names. Concentration like that is a bet on a
# sector, not on the strategy, and it reverses all at once.
MAX_SECTOR_SHARE = 0.30
TRANSACTION_COST_BPS = 10.0      # one-way, per trade
SLIPPAGE_BPS = 5.0
# A signal is computed after a session's close and traded at the close this
# many sessions later. Trading on the very close the signal was computed
# from assumes you saw that close and traded in the same instant. Used by the
# backtest, the live track record, the IC study and the research panel alike
# (quant/common.py).
EXECUTION_LAG = 1
# A rank IC over fewer names than this is noise, not a measurement.
MIN_IC_NAMES = 8
DAYS_PER_YEAR = 365.25
# Rebalance / scan frequency codes and how many periods each makes a year.
REBALANCE_PERIODS_PER_YEAR = {'M': 12, 'Q': 4, 'SA': 2, 'A': 1}


# ─────────────────────────────────────────────
# SEC / XBRL
# ─────────────────────────────────────────────

# Tag maps live in data/taxonomy.py for independent testability. Re-exported
# here so existing imports (config.SEC_TAG_MAP) keep working.
from data.taxonomy import SEC_DEI_TAG_MAP, SEC_TAG_MAP  # noqa: E402, F401

# 8-K item codes worth treating as structured corporate events. These need no
# NLP at all — the SEC already classified them.
EIGHTK_ITEMS = {
    '1.01': ('strategy', 'Material definitive agreement'),
    '1.02': ('strategy', 'Termination of material agreement'),
    '2.01': ('strategy', 'Completion of acquisition or disposition'),
    '2.02': ('results', 'Results of operations'),
    '2.05': ('restructuring', 'Costs associated with exit or disposal'),
    '2.06': ('impairment', 'Material impairment'),
    '3.01': ('listing', 'Delisting / listing-rule noncompliance'),
    '4.01': ('audit', 'Change in certifying accountant'),
    '4.02': ('audit', 'Non-reliance on prior financials'),
    '5.02': ('management', 'Director / officer departure or appointment'),
    '5.07': ('governance', 'Shareholder vote results'),
    '7.01': ('disclosure', 'Regulation FD disclosure'),
    '8.01': ('disclosure', 'Other events'),
}

# Form 4 codes that carry signal: open-market purchases (P) and sales (S).
# Grants, exercises, gifts and tax withholding (A/M/G/F) are compensation noise.
INSIDER_SIGNAL_CODES = {'P', 'S'}


# ─────────────────────────────────────────────
# POLICY  (Federal Register agency -> affected GICS sectors)
# ─────────────────────────────────────────────

AGENCY_SECTOR_MAP = {
    'environmental-protection-agency': ['Energy', 'Utilities', 'Materials'],
    'energy-department': ['Energy', 'Utilities'],
    'federal-energy-regulatory-commission': ['Utilities', 'Energy'],
    'food-and-drug-administration': ['Health Care'],
    'health-and-human-services-department': ['Health Care'],
    'centers-for-medicare-medicaid-services': ['Health Care'],
    'federal-communications-commission': ['Communication Services', 'Information Technology'],
    'securities-and-exchange-commission': ['Financials'],
    'federal-reserve-system': ['Financials'],
    'treasury-department': ['Financials'],
    'internal-revenue-service': ['Financials'],
    'comptroller-of-the-currency': ['Financials'],
    'federal-deposit-insurance-corporation': ['Financials'],
    'consumer-financial-protection-bureau': ['Financials'],
    'industry-and-security-bureau': ['Information Technology'],
    'commerce-department': ['Information Technology', 'Industrials'],
    'transportation-department': ['Industrials', 'Consumer Discretionary'],
    'national-highway-traffic-safety-administration': ['Consumer Discretionary'],
    'federal-aviation-administration': ['Industrials'],
    'agriculture-department': ['Consumer Staples', 'Materials'],
    'labor-department': ['Industrials', 'Consumer Discretionary'],
    'defense-department': ['Industrials'],
    'homeland-security-department': ['Industrials'],
    'federal-trade-commission': ['Information Technology', 'Health Care', 'Consumer Discretionary'],
    'justice-department': ['Information Technology', 'Health Care'],
    'housing-and-urban-development-department': ['Real Estate', 'Financials'],
    'interior-department': ['Energy', 'Materials'],
}

# Theme keywords scanned across policy titles and abstracts.
POLICY_THEMES = {
    'tariff': ['tariff', 'duty', 'duties', 'import restriction', 'trade remedy', 'antidumping'],
    'export_control': ['export control', 'entity list', 'export administration', 'sanction'],
    'antitrust': ['antitrust', 'merger review', 'competition', 'monopol'],
    'subsidy': ['subsidy', 'subsidies', 'tax credit', 'grant program', 'incentive'],
    'tax': ['tax', 'withholding', 'revenue procedure', 'internal revenue'],
    'energy': ['emission', 'renewable', 'clean energy', 'drilling', 'pipeline', 'greenhouse'],
    'healthcare': ['medicare', 'medicaid', 'drug pricing', 'clinical', 'reimbursement'],
    'labor': ['overtime', 'minimum wage', 'labor standard', 'union', 'workplace safety'],
    'privacy': ['privacy', 'data protection', 'consumer data'],
    'ai': ['artificial intelligence', 'machine learning', 'automated system'],
}


# ─────────────────────────────────────────────
# NEWS / LLM
# ─────────────────────────────────────────────

# Longest a news refresh may take. Names not reached are first in line next
# time, after your holdings, watchlist and the current top picks.
NEWS_BUDGET_SECONDS = int(os.environ.get('QUANT_NEWS_BUDGET_SECONDS') or 900)
NEWS_LOOKBACK_DAYS = 30
MAX_NEWS_PER_TICKER = 25
ANTHROPIC_API_KEY = os.environ.get('ANTHROPIC_API_KEY')
LLM_MODEL = os.environ.get('LLM_MODEL', 'claude-opus-5')

# Google AI Studio. GOOGLE_API_KEY is accepted as an alias because that is
# what the Google SDKs read by default.
# Finnhub — optional, free tier (60 req/min). Fills market cap only for
# the multi-class filers whose consolidated share count SEC does not
# publish. Get a key at finnhub.io/register
FINNHUB_API_KEY = os.environ.get('FINNHUB_API_KEY')

# Massive (formerly Polygon.io) — optional, free Stocks Basic plan. Fills
# daily bars Yahoo leaves empty (data/massive.py). Get a key at massive.com
MASSIVE_API_KEY = (os.environ.get('MASSIVE_API_KEY') or '').strip() or None

GEMINI_API_KEY = (os.environ.get('GEMINI_API_KEY')
                  or os.environ.get('GOOGLE_API_KEY'))
GEMINI_MODEL = os.environ.get('GEMINI_MODEL', 'gemini-3.5-flash')

# 'low' keeps latency and cost down; the reasoning here is interpretation of
# numbers that are already computed, not derivation.
GEMINI_THINKING_LEVEL = os.environ.get('GEMINI_THINKING_LEVEL', 'low')

# auto | gemini | anthropic | off
LLM_PROVIDER = os.environ.get('LLM_PROVIDER', 'auto')

LLM_MAX_ARTICLES = int(os.environ.get('LLM_MAX_ARTICLES', '12'))

# Earnings reviews (nlp/earnings_review.py): one LLM call per new results
# filing. 'auto' runs them whenever an LLM key is configured; 'off' disables.
QUANT_LLM_REVIEWS = os.environ.get('QUANT_LLM_REVIEWS', 'auto')
QUANT_LLM_MAX_REVIEWS = int(os.environ.get('QUANT_LLM_MAX_REVIEWS', '25'))


# ─────────────────────────────────────────────
# EMAIL / REPORTS
# ─────────────────────────────────────────────

SMTP_SERVER = os.environ.get('SMTP_SERVER', 'smtp.gmail.com')
SMTP_PORT = int(os.environ.get('SMTP_PORT', 587))
SMTP_USER = (os.environ.get('SMTP_USER') or '').strip() or None

# Google presents an App Password as four groups of four ("abcd efgh ijkl
# mnop"). The spaces are display only — SMTP AUTH expects the 16 characters —
# so they are stripped here rather than leaving the user to discover that a
# copy-paste straight from Google fails authentication.
SMTP_PASS = (os.environ.get('SMTP_PASS') or '').replace(' ', '').strip() or None
FRED_API_KEY = os.environ.get('FRED_API_KEY')

# ── Daily routine (cli.py daily) ─────────────────────────────────
# Read here rather than by the shell script: .env holds values with spaces
# (SEC_USER_AGENT) that `source .env` would try to execute as commands.
QUANT_EMAIL = (os.environ.get('QUANT_EMAIL') or '').strip() or None
QUANT_INDEX = (os.environ.get('QUANT_INDEX') or 'SPY').strip().upper()

# ── Web access (app.py, core/auth.py) ────────────────────────────
# The UI listens on this computer only (127.0.0.1); a phone reaches it
# through `tailscale serve`. `python cli.py set-password` sets the login.
QUANT_USER = (os.environ.get('QUANT_USER') or 'admin').strip()
QUANT_PASSWORD_HASH = (os.environ.get('QUANT_PASSWORD_HASH') or '').strip() or None
QUANT_SECRET_KEY = (os.environ.get('QUANT_SECRET_KEY') or '').strip() or None
# Explicit bind address only. Deliberately not the generic HOST variable:
# some shells export HOST=<this Mac's name>, which would put the UI on the
# Wi-Fi without anyone asking for it.
QUANT_HOST = (os.environ.get('QUANT_HOST') or '').strip() or None
# Trust X-Forwarded-* from any peer, not only from a proxy on this computer.
# For Docker, where the host's proxy is the only way in (docker-compose.yml).
QUANT_BEHIND_PROXY = (os.environ.get('QUANT_BEHIND_PROXY') or '').strip().lower() in (
    '1', 'true', 'yes', 'on')

# ── Storage retention (core/maintenance.py: housekeeping) ───────
# Applied at the end of every routine run so disk use levels off instead of
# growing with each day. Nothing here touches prices, filings, fundamentals
# or index membership — the history backtests are built on.
RETENTION = {
    'factor_detail_days': 30,   # per-factor breakdown behind each screen run
    'daily_runs_days': 120,     # after this, keep one run per week per strategy
    'news_days': 180,           # articles (the digest and Intel read recent ones)
    'attention_days': 800,      # Wikipedia pageviews (the factor needs ~400)
    'cache_days': 30,           # downloaded responses not refreshed since
    'log_days': 30,
    'report_days': 180,         # daily / news report files (monthly ones are kept)
    'backups': 1,               # compressed database copies (~500 MB each): the
                                # newest replaces the old once it checks out
}

# Built-in scheduler (`python cli.py scheduler`, used by the Docker setup).
QUANT_TZ = (os.environ.get('QUANT_TZ') or 'America/New_York').strip()
# 18:30 New York: after the 16:00 close and post-market data, so the report
# carries the full trading day's prices, VIX, Treasury, and Form 4 filings.
QUANT_MORNING_TIME = (os.environ.get('QUANT_MORNING_TIME') or '18:30').strip()
QUANT_EVENING_TIME = (os.environ.get('QUANT_EVENING_TIME') or '23:00').strip()

# Names you hold or are watching. They lead the daily brief and the weekend
# digest, and are ingested even when they are not in QUANT_INDEX.
# Comma- or space-separated: QUANT_WATCHLIST=AAPL, MSFT, BRK.B
WATCHLIST = [
    t.strip().upper().replace('.', '-')
    for t in (os.environ.get('QUANT_WATCHLIST') or '').replace(',', ' ').split()
    if t.strip()
]


# ─────────────────────────────────────────────
# UI THEME
# ─────────────────────────────────────────────

SECTOR_COLORS = {
    'Information Technology': '#00d4ff',
    'Health Care': '#38ef7d',
    'Financials': '#f7c59f',
    'Consumer Discretionary': '#ff6b9d',
    'Industrials': '#ffd93d',
    'Communication Services': '#c77dff',
    'Consumer Staples': '#06d6a0',
    'Energy': '#ff9f43',
    'Utilities': '#74b9ff',
    'Materials': '#fd79a8',
    'Real Estate': '#a29bfe',
    'Unknown': '#636e72',
}
