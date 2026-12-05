"""
Scoring engine — universe + strategy + date -> ranked, persisted result.

Signals are horizon-aware, because the two horizons are answering different
questions:

  long  "Is this worth owning?" — graded on business quality and valuation.
        Exit is a broken thesis, so no price levels are emitted.
  mid   "Is this worth trading now?" — graded on trend, setup validity and
        timing, and every candidate carries a full plan with entry, stop,
        target, time stop and size.

Every run is written to the database so a later date can be compared against
it, which is what makes the -1M / -1Y comparison possible at all.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd

import config
from core import db
from data import sync as SY
from data.universe import UniverseSpec
from quant import factors as FA
from quant import strategies as ST
from quant import tradeplan as TP
from quant import transforms as T

log = logging.getLogger(__name__)


@dataclass
class RunResult:
    run_id: str
    as_of: date
    strategy: ST.Strategy
    scores: pd.DataFrame          # ranked, one row per name
    factor_detail: pd.DataFrame   # per factor/ticker scoring intermediates
    plans: pd.DataFrame           # mid-term only; empty for long-term
    universe: list[str]
    sync: SY.SyncReport | None = None     # what the pull phase did
    # Factors the strategy asked for that the data could not supply. Empty on a
    # healthy run; non-empty means the ranking is not the configured strategy.
    warnings: list[str] = field(default_factory=list)
    _fund_raw: pd.DataFrame | None = field(default=None, repr=False)

    @property
    def degraded(self) -> bool:
        return bool(self.warnings)

    @property
    def horizon(self) -> str:
        return self.strategy.horizon

    def top(self, n: int = 20) -> pd.DataFrame:
        """The shortlist: best-ranked first, no sector over its share."""
        return diversified_head(self.scores, n)


def diversified_head(scores: pd.DataFrame, n: int,
                     max_share: float | None = None) -> pd.DataFrame:
    """
    The first `n` rows of a ranking with at most `max_share` of them from
    any one sector (config.MAX_SECTOR_SHARE; at least two names). Names
    passed over stay in the ranking — only the shortlist skips them. Rows
    with no known sector are never capped, and the cap gives way rather
    than return fewer than `n` names.
    """
    if scores.empty or n <= 0:
        return scores.head(0)
    share = config.MAX_SECTOR_SHARE if max_share is None else max_share
    if 'sector' not in scores or share >= 1.0:
        return scores.head(n)
    cap = max(2, int(np.ceil(n * share)))
    n = min(n, len(scores))
    # The cap is a preference, not a rule that can leave the list short: in
    # a narrow universe (a single-sector screen, a small watchlist) it is
    # relaxed one name at a time until the shortlist is full.
    while True:
        taken: dict[str, int] = {}
        keep = []
        for ticker, sector in scores['sector'].items():
            known = isinstance(sector, str) and sector and sector != 'Unknown'
            if known and taken.get(sector, 0) >= cap:
                continue
            keep.append(ticker)
            if known:
                taken[sector] = taken.get(sector, 0) + 1
            if len(keep) == n:
                break
        if len(keep) == n or cap >= n:
            break
        cap += 1
    return scores.loc[keep]


# ─────────────────────────────────────────────
# SCORING
# ─────────────────────────────────────────────

def score_universe(raw: pd.DataFrame, strategy: ST.Strategy,
                   as_of: date | str | None = None
                   ) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Turn raw factor values into sector-relative scores and a composite.

    Returns (per-name scores, tidy per-factor detail, warnings).

    A factor that is empty across the whole universe does not simply drop out
    quietly: its weight is redistributed over the survivors, so the strategy
    that runs is not the strategy that was configured. That is reported rather
    than logged at debug, because the difference matters most in a backtest,
    where nobody is watching the log.
    """
    sectors = raw['sector'] if 'sector' in raw else pd.Series('Unknown', index=raw.index)
    size = raw['MARKET_CAP'] if 'MARKET_CAP' in raw else None

    warnings: list[str] = []
    avail = FA.factor_availability(raw, strategy.weights, as_of)
    degraded = avail[avail['status'].isin(('missing', 'empty', 'live_only'))]
    if not degraded.empty:
        total = sum(strategy.weights.values()) or 1.0
        lost = float(degraded['weight'].sum())
        for _i, r in degraded.iterrows():
            why = ('has no history — live snapshot only'
                   if r['status'] == 'live_only'
                   else f"{r['coverage']*100:.0f}% coverage")
            warnings.append(
                f"{r['factor']} unavailable ({why}), weight {r['weight']:g} dropped")
        warnings.append(
            f'{lost:g} of {total:g} weight ({lost/total*100:.0f}%) was dropped — '
            f'ranking reflects the remaining factors only')
        log.warning('%s at %s: %d/%d factors unavailable, %.0f%% of weight lost',
                    strategy.key, as_of, len(degraded), len(strategy.weights),
                    lost / total * 100)

    scored, detail = {}, []
    for name, weight in strategy.weights.items():
        if name not in raw.columns:
            log.debug('%s: factor %s unavailable', strategy.key, name)
            continue
        prepared = T.prepare_factor(
            raw[name], sectors=sectors, size=size,
            higher_is_better=FA.FACTOR_DIRECTION.get(name, True),
            method=strategy.neutralize,
        )
        scored[name] = prepared['sector_z']
        tidy = prepared.reset_index().rename(columns={'index': 'ticker'})
        tidy['factor'] = name
        detail.append(tidy)

    if not scored:
        warnings.append('no factor in this strategy had any data')
        return pd.DataFrame(), pd.DataFrame(), warnings

    factor_scores = pd.DataFrame(scored)
    weights = {k: v for k, v in strategy.weights.items() if k in factor_scores}
    composite, coverage = T.composite_score(factor_scores, weights)
    if strategy.invert:
        composite = -composite

    out = pd.DataFrame({
        'composite': composite,
        'coverage': coverage,
        'sector': sectors.reindex(composite.index),
    })
    out['rank'] = out['composite'].rank(ascending=False, method='min')
    out = out.sort_values('composite', ascending=False, na_position='last')

    detail_df = pd.concat(detail, ignore_index=True) if detail else pd.DataFrame()
    return out, detail_df, warnings


# ─────────────────────────────────────────────
# FILTERS
# ─────────────────────────────────────────────

def _drop_unpriced(raw: pd.DataFrame, as_of: date,
                   bt_ohlc: tuple | None = None) -> tuple[pd.DataFrame, str | None]:
    """
    Remove names whose prices stopped more than PRICE_STALE_SESSIONS ago.

    Price factors forward-fill, so a stock that stopped trading keeps its last
    close indefinitely: Bio-Techne's final bar was 2026-12-01 and it was still
    ranked on 2026-12-04. A name with no stored prices at all is a coverage
    gap, not a stopped listing, and is left to the factor coverage rules.
    Returns (kept rows, warning or None).
    """
    from core import market_calendar as MC
    if raw.empty:
        return raw, None
    ref = as_of if MC.is_trading_day(as_of) else MC.previous_trading_day(as_of)
    ref = min(ref, MC.last_completed_session())
    cutoff = ref
    for _ in range(max(1, config.PRICE_STALE_SESSIONS) - 1):
        cutoff = MC.previous_trading_day(cutoff)

    tickers = list(raw.index)
    if bt_ohlc is not None:
        close = bt_ohlc[0]
        cols = close.columns.intersection(tickers)
        recent = close.loc[pd.Timestamp(cutoff):pd.Timestamp(as_of), cols]
        priced = set(recent.columns[recent.notna().any()])
        hist = close.loc[:pd.Timestamp(as_of), cols]
        last = {t: hist[t].last_valid_index() for t in set(cols) - priced}
    else:
        ph = ','.join(f':t{i}' for i in range(len(tickers)))
        params = {f't{i}': t for i, t in enumerate(tickers)}
        have = db.read_sql(
            f'SELECT ticker, MAX(date) AS last FROM prices WHERE ticker IN ({ph}) '
            f'AND date <= :d GROUP BY ticker',
            {**params, 'd': str(as_of)}, parse_dates=['last'])
        last = dict(zip(have['ticker'], have['last']))
        priced = {t for t, d in last.items() if d.date() >= cutoff}

    stale = [t for t in tickers if t not in priced and last.get(t) is not None]
    if not stale:
        return raw, None
    shown = ', '.join(f'{t} (last {pd.Timestamp(last[t]).date()})'
                      for t in stale[:10])
    more = f' and {len(stale) - 10} more' if len(stale) > 10 else ''
    if len(stale) > 0.5 * (len(stale) + len(priced & set(tickers))):
        # Most of the universe going quiet at once is a failed ingest, not a
        # wave of delistings; dropping them would blank every screen.
        note = (f'prices for {len(stale)} of {len(tickers)} names stop before '
                f'{cutoff} — the price ingest looks broken; rankings use '
                f'older closes: {shown}{more}')
        log.warning('%s', note)
        return raw, note
    note = (f'{len(stale)} name(s) excluded — no price since {cutoff}: '
            f'{shown}{more}')
    log.warning('%s', note)
    return raw.drop(index=stale), note


def _apply_size_filters(raw: pd.DataFrame, spec: UniverseSpec) -> pd.DataFrame:
    """
    Apply the universe's size bounds against computed market caps.

    A name whose market cap could not be computed is kept rather than dropped:
    not knowing a company's size is not grounds for asserting it is too small.
    The Data tab reports how many names are in that position.
    """
    if 'MARKET_CAP' not in raw.columns:
        return raw
    if not (spec.min_market_cap or spec.max_market_cap):
        return raw

    mcap = pd.to_numeric(raw['MARKET_CAP'], errors='coerce')
    keep = pd.Series(True, index=raw.index)
    if spec.min_market_cap:
        keep &= mcap.isna() | (mcap >= spec.min_market_cap)
    if spec.max_market_cap:
        keep &= mcap.isna() | (mcap <= spec.max_market_cap)

    dropped = int((~keep).sum())
    if dropped:
        log.info('size filters removed %d of %d names', dropped, len(raw))
    return raw[keep]


FILTER_KEYS = frozenset({'min_above_ma200', 'rsi_max', 'rsi_min', 'min_market_cap',
                         'require_earnings_reaction', 'min_insider_buyers'})


def apply_filters(raw: pd.DataFrame, strategy: ST.Strategy) -> pd.Index:
    """Names that satisfy the strategy's hard gates."""
    keep = pd.Series(True, index=raw.index)
    f = strategy.filters
    unknown = set(f) - FILTER_KEYS
    if unknown:
        log.warning('%s: filters %s are not understood and do not apply',
                    strategy.key, sorted(unknown))

    if f.get('min_above_ma200') and 'ABOVE_MA200' in raw:
        keep &= raw['ABOVE_MA200'].fillna(0) >= 1
    if f.get('rsi_max') and 'RSI_14' in raw:
        keep &= raw['RSI_14'].fillna(50) <= f['rsi_max']
    if f.get('rsi_min') and 'RSI_14' in raw:
        keep &= raw['RSI_14'].fillna(50) >= f['rsi_min']
    if f.get('min_market_cap') and 'MARKET_CAP' in raw:
        mcap = pd.to_numeric(raw['MARKET_CAP'], errors='coerce')
        keep &= mcap.isna() | (mcap >= f['min_market_cap'])
    if f.get('require_earnings_reaction'):
        # Inside the drift window means a results 8-K in the last 63 days,
        # which is exactly when EARNINGS_REACTION exists.
        keep &= _col(raw, 'EARNINGS_REACTION').notna()
    if f.get('min_insider_buyers'):
        # Distinct open-market buyers in the window; no insider data is zero.
        keep &= _col(raw, 'INSIDER_CLUSTER').fillna(0) >= f['min_insider_buyers']

    return raw.index[keep]


def _col(raw: pd.DataFrame, name: str) -> pd.Series:
    """A numeric column, or all-NaN when the factor is absent."""
    if name not in raw:
        return pd.Series(np.nan, index=raw.index, dtype=float)
    return pd.to_numeric(raw[name], errors='coerce')


# ─────────────────────────────────────────────
# SIGNALS — LONG TERM
# ─────────────────────────────────────────────

def _long_term_signal(row: pd.Series) -> tuple[str, float, str]:
    """
    Grade a long-term holding from its composite rank plus context the
    composite does not contain: trend confirmation and insider activity.

    Raw factor values (ROIC, Piotroski, D/E, etc.) are already weighted into
    the composite, so re-scoring them here would double-count and can promote
    a mediocre-composite name into "Buy."

    Tiers come from the composite's *percentile* in the screened universe.
    They used to be absolute cut-offs (composite > 1.0 = "top decile"), but the
    composite is an average of z-scores whose spread shrinks with every extra,
    partly independent factor: an eleven-factor strategy almost never cleared
    1.0 while a five-factor momentum blend cleared it routinely. Buy counts
    were not comparable across strategies and "top decile" was often untrue.
    """
    score, reasons = 0.0, []
    pct = row.get('composite_pct', np.nan)

    if pct is not None and np.isfinite(pct):
        if pct >= 0.90:
            score += 3; reasons.append('Top-decile composite')
        elif pct >= 0.75:
            score += 2; reasons.append('Top-quartile composite')
        elif pct >= 0.50:
            score += 1; reasons.append('Above-median composite')
        elif pct >= 0.25:
            score -= 1; reasons.append('Below-median composite')
        else:
            score -= 2; reasons.append('Bottom-quartile composite')

    ma200 = row.get('PCT_VS_MA200')
    if ma200 is not None and np.isfinite(ma200):
        if ma200 > 0:
            score += 1; reasons.append(f'Uptrend (+{ma200*100:.0f}% vs 200d)')
        elif ma200 < -0.10:
            score -= 1; reasons.append('Well below 200-day MA')

    ins = row.get('INSIDER_NET_BUY')
    if ins is not None and np.isfinite(ins):
        if ins > 0.3:
            score += 1; reasons.append('Insiders net buyers')
        elif ins < -0.3:
            score -= 0.5; reasons.append('Insider selling')

    labels = [(5, '🟢 Strong Buy — accumulate'), (3, '🟢 Buy'),
              (1, '🟡 Hold / add on weakness'), (-1, '⚪ Neutral'),
              (-3, '🟠 Trim'), (float('-inf'), '🔴 Avoid')]
    label = next(l for t, l in labels if score >= t)
    return label, score, '; '.join(reasons)


# ─────────────────────────────────────────────
# SIGNALS — MID TERM
# ─────────────────────────────────────────────

def _mid_term_signal(row: pd.Series) -> tuple[str, float, str]:
    """
    Grade a mid-term trade from its composite rank plus regime indicators
    the composite does not contain: RSI timing, volatility regime, and
    insider conviction.

    Trend/momentum factors (MA200, MOM) are already in the composite, so
    they are not re-scored here.
    """
    score, reasons = 0.0, []
    pct = row.get('composite_pct', np.nan)

    # Percentile tiers, for the reason given in _long_term_signal.
    if pct is not None and np.isfinite(pct):
        if pct >= 0.90:
            score += 3; reasons.append('Top-decile setup')
        elif pct >= 0.75:
            score += 2; reasons.append('Strong setup')
        elif pct >= 0.50:
            score += 1; reasons.append('Positive setup')
        elif pct >= 0.30:
            score -= 0.5; reasons.append('Marginal setup')
        else:
            score -= 2; reasons.append('Weak setup')

    rsi = row.get('RSI_14')
    if rsi is not None and np.isfinite(rsi):
        if 45 <= rsi <= 65:
            score += 1; reasons.append(f'Constructive RSI ({rsi:.0f})')
        elif rsi > 78:
            score -= 1.5; reasons.append(f'Extended (RSI {rsi:.0f})')
        elif rsi < 30:
            score += 0.5; reasons.append(f'Oversold (RSI {rsi:.0f})')

    atr_pct = row.get('ATR_PCT')
    if atr_pct is not None and np.isfinite(atr_pct):
        if atr_pct > 0.06:
            score -= 1; reasons.append(f'Very volatile (ATR {atr_pct*100:.1f}%/day)')
        elif atr_pct < 0.015:
            score += 0.5; reasons.append('Orderly volatility')

    ins = row.get('INSIDER_NET_BUY')
    if ins is not None and np.isfinite(ins) and ins > 0.3:
        score += 1; reasons.append('Insiders net buyers')

    labels = [(5, '🟢 Enter — full size'), (3.5, '🟢 Enter — half size'),
              (2, '🟡 Watch for trigger'), (0, '⚪ No setup'),
              (float('-inf'), '🔴 Avoid')]
    label = next(l for t, l in labels if score >= t)
    return label, score, '; '.join(reasons)


def _avoid_signal(row: pd.Series) -> tuple[str, float, str]:
    """
    Grade a name on an avoid list (an inverted strategy).

    Rank 1 there is the *worst* name, so its signals must say avoid. Graded
    with the long/mid labels, the deteriorating-quality list used to tell you
    to "🟢 Enter — full size" on exactly the companies it had flagged, and
    the daily brief counted them as Buy signals in the consensus.
    """
    pct = row.get('composite_pct', np.nan)
    reasons = []
    pf = row.get('PIOTROSKI_F')
    if pf is not None and np.isfinite(pf) and pf <= 3:
        reasons.append(f'Piotroski {pf:.0f}/9')
    ma = row.get('PCT_VS_MA200')
    if ma is not None and np.isfinite(ma) and ma < 0:
        reasons.append(f'{ma*100:.0f}% below 200-day')
    ins = row.get('INSIDER_NET_BUY')
    if ins is not None and np.isfinite(ins) and ins < -0.3:
        reasons.append('Insiders net sellers')
    for col, text in (('EVENT_MANAGEMENT', 'Management change filed'),
                      ('EVENT_RESTRUCTURING', 'Restructuring filed')):
        v = row.get(col)
        if v is not None and np.isfinite(v) and v > 0:
            reasons.append(text)
    acc = row.get('ACCRUALS')
    if acc is not None and np.isfinite(acc) and acc > 0.05:
        reasons.append('Earnings well ahead of cash flow')
    if pct is not None and np.isfinite(pct) and pct >= 0.90:
        return '🔴 Avoid — deteriorating', -3.0, '; '.join(reasons)
    if pct is not None and np.isfinite(pct) and pct >= 0.75:
        return '🟠 Caution — weakening', -1.5, '; '.join(reasons)
    return '⚪ No flag', 0.0, '; '.join(reasons)


def generate_signals(scores: pd.DataFrame, raw: pd.DataFrame,
                     horizon: str, invert: bool = False) -> pd.DataFrame:
    """Attach horizon-appropriate signal, score and reasoning."""
    if scores.empty:
        return scores

    merged = scores.join(raw.drop(columns=['sector'], errors='ignore'), how='left')
    merged['composite_pct'] = merged['composite'].rank(pct=True)
    if invert:
        fn = _avoid_signal
    else:
        fn = _mid_term_signal if horizon == 'mid' else _long_term_signal

    results = [fn(row) for _i, row in merged.iterrows()]
    scores = scores.copy()
    scores['signal'] = [r[0] for r in results]
    scores['signal_score'] = [r[1] for r in results]
    scores['reasons'] = [r[2] for r in results]
    return scores


# ─────────────────────────────────────────────
# ORCHESTRATION
# ─────────────────────────────────────────────

def run(spec: UniverseSpec, strategy_key: str | ST.Strategy,
        as_of: date | str | None = None,
        top_n: int | None = None, persist: bool = True,
        plan_params: TP.PlanParams | None = None,
        sync: bool = False, sync_progress=None,
        _bt_facts: pd.DataFrame | None = None,
        _bt_data_version: str | None = None,
        _bt_prev_fund: pd.DataFrame | None = None,
        _bt_changed_tickers: set[str] | None = None,
        _bt_splits: pd.DataFrame | None = None,
        _bt_splits_applied: bool = False,
        _bt_ohlc: tuple | None = None,
        _bt_insiders: pd.DataFrame | None = None,
        _bt_events: pd.DataFrame | None = None) -> RunResult:
    """
    Score a universe from stored data.

    Reading and pulling are separate operations, and this is the read.
    Fetching lives in one place — the Data tab's refresh button, or
    `cli.py ingest` — so that screening, backtesting and comparing are pure
    database work: fast, reproducible, and unable to stall on a rate-limited
    provider mid-click.

    `sync=True` opts a caller into refreshing stale sources first; the CLI
    uses it for unattended runs. Historical as-of dates ignore it either way,
    since fetching *today's* data cannot inform a past date and would only
    invalidate caches.
    """
    as_of = pd.to_datetime(as_of or date.today()).date()
    strategy = ST.get(strategy_key)
    top_n = top_n or ST.HORIZONS[strategy.horizon]['default_holdings']

    # ── phase 1: pull ────────────────────────────────────────────
    # Membership first: the universe cannot be resolved until it is current.
    sync_report = None
    is_historical = as_of < date.today()
    if sync and not is_historical:
        sync_report = SY.sync(
            [], index=(spec.preset or None), sources=['members'],
            progress=sync_progress)

    universe = spec.resolve(as_of)
    if not universe:
        log.warning('universe resolved to zero names for %s', spec.describe())
        return RunResult(str(uuid.uuid4()), as_of, strategy,
                         pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), [],
                         sync_report)

    if sync and not is_historical:
        rest = SY.sync(universe, index=(spec.preset or None),
                       sources=[s for s in SY.ESSENTIAL + SY.OPTIONAL
                                if s != 'members'],
                       progress=sync_progress)
        sync_report.results.extend(rest.results)
        sync_report.seconds += rest.seconds
    elif is_historical:
        log.info('as_of %s is historical — reading stored data only', as_of)

    # ── phase 2: read ────────────────────────────────────────────
    log.info('run: %s | %s | %d names | as_of %s',
             strategy.name, spec.describe(), len(universe), as_of)

    fund_stash: dict = {}
    raw = FA.build_all(universe, as_of,
                       _facts_all=_bt_facts,
                       _data_version=_bt_data_version,
                       _prev_fund=_bt_prev_fund,
                       _changed_tickers=_bt_changed_tickers,
                       _splits=_bt_splits,
                       _splits_applied=_bt_splits_applied,
                       _fund_stash=fund_stash,
                       _bt_ohlc=_bt_ohlc,
                       _bt_insiders=_bt_insiders,
                       _bt_events=_bt_events)
    if raw.empty:
        return RunResult(str(uuid.uuid4()), as_of, strategy,
                         pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), universe,
                         sync_report)

    # Size filters are applied here, not during universe resolution. At
    # resolve time the only market caps available are stored snapshots, which
    # cover a handful of names; here we have a computed cap for almost the
    # whole universe. Filtering early on what is mostly unknown either drops
    # everything or nothing — both were observed.
    raw = _apply_size_filters(raw, spec)
    if raw.empty:
        log.warning('size filters removed every name for %s', spec.describe())
        return RunResult(str(uuid.uuid4()), as_of, strategy,
                         pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), universe,
                         sync_report)
    raw, unpriced = _drop_unpriced(raw, as_of, _bt_ohlc)
    data_notes = [unpriced] if unpriced else []
    if raw.empty:
        return RunResult(str(uuid.uuid4()), as_of, strategy,
                         pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), universe,
                         sync_report, data_notes)

    if strategy.is_meta:
        # Agreement between other strategies, scored on this same factor
        # frame — the members are re-ranked here, not read from stored runs,
        # so a backtest date sees only what each member could see then.
        from quant import consensus as CONS
        raw_eligible = raw
        scores, detail, warnings = CONS.score(raw, strategy, as_of)
        warnings = data_notes + warnings
        if scores.empty:
            return RunResult(str(uuid.uuid4()), as_of, strategy,
                             pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
                             universe, sync_report, warnings)
        scores = CONS.signals(scores, strategy)
    else:
        eligible = apply_filters(raw, strategy)
        if len(eligible) == 0:
            log.warning('all %d names filtered out by %s gates', len(raw), strategy.key)
            return RunResult(str(uuid.uuid4()), as_of, strategy,
                             pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), universe,
                             sync_report)
        log.info('filters: %d/%d names eligible', len(eligible), len(raw))

        raw_eligible = raw.loc[eligible]
        scores, detail, warnings = score_universe(raw_eligible, strategy, as_of)
        warnings = data_notes + warnings
        if scores.empty:
            return RunResult(str(uuid.uuid4()), as_of, strategy,
                             pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), universe,
                             sync_report, warnings)

        scores = generate_signals(scores, raw_eligible, strategy.horizon,
                                  invert=strategy.invert)
    scores = scores.dropna(subset=['composite'])
    scores['rank'] = range(1, len(scores) + 1)

    # Carry through the display columns the UI needs.
    for col in ('name', 'PRICE', 'MARKET_CAP', 'RSI_14', 'PCT_VS_MA200',
                'ATR_PCT', 'MA50', 'MA200', 'ATR_14', 'EARNINGS_YIELD',
                'ROIC', 'PIOTROSKI_F', 'DIVIDEND_YIELD', 'MOM_12_1', 'VOL_1Y'):
        if col in raw_eligible.columns:
            scores[col] = raw_eligible[col].reindex(scores.index)

    plans = pd.DataFrame()
    # An avoid list gets no long entry, stop or target.
    if strategy.needs_trade_plan:
        shortlist = diversified_head(scores, top_n)
        plans = TP.build_plans(
            raw_eligible.loc[raw_eligible.index.intersection(shortlist.index)],
            as_of, setup=strategy.setup, params=plan_params)
        if not plans.empty:
            for col in ('entry', 'stop', 'target', 'weight_pct',
                        'stop_pct', 'target_pct', 'entry_type', 'invalidation'):
                scores[col] = plans[col].reindex(scores.index)

    run_id = str(uuid.uuid4())
    if persist:
        _persist(run_id, as_of, spec, strategy, universe, scores, detail)

    return RunResult(run_id, as_of, strategy, scores, detail, plans, universe,
                     sync_report, warnings,
                     _fund_raw=fund_stash.get('result'))


def superseded_runs(conn, strategy_key: str, as_of: date,
                    spec_json: str) -> list[str]:
    """Stored runs a new run of the same strategy, date and universe replaces."""
    from sqlalchemy import text
    rows = conn.execute(text(
        'SELECT run_id FROM runs WHERE strategy = :s AND as_of = :d '
        'AND universe_spec_json = :u'),
        {'s': strategy_key, 'd': str(as_of), 'u': spec_json}).fetchall()
    return [r[0] for r in rows]


def delete_runs(conn, run_ids: list[str]) -> int:
    """Remove runs together with their scores and factor detail."""
    from sqlalchemy import bindparam, text
    if not run_ids:
        return 0
    for table in ('factor_scores', 'scores', 'runs'):
        conn.execute(
            text(f'DELETE FROM {table} WHERE run_id IN :ids')
            .bindparams(bindparam('ids', expanding=True)),
            {'ids': list(run_ids)})
    return len(run_ids)


def _persist(run_id: str, as_of: date, spec: UniverseSpec,
             strategy: ST.Strategy, universe: list[str],
             scores: pd.DataFrame, detail: pd.DataFrame) -> None:
    """
    Store the run so future dates can be compared against it.

    One transaction, and one stored run per (strategy, as-of date, universe).

    Every run used to get a fresh id and nothing was ever replaced. The
    scheduled routine screens every strategy twice a day, and each S&P 500
    run writes ~500 score rows and ~5,000 factor rows, so the tables grew by
    well over 100k rows a day of near-identical copies that only the newest
    of was ever read. The three writes were also separate transactions: a
    failure between them left a run with no scores, which the report then
    skipped instead of falling back to an earlier run.
    """
    spec_json = spec.to_json()
    with db.connect() as conn:
        replaced = delete_runs(
            conn, superseded_runs(conn, strategy.key, as_of, spec_json))

        db.upsert(db.runs, [{
            'run_id': run_id, 'as_of': as_of, 'strategy': strategy.key,
            'universe_spec_json': spec_json,
            'universe_tickers': ','.join(universe),
            'params_json': json.dumps(
                strategy.weights if not strategy.is_meta else {
                    'components': {k: list(v) for k, v in strategy.components.items()},
                    'factor_votes': strategy.factor_votes,
                    'veto': list(strategy.veto), 'vote_pct': strategy.vote_pct}),
            'universe_n': len(universe), 'created_at': config.utc_now(),
        }], conn=conn)

        db.upsert(db.scores, [{
            'run_id': run_id, 'ticker': t,
            'composite': _num(r.get('composite')), 'rank': int(r.get('rank', 0)),
            'signal': r.get('signal'), 'signal_score': _num(r.get('signal_score')),
            'reasons': r.get('reasons'), 'coverage': _num(r.get('coverage')),
            'sector': r.get('sector'),
        } for t, r in scores.iterrows()], conn=conn)

        if not detail.empty:
            db.upsert(db.factor_scores, [{
                'run_id': run_id, 'ticker': r['ticker'], 'factor': r['factor'],
                'raw': _num(r.get('raw')), 'winsorized': _num(r.get('winsorized')),
                'z': _num(r.get('z')), 'sector_z': _num(r.get('sector_z')),
                'pct_rank': _num(r.get('pct_rank')),
            } for _i, r in detail.iterrows()], conn=conn)

    log.info('persisted run %s (%d names%s)', run_id[:8], len(scores),
             f', replaced {replaced} earlier run(s) for {as_of}' if replaced else '')


def _num(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else None
    except (TypeError, ValueError):
        return None
