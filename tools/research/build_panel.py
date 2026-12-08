"""
Point-in-time research panel: every factor for every S&P 500 member at each
month-end, plus forward total returns over 1, 3 and 6 months.

Uses the same code path as a backtest (quant.backtest._preload + factors.build_all
with facts filtered to filed <= date), so nothing here can see the future.

    python build_panel.py 2020-01-31 2026-10-31 out.pkl
"""
import sys
import time
from datetime import timedelta

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd

import config
from data import yahoo
from data.universe import parse_spec
from quant import backtest as BT
from quant import common as C
from quant import engine as EN
from quant import factors as FA

start, end, out = sys.argv[1], sys.argv[2], sys.argv[3]
start, end = pd.to_datetime(start).date(), pd.to_datetime(end).date()
spec = parse_spec('SPY')

t0 = time.time()
pre = BT._preload(spec, start, end)
print(f'preloaded {len(pre.tickers)} names, {len(pre.facts):,} facts in {time.time()-t0:.0f}s', flush=True)

# Adjusted closes for forward returns (total return), all names + SPY.
px = yahoo.price_history(sorted(set(pre.tickers) | {config.BENCHMARK_TICKER}),
                         start=start - timedelta(days=10),
                         end=end + timedelta(days=200), field='adj_close')

# Month-end sessions: the last real session of each month in the window.
in_window = px.index[(px.index >= pd.Timestamp(start)) & (px.index <= pd.Timestamp(end))]
positions = [int(px.index.get_loc(in_window[p]))
             for p in C.signal_positions(in_window, 'M', include_first=False)]


def fwd(pos, months):
    """Return of a position entered config.EXECUTION_LAG sessions after the
    signal and held `months` x 21 sessions (quant.common.forward_returns);
    NaN until that has elapsed."""
    r = C.forward_returns(px, pos, C.months_to_sessions(months))
    return pd.Series(np.nan, index=px.columns) if r is None else r


frames, prev_fund, prev_d0 = [], None, None
for i, pos in enumerate(positions):
    d0 = px.index[pos].date()
    t1 = time.time()
    universe = spec.resolve(d0)
    facts_d0, changed = pre.factor_inputs(d0, prev_d0)
    stash = {}
    raw = FA.build_all(universe, d0, use_cache=False, _facts_all=facts_d0,
                       _data_version=pre.version, _prev_fund=prev_fund,
                       _changed_tickers=changed, _splits=pre.splits,
                       _splits_applied=True, _fund_stash=stash,
                       _bt_ohlc=pre.ohlc, _bt_insiders=pre.insiders,
                       _bt_events=pre.events)
    prev_fund, prev_d0 = stash.get('result'), d0
    raw = EN._apply_size_filters(raw, spec)
    raw = raw.copy()
    raw['n_universe'] = len(universe)
    for m in (1, 3, 6):
        r = fwd(pos, m)
        raw[f'fwd_{m}m'] = r.reindex(raw.index)
        raw[f'spy_{m}m'] = r.get(config.BENCHMARK_TICKER, np.nan)
    raw.insert(0, 'date', pd.Timestamp(d0))
    frames.append(raw.reset_index().rename(columns={'index': 'ticker'}))
    print(f'{i+1}/{len(positions)} {d0}: {len(universe)} members, {len(raw)} scored, '
          f'{raw["fwd_3m"].notna().sum()} with 3m return, {time.time()-t1:.0f}s', flush=True)
    if (i + 1) % 6 == 0 or i + 1 == len(positions):
        pd.concat(frames, ignore_index=True).to_pickle(out)

print(f'done in {(time.time()-t0)/60:.1f} min → {out}', flush=True)
