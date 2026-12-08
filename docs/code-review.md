# Code review — structure, consistency, correctness

Scope: the whole repository at `d0619ce` (~35k lines of Python). Method: read
the core, data, quant and auth layers by hand; ran `ruff`, `vulture` and
`pylint --enable=duplicate-code`; ran the suite (708 passed, 5 skipped);
reproduced every bug below with a minimal script before listing it.

Overall the codebase is in good shape: point-in-time discipline is careful,
comments explain *why*, there is no verbatim copy-paste (pylint finds no
6-line duplicate), and dead code is near zero (vulture: one unused variable).
The problems are mostly **the same concept implemented several ways in
several places**, and a few correctness bugs that sit at those seams.

Severity: **P1** wrong results or a security hole · **P2** latent bug or
inconsistency that will bite · **P3** cleanliness / efficiency.

---

## P1 — fix first

### 1. `db.upsert` silently drops and nulls data on mixed-key batches
`core/db.py:577-597`

SQLAlchemy's multi-row `VALUES` takes its column list from the **first**
dict. `supplied` is the union of keys, so `ON CONFLICT DO UPDATE` sets every
supplied column from `excluded`, which is NULL for any row whose column was
dropped.

```python
upsert(t, [{'k':'x','a':1,'b':1}, {'k':'y','a':2,'b':2}])
upsert(t, [{'k':'x','a':10}, {'k':'y','a':20,'b':99}])
# → [('x', 10.0, None), ('y', 20.0, None)]   b=99 lost, x.b erased
```

The docstring promises the opposite ("one that omits it does not intend to
erase it"). `data/yahoo.py:849` already works around it with a hand-written
per-row `UPDATE`, one transaction per ticker.

**Fix:** group a batch by `frozenset(row.keys())` and issue one statement per
group. Then delete `_enrich_securities` and use `upsert` there.

### 2. Factor cache can serve stale frames after in-place updates
`quant/factorcache.py:63-102`

`data_version()` relies on `COUNT(*)` and `MAX(rowid)` "so that in-place
updates … still invalidate the cache". In SQLite an
`INSERT … ON CONFLICT DO UPDATE` changes neither (verified). In-place writes
that happen today:

* an insider re-parse (`INSIDER_PARSE_VERSION` bump rewrites `flags`), which
  feeds `INSIDER_NET_BUY` / `INSIDER_CLUSTER`
* `securities.sector` changes (see #4), which feed every sector-neutral z-score
* re-adjusted `adj_close` on existing bars

A stale frame is served until an unrelated row is added.

**Fix:** keep a single `data_epoch` row (a `meta` table) that `db.upsert`,
`db.execute` and deletes increment inside the same transaction. That is
correct by construction, and also cheaper than the current 15 sub-queries,
several of which are `COUNT(*)` over million-row tables on the "0.2 s cached"
path.

### 3. Open redirect after login
`core/auth.py:250-255, 338`

`_safe_next('/\t/evil.com')` passes the check and is emitted verbatim in
`Location`. Browsers strip tab and newline when parsing a URL, so the browser
goes to `//evil.com`. `'/\n/x'` also passes and makes Werkzeug raise, so the
request returns a 500. The value comes straight from `?next=` on the login
page.

**Fix:** reject any character `< 0x20` or `\x7f`, then require
`urlsplit(target)` to have no scheme and no netloc.

### 4. Two sources fight over `securities`
`data/sec.py:311-324` vs `data/yahoo.py:824-839`

* **`sector`:** SEC (every 30 days) writes the SIC-derived sector, and Yahoo
  (daily) overwrites it. The comment says Yahoo "only fills gaps", but the
  `UPDATE` is unconditional. A name's sector, and therefore its sector-relative
  scores, depends on which job ran last.
* **`country`:** SEC writes `'US'` and Yahoo writes `'United States'`. The
  universe filter `country in (...)` (`data/universe.py:117`) matches one
  vocabulary or the other.
* **`is_adr`:** SEC resets it to `0` on every refresh, undoing Yahoo's value.
* **`first_seen`:** set to `date.today()` through an upsert with
  update-on-conflict, so it is rewritten on every refresh and never means
  "first seen".

**Fix:** decide which source owns each column. Then Yahoo writes with
`COALESCE(col, :val)` (gap-fill only), `first_seen` goes in with
`on_conflict='ignore'` semantics, and country is normalised to ISO codes in
one function.

### 5. CLI `review` ignores the ticker convention
`cli.py:834, 850`

`[t.upper() for t in args.tickers]` sends `BRK.B` while the store holds
`BRK-B`, so `review --tickers BRK.B` silently finds nothing. Every other entry
point maps `.` to `-`. This is a symptom of #7.

---

## P2 — inconsistencies that will bite

### 6. The degraded-strategy warning can be false
`quant/factors.py:932`, `quant/engine.py:125-144`

On a historical date, any non-`ok` factor in `LIVE_ONLY_FACTORS`, **including
`sparse` (10–50% coverage)**, is relabelled `live_only`. The engine counts it
as "weight dropped" in the warning, but the scoring loop only skips factors
absent from `raw.columns`, so the sparse factor is still scored. Either skip
what you report as dropped, or report only what you skip. The same applies to
`empty`.

### 7. Ticker normalisation exists in seven variants
`config.py:442`, `data/sec.py:72,82,140`, `data/earnings.py:58`,
`quant/portfolio.py:46`, `data/members.py:56`, `cli.py:834,850`

The variants differ in whether they strip whitespace, map `/`, remove
zero-width spaces and validate. Keep one `normalize_ticker()` (the
`data/members.py` version is the most complete; move it to `core/`) and call
it at every boundary: CLI arguments, UI inputs, provider payloads, and
`.env`.

### 8. "Latest run" is defined six ways; no run repository
`reports/builder.py:93,501,520`, `quant/track.py:50`,
`ui/pages/intel.py:244,281`, `data/news.py:300`

The variants order by `as_of, created_at`, by `created_at` only, or by
`rowid`. Some pin the universe and some don't. Two of them show the problem:

* `intel._latest_screen_context` promises "across all strategies" but takes
  `LIMIT 5` rows and then dedupes. With twice-daily runs, that is one to three
  strategies, chosen arbitrarily, and possibly from a narrow ad-hoc universe.
* `news.py:300` takes the top 20 of *every* run at `MAX(as_of)`, across all
  universes and including avoid lists.

**Fix:** add `quant/runs.py`, owning `persist`, `delete_runs`,
`superseded_runs` (now in `engine.py`), `latest_run(strategy, on_or_before,
spec)`, `run_scores(run_id)` and `latest_runs_for_ticker(ticker, spec)`. Route
every caller through it.

### 9. Ingest bookkeeping is half-wired
`data/sync.py`

* `SourceResult.failed_keys` is **never populated**. The "N ticker(s) failed"
  summary and the Data tab's *failed* column are dead, while per-ticker
  failures recorded with `record_ingest(error=…)` never reach the report.
* Global sources key `ingest_log` by **today's date** (`securities`,
  `policy`, `attention`, `profiles`, `market_caps`). The table gains one row
  per source per day, and "keys tracked" in `freshness()` counts days rather
  than keys.
* `policy` is recorded twice: by `policy.py:138` (key = date) and by
  `sync.py:369` (key = `federal_register`).
* On exception, `sync()` records the error under `index or 'all'` even for
  per-ticker sources, which creates a phantom key.
* `_sync_one` mixes three dispatch styles: an `if` chain with four
  near-identical global-source blocks, a special case, and a lambda table.
  Moving `fetch` and `global_key` onto `Source` would collapse it to one path
  and make the bookkeeping uniform.

### 10. Time zones: two conventions and no single "today"
* 11 calls to `datetime.utcnow()` (deprecated since 3.12) alongside 13 calls
  to `config.utc_now()`. Use `utc_now()` everywhere.
* 78 calls to `date.today()` use the *process* time zone, while the scheduler
  is defined by `QUANT_TZ`. This is correct only because Docker sets `TZ`; a
  launchd or cron host in another zone gets the wrong "today" for `as_of` and
  `is_historical`. Add `config.today()` based on `QUANT_TZ` and use it
  everywhere.
* `sync.freshness()` converts to `US/Eastern`, and then `config.local_fmt`
  converts again to the machine zone, so the first conversion does nothing
  and `QUANT_TZ` is ignored. `config.to_local` should convert to `QUANT_TZ`.
* `news.py:117` uses `tz_localize(None)` on an aware timestamp. That drops the
  offset without converting, so `-05:00` becomes wrong by five hours. It is
  correct today only because Yahoo sends `Z`. Use
  `tz_convert('UTC').tz_localize(None)`.

### 11. Backtest internals leak through public signatures
`quant/engine.py:424-436`, `quant/factors.py:783-795`,
`tools/research/build_panel.py:79`

`engine.run()` takes nine private `_bt_*` keyword arguments and passes them to
`build_all()`, which fans them out to three builders. `_Preload`
(`quant/backtest.py:143`) already *is* that context. Make it a public
`PointInTimeContext`, pass `ctx=` through, and the research tool no longer
reaches into private parameters.

### 12. Smaller correctness risks
* `price_factors`: `px.ffill()` has no `limit` (`quant/factors.py:190`). A
  halted or delisted name keeps its last price for up to 500 days, so it stays
  rankable with shrinking volatility. Use `limit=5` or similar.
* `ABOVE_MA200`: `(NaN > 0).astype(float)` turns "unknown" into `0.0`.
* `core/jobs.py:127-139`: if `Popen` raises, the log handle leaks; `start()`
  returns `_current` after releasing the lock (return the local `job`);
  `cancel()` terminates only the child, not its process group
  (`os.killpg`).
* `db.upsert` has a fixed `chunk=2000`. `profile_snapshots` has 21 columns,
  which gives 42k bound parameters, above SQLite's 32,766 limit. Today it is
  saved by the universe size. Derive the chunk size from the column count.
* `core/http.py`: the cache key ignores `headers`, and concurrent writers of
  one URL share a single `.tmp` path. Use a unique temp name.
* `core/auth.py`: `_failures` is never pruned (unbounded per-IP growth), and
  lockout is per IP only. Through a public tunnel, a rotating-IP guesser is
  unlimited; add a global back-off.

---

## P3 — cleanliness and efficiency

| # | Issue | Where | Suggestion |
|---|---|---|---|
| 13 | Numeric coercion written five times, in two incompatible flavours (NaN vs None) | `engine._num`, `sec._num`, `yahoo._f`, `fundamentals._as_float`, `portfolio._f` | One `core/num.py` with `finite_or_none()` and `as_float_nan()` |
| 14 | Percent/money formatters duplicated | `cli._fmt_pct`, `portfolio._pct`, `builder._fmt_money` | One `core/fmt.py` used by CLI, UI and email |
| 15 | `IN (:t0,:t1,…)` hand-built at 25 sites; `engine`/`maintenance` use `bindparam(expanding=True)` | `data/*`, `quant/*`, `nlp/*` | `db.read_sql(..., {'ids': list})` with expanding params everywhere |
| 16 | Six identical "empty `RunResult`" constructions | `quant/engine.py:467-535` | `_empty(as_of, strategy, universe, sync, warnings)` |
| 17 | `iterrows()` to persist ~5k factor rows per run, ~15 strategies twice daily | `engine._persist`, `engine.generate_signals` | `df.replace({np.nan: None}).to_dict('records')`; vectorise tiers with `np.select` |
| 18 | `score_universe` computes `rank`, then `run()` overwrites it | `engine.py:166, 539` | Compute once |
| 19 | `row.get(x)` + `is not None and np.isfinite(...)` repeated ~12× in signal grading | `engine.py:256-385` | `_finite(row, key)` helper; tier tables as data |
| 20 | Theme colours re-typed as hex literals (e.g. `#38ef7d` ×21) despite `ui/theme.py` | `reports/builder.py`, `methodology.py`, `config.py`, `auth.py` | Import `theme.POS/NEG/WARN/INFO` |
| 21 | Very long functions mixing query, computation and HTML | `intel._load_company` 260 lines, `builder._gather_cross_strategy` 252, `render_monthly` 221, `render_daily` 212 | Split into gather → model → render; this is where #8 belongs |
| 22 | `CODE_VERSION` bumped by hand when factor code changes (already 19) | `factorcache.py:57` | Hash the source of `quant/factors.py`, `fundamentals.py` and `transforms.py` into the key |
| 23 | Import-time side effects | `factorcache.py:35` (`mkdir`) | Create the directory lazily in `save()` |
| 24 | `get_engine()` initialisation not thread-safe; Dash serves on threads | `core/db.py:435` | Guard with a lock |
| 25 | Bare `except Exception` returning defaults that hide schema errors | `db.table_counts`, `intel._latest_*`, `builder._is_avoid` | Catch narrowly, or at least log |
| 26 | `FACTOR_DIRECTION.get(name, True)` silently defaults | `engine.py:152`, `builder.py:132`, `research/lib.py:45` | Index with `[name]`; tests already enforce coverage |
| 27 | Lint: duplicate set members, `v == v` NaN idiom, zero-width space literal, unused imports in tests | `nlp/summarize.py:33`, `cli.py:725,958,961`, `data/members.py:67`, `tests/test_data.py` | `ruff check --fix`; use `pd.notna`, `'​'` |

---

## Suggested order

1. **#1, #3, #5.** Small, contained, and each needs a regression test.
2. **#2, then #4.** #4 creates the in-place writes that #2 fails to see. Fix
   ownership first, then add the epoch counter.
3. **#7, #8, #10.** Introduce `core/tickers.py`, `quant/runs.py` and
   `config.today()`. Most P3 items then shrink as callers move over.
4. **#9, #11.** Make `Source` declarative and thread one context object
   through the scoring path.
5. Sweep the P3 table, then add `ruff` (rules `F,B,SIM,PERF,UP`) to CI so
   these don't regrow.
