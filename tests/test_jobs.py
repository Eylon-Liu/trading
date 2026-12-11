"""Background jobs started from the Control tab."""

from __future__ import annotations

import time

import pytest

import config
from core import jobs as JOBS


@pytest.fixture(autouse=True)
def _demo_mode_off(monkeypatch):
    """Pin DEMO_MODE off for this module.

    JOBS.start refuses every action under DEMO_MODE, so a developer with it
    exported would watch the job tests fail on the demo gate rather than on
    anything they were testing. The two demo tests set it themselves.
    """
    monkeypatch.setattr(config, 'DEMO_MODE', False)


@pytest.fixture
def runner(tmp_path, monkeypatch):
    monkeypatch.setattr(JOBS, 'LOG_DIR', tmp_path / 'jobs')
    monkeypatch.setattr(JOBS, 'ACTIONS', {
        'quick': JOBS.Action('quick', '⚡ Quick', ('strategies',), 'lists strategies'),
        'slow': JOBS.Action('slow', '⏳ Slow', ('-v', 'freshness'), 'checks freshness'),
    })
    monkeypatch.setattr(JOBS, '_current', None)
    monkeypatch.setattr(JOBS, '_history', [])
    yield
    job = JOBS.current()
    if job and job.proc:
        job.proc.kill()


def _wait(timeout=60):
    end = time.time() + timeout
    while JOBS.current() is not None and time.time() < end:
        time.sleep(0.2)


def test_runs_a_whitelisted_command_and_logs_it(runner):
    job = JOBS.start('quick')
    assert job.running
    _wait()
    done = JOBS.history()[0]
    assert done.returncode == 0 and not done.running
    out = JOBS.tail(done.log_path)
    assert '$ python cli.py strategies' in out
    assert 'buffett' in out


def test_one_job_at_a_time(runner):
    JOBS.start('slow')
    with pytest.raises(RuntimeError, match='still running'):
        JOBS.start('quick')
    _wait()


def test_only_listed_actions_can_run(runner):
    with pytest.raises(KeyError):
        JOBS.start('rm -rf /')


def test_cancel(runner):
    JOBS.start('slow')
    assert JOBS.cancel() is True
    _wait()
    assert JOBS.history()[0].returncode != 0 or JOBS.history()[0].finished


def test_tail_reads_only_the_end(tmp_path):
    f = tmp_path / 'big.log'
    f.write_text('\n'.join(f'line {i}' for i in range(100_000)))
    out = JOBS.tail(f, 3)
    assert out.splitlines() == ['line 99997', 'line 99998', 'line 99999']


def test_every_real_action_is_a_known_cli_command():
    import cli
    parser = cli.build_parser()
    for a in JOBS.ACTIONS.values():
        args = [x for x in a.args if not x.startswith('-v')]
        parser.parse_args(args)                    # raises SystemExit if invalid


# ── built-in scheduler (Docker / servers) ────────────────────────

from datetime import datetime, timezone   # noqa: E402


def _utc(s):
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


def test_nothing_due_before_the_morning_run(monkeypatch):
    import cli
    import config
    monkeypatch.setattr(config, 'QUANT_MORNING_TIME', '07:00')
    monkeypatch.setattr(config, 'QUANT_EVENING_TIME', '18:30')
    due, nxt = cli.scheduled_runs(_utc('2026-11-10T11:30:00'), 'America/New_York')
    assert due == [] and (nxt.hour, nxt.minute) == (7, 0)


def test_a_restart_shortly_after_still_sends_the_email(monkeypatch):
    import cli
    import config
    monkeypatch.setattr(config, 'QUANT_MORNING_TIME', '07:00')
    due, _ = cli.scheduled_runs(_utc('2026-11-10T13:20:00'), 'America/New_York')
    assert due == ['morning']                          # 08:20 ET, within 3h
    due, _ = cli.scheduled_runs(_utc('2026-11-10T13:20:00'), 'America/New_York',
                                last_done={'morning': '2026-11-10'})
    assert due == []                                   # already ran today


def test_evening_prep_is_weekdays_only(monkeypatch):
    import cli
    import config
    monkeypatch.setattr(config, 'QUANT_MORNING_TIME', '08:45')
    monkeypatch.setattr(config, 'QUANT_EVENING_TIME', '18:30')
    due, nxt = cli.scheduled_runs(_utc('2026-11-14T23:40:00'), 'America/New_York')
    assert 'evening' not in due                        # Saturday 18:40 ET
    assert nxt.weekday() == 6 and (nxt.hour, nxt.minute) == (8, 45)   # Sunday morning


def test_times_follow_the_configured_zone_across_dst(monkeypatch):
    import cli
    import config
    monkeypatch.setattr(config, 'QUANT_MORNING_TIME', '07:00')
    # 7:00 New York is 11:00 UTC in summer and 12:00 UTC in winter.
    assert cli.scheduled_runs(_utc('2026-07-14T11:05:00'), 'America/New_York')[0] == ['morning']
    assert cli.scheduled_runs(_utc('2026-11-10T11:05:00'), 'America/New_York')[0] == []


def test_demo_mode_refuses_every_job(monkeypatch):
    import config
    from core import jobs
    monkeypatch.setattr(config, 'DEMO_MODE', True)
    for key in jobs.ACTIONS:
        with pytest.raises(RuntimeError, match='demo'):
            jobs.start(key)
    assert jobs.current() is None


def test_demo_mode_keeps_the_portfolio_read_only(monkeypatch):
    """The demo serves one shared database; a visitor's edit is everyone's."""
    import config
    from quant import portfolio as PF
    from ui.pages import portfolio as page
    monkeypatch.setattr(config, 'DEMO_MODE', True)
    for name in ('add_lot', 'close', 'set_levels', 'watch_add', 'watch_remove'):
        monkeypatch.setattr(PF, name, lambda *a, **k: pytest.fail('wrote'))
    act = getattr(page._act, '__wrapped__', page._act)
    msg, _version = act(1, None, None, None, None, 'AAPL', 1, 100, None, None,
                        None, None, None, None, None, None, None, 0)
    assert 'read-only' in msg


# ── the evening backup run redoes only what is missing ───────────

def _complete_session(db, tickers, keys):
    import pandas as pd
    from core import market_calendar as MC
    from data.universe import parse_spec
    session = MC.last_completed_session()
    spec = parse_spec('SPY')
    db.upsert(db.index_members, [{
        'index_symbol': 'SPY', 'ticker': t, 'as_of': session - pd.Timedelta(days=30),
        'source': 'wiki_revision', 'confidence': 0.9, 'weight': None} for t in tickers])
    db.upsert(db.prices, [{
        'ticker': t, 'date': session, 'open': 10.0, 'high': 10.0, 'low': 10.0,
        'close': 10.0, 'adj_close': 10.0, 'volume': 1e6} for t in tickers])
    db.upsert(db.runs, [{
        'run_id': f'r-{k}', 'as_of': session, 'strategy': k,
        'universe_spec_json': spec.to_json(), 'universe_tickers': ','.join(tickers),
        'params_json': '{}', 'universe_n': len(tickers)} for k in keys])
    db.record_ingest('members', 'SPY', rows=0)        # the 18:30 run confirmed the list
    return session, spec


def test_the_backup_run_does_nothing_after_a_complete_run(fresh_db):
    import cli
    keys = cli._all_strategy_keys()
    session, spec = _complete_session(fresh_db, ['AAA', 'BBB'], keys)
    assert cli._backup_plan('SPY', spec, session, [], []) is None


def test_the_backup_run_fetches_only_missing_bars(fresh_db):
    import cli
    from core import market_calendar as MC
    keys = cli._all_strategy_keys()
    session, spec = _complete_session(fresh_db, ['AAA', 'BBB'], keys)
    fresh_db.execute("DELETE FROM prices WHERE ticker = 'BBB'")
    fresh_db.upsert(fresh_db.prices, [{
        'ticker': 'BBB', 'date': MC.previous_trading_day(session), 'open': 10.0,
        'high': 10.0, 'low': 10.0, 'close': 10.0, 'adj_close': 10.0, 'volume': 1e6}])
    sources, why = cli._backup_plan('SPY', spec, session, [], [])
    assert sources == ['prices'] and 'BBB' in why


def test_the_backup_run_redoes_everything_when_screens_are_missing(fresh_db):
    import cli
    keys = cli._all_strategy_keys()
    session, spec = _complete_session(fresh_db, ['AAA', 'BBB'], keys[:-1])
    sources, why = cli._backup_plan('SPY', spec, session, [], [])
    assert sources is None and f'1 of {len(keys)}' in why


def test_a_complete_day_makes_the_backup_run_fetch_nothing(fresh_db, monkeypatch):
    import cli
    from data import sync
    monkeypatch.setattr(cli, '_backup_plan', lambda *a: None)
    monkeypatch.setattr(sync, 'sync', lambda *a, **k: (_ for _ in ()).throw(
        AssertionError('the backup run fetched after a complete run')))
    monkeypatch.setattr(cli, '_all_strategy_keys', lambda: (_ for _ in ()).throw(
        AssertionError('the backup run screened after a complete run')))
    args = cli.build_parser().parse_args(
        ['daily', '--mode', 'full', '--no-email', '--if-needed',
         '--date', '2026-12-08'])
    assert cli._daily(args) == 0


def test_the_scheduled_evening_run_is_a_backup():
    import cli
    [evening] = [a for name, _t, _d, a in cli.SCHEDULE if name == 'evening']
    assert '--if-needed' in evening and '--no-email' in evening
    cli.build_parser().parse_args(list(evening))


def test_no_scheduled_run_copies_the_database():
    """Each copy is ~570 MB; the owner wants them made by hand only."""
    import cli
    for name, _t, _d, argv in cli.SCHEDULE:
        assert not cli.build_parser().parse_args(list(argv)).backup, name
