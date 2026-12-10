"""
Shared test setup.

Tests run against a throwaway SQLite file, never the real store. Several
code paths write as a side effect of reading (membership resolution stores
what it fetches, a screen persists its run), so pointing the suite at
db/quant.sqlite meant `pytest` could quietly add rows to the database the
daily email is built from — and on a fresh clone the suite failed outright
because that database had no tables yet.

Set QUANT_TEST_REAL_DB=1 to run the data-dependent tests against the
configured database instead; they skip themselves when it holds no data.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile

import pytest

if os.environ.get('QUANT_TEST_REAL_DB') != '1':
    _TMP = tempfile.mkdtemp(prefix='quant-tests-')
    # Must happen before `config` is imported anywhere: it reads the URL at
    # import time, and load_dotenv() does not override an existing variable.
    os.environ['DATABASE_URL'] = f'sqlite:///{_TMP}/session.sqlite'
    atexit.register(shutil.rmtree, _TMP, ignore_errors=True)


@pytest.fixture(scope='session', autouse=True)
def _session_schema():
    from core import db
    db.init_db()
    yield


@pytest.fixture(autouse=True)
def _private_db_dir(tmp_path_factory, monkeypatch):
    """
    Every folder a routine writes to or prunes points at a throwaway copy.

    The run lock lives in config.DB_DIR. Left pointing at db/, a test that
    runs `daily` took the live routine lock: on 2026-12-09 the suite sat
    waiting behind the real 23:00 job. The same `daily` run ends in
    housekeeping, which prunes backups, logs and the download cache: the
    backup folder is fixed at import, so redirecting DB_DIR missed it, and
    once retention dropped to one copy the suite deleted a real backup.
    """
    import config
    from core import maintenance
    monkeypatch.setattr(config, 'DB_DIR', tmp_path_factory.mktemp('db_dir'))
    monkeypatch.setattr(maintenance, 'BACKUP_DIR', config.DB_DIR / 'backups')
    monkeypatch.setattr(config, 'CACHE_DIR', tmp_path_factory.mktemp('cache'))
    monkeypatch.setattr(config, 'LOG_DIR', tmp_path_factory.mktemp('logs'))
    # A test running `daily` for today writes today's report file: on
    # 2026-12-09 one overwrote the brief that had been emailed with a
    # "No stored runs found" page from its empty database.
    monkeypatch.setattr(config, 'REPORT_DIR', tmp_path_factory.mktemp('reports'))


@pytest.fixture
def fresh_db(tmp_path, monkeypatch):
    """An empty database for one test, with the full schema."""
    import config
    from core import db

    monkeypatch.setattr(config, 'DATABASE_URL',
                        f'sqlite:///{tmp_path}/fresh.sqlite')
    previous = db._engine
    db._engine = None
    db.init_db()
    yield db
    db.get_engine().dispose()
    db._engine = previous
