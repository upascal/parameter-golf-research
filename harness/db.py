"""SQLite database schema and connection management."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .config import DB_PATH

SCHEMA_VERSION = 1

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS code_variants (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL,
    description TEXT DEFAULT '',
    parent_variant_id TEXT,
    diff_from_parent TEXT DEFAULT '',
    full_code TEXT DEFAULT '',
    line_count INTEGER DEFAULT 0,
    sha256 TEXT DEFAULT '',
    FOREIGN KEY (parent_variant_id) REFERENCES code_variants(id)
);

CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    parent_id TEXT,
    status TEXT NOT NULL DEFAULT 'planned'
        CHECK (status IN ('planned', 'queued', 'running', 'completed', 'failed', 'cancelled')),
    created_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    config_json TEXT DEFAULT '{}',
    env_overrides_json TEXT DEFAULT '{}',
    code_variant_id TEXT,
    run_type TEXT DEFAULT 'full' CHECK (run_type IN ('probe', 'full')),
    seed INTEGER DEFAULT 1337,
    notes TEXT DEFAULT '',
    tags TEXT DEFAULT '',
    FOREIGN KEY (parent_id) REFERENCES experiments(id),
    FOREIGN KEY (code_variant_id) REFERENCES code_variants(id)
);

CREATE TABLE IF NOT EXISTS experiment_results (
    experiment_id TEXT PRIMARY KEY,
    val_bpb REAL,
    val_loss REAL,
    steps INTEGER,
    ms_per_step REAL,
    artifact_mb REAL,        -- quant model only, SI MB (bytes / 1e6)
    submission_mb REAL,      -- total submission = code + quant model, SI MB. 16.0 cap applies.
    peak_mem_mb REAL,
    training_time_ms REAL,
    raw_log TEXT DEFAULT '',
    extra_json TEXT DEFAULT '{}',
    FOREIGN KEY (experiment_id) REFERENCES experiments(id)
);

CREATE TABLE IF NOT EXISTS techniques (
    id TEXT PRIMARY KEY,
    name TEXT UNIQUE NOT NULL,
    category TEXT DEFAULT ''
        CHECK (category IN ('', 'architecture', 'optimizer', 'quantization', 'eval', 'data', 'kernel', 'compression')),
    expected_bpb_delta REAL,
    implementation_status TEXT DEFAULT 'not_started'
        CHECK (implementation_status IN ('not_started', 'in_progress', 'implemented', 'tested')),
    description TEXT DEFAULT '',
    code_snippet TEXT DEFAULT '',
    interaction_notes TEXT DEFAULT '',
    source_url TEXT DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiment_techniques (
    experiment_id TEXT NOT NULL,
    technique_id TEXT NOT NULL,
    PRIMARY KEY (experiment_id, technique_id),
    FOREIGN KEY (experiment_id) REFERENCES experiments(id),
    FOREIGN KEY (technique_id) REFERENCES techniques(id)
);

CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER PRIMARY KEY
);
"""


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    """Get a SQLite connection with WAL mode and foreign keys enabled."""
    path = db_path or DB_PATH
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def transaction(db_path: Path | None = None):
    """Context manager for a database transaction."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | None = None) -> None:
    """Create all tables if they don't exist."""
    with transaction(db_path) as conn:
        conn.executescript(SCHEMA_SQL)
        # Set schema version if not already set
        existing = conn.execute("SELECT version FROM schema_version").fetchone()
        if not existing:
            conn.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
        # Migration: add submission_mb column if missing (older DBs)
        cols = {r["name"] for r in conn.execute("PRAGMA table_info(experiment_results)").fetchall()}
        if "submission_mb" not in cols:
            conn.execute("ALTER TABLE experiment_results ADD COLUMN submission_mb REAL")
