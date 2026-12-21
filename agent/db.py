"""SQLite store for interactions and escalations."""
import os
import sqlite3
from contextlib import closing

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    log_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, customer_id TEXT NOT NULL,
    risk_tier TEXT NOT NULL, churn_probability REAL NOT NULL, status TEXT NOT NULL,
    offer_id TEXT, notes TEXT
);
CREATE TABLE IF NOT EXISTS escalations (
    escalation_id TEXT PRIMARY KEY, timestamp TEXT NOT NULL, customer_id TEXT,
    reason TEXT NOT NULL, context_summary TEXT NOT NULL, routed_to TEXT NOT NULL
);
"""


def _connect() -> sqlite3.Connection:
    path = os.getenv("CHURN_DB") or os.path.join(_ROOT, "logs", "retention.db")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.executescript(_SCHEMA)
    return connection


def insert(table: str, row: dict) -> None:
    assert table in ("interactions", "escalations")
    columns = ", ".join(row)
    marks = ", ".join("?" for _ in row)
    with closing(_connect()) as connection, connection:
        connection.execute(f"INSERT INTO {table} ({columns}) VALUES ({marks})", list(row.values()))


def fetch(table: str, limit: int = 100) -> list[dict]:
    assert table in ("interactions", "escalations")
    with closing(_connect()) as connection:
        rows = connection.execute(f"SELECT * FROM {table} ORDER BY timestamp DESC LIMIT ?", (limit,))
        return [dict(r) for r in rows]
