"""Transactional run artifacts with one active coordinator per run directory."""

from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import sqlite3


@contextmanager
def open_journal(directory, manifest):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".coordinator.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"another coordinator is active in {directory}") from exc
        connection = sqlite3.connect(directory / "journal.sqlite3")
        try:
            journal = Journal(connection)
            existing = journal.get("manifest", "run")
            if existing is None:
                journal.put("manifest", "run", manifest)
            elif existing != manifest:
                raise ValueError("run manifest differs; use a fresh run directory")
            yield journal
        finally:
            connection.close()


class Journal:
    def __init__(self, connection):
        self.connection = connection
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS records (
                namespace TEXT NOT NULL, key TEXT NOT NULL, payload TEXT NOT NULL,
                PRIMARY KEY (namespace, key)
            )
        """)

    def get(self, namespace, key):
        row = self.connection.execute(
            "SELECT payload FROM records WHERE namespace = ? AND key = ?", (namespace, key)
        ).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, namespace, key, payload):
        with self.connection:
            self.connection.execute(
                "INSERT INTO records VALUES (?, ?, ?)",
                (namespace, key, json.dumps(payload, sort_keys=True, allow_nan=False)),
            )

    def rows(self, namespace):
        return [(key, json.loads(value)) for key, value in self.connection.execute(
            "SELECT key, payload FROM records WHERE namespace = ? ORDER BY key", (namespace,)
        )]
