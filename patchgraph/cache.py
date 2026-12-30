"""Save every AI reply and every vector, so an interrupted run continues without new requests."""
import hashlib
import os
import sqlite3

PATH = "data/cache.db"
_db = None


def _connect():
    global _db
    if _db is None:
        os.makedirs("data", exist_ok=True)
        _db = sqlite3.connect(PATH)
        _db.execute("CREATE TABLE IF NOT EXISTS saved (key TEXT PRIMARY KEY, value BLOB)")
    return _db


def key(*parts):
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def get(k):
    row = _connect().execute("SELECT value FROM saved WHERE key = ?", (k,)).fetchone()
    return row and row[0]


def put(rows):
    with _connect() as db:
        db.executemany("INSERT OR REPLACE INTO saved VALUES (?, ?)", rows)
