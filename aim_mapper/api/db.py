"""Where everything is kept: the SQLite base and the .osz files."""
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from .. import ROOT

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, username TEXT NOT NULL, avatar_url TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS maps (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, artist TEXT NOT NULL, created_at TEXT NOT NULL,
    settings TEXT NOT NULL, notes INTEGER NOT NULL, summary TEXT NOT NULL, osz_path TEXT NOT NULL,
    user_id INTEGER REFERENCES users(id));
"""
MAPS = "SELECT maps.*, users.username FROM maps LEFT JOIN users ON users.id = maps.user_id"


def storage():
    path = Path(os.environ.get("AIM_MAPPER_STORAGE", ROOT / "storage"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def db():
    con = sqlite3.connect(storage() / "maps.db")
    con.row_factory = sqlite3.Row
    con.executescript(SCHEMA)
    # bases made before the osu! login: their maps have no user
    if "user_id" not in {r["name"] for r in con.execute("PRAGMA table_info(maps)")}:
        con.execute("ALTER TABLE maps ADD COLUMN user_id INTEGER REFERENCES users(id)")
    return con


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
