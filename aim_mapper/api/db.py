"""Where everything is kept: the SQLite base and the .osz files."""
import os
import sqlite3
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from .. import ROOT
from .difficulty import stars

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (id INTEGER PRIMARY KEY, username TEXT NOT NULL, avatar_url TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS maps (
    id INTEGER PRIMARY KEY, title TEXT NOT NULL, artist TEXT NOT NULL, created_at TEXT NOT NULL,
    settings TEXT NOT NULL, notes INTEGER NOT NULL, summary TEXT NOT NULL, osz_path TEXT NOT NULL,
    user_id INTEGER REFERENCES users(id), generation TEXT, stars REAL, model TEXT NOT NULL DEFAULT 'v0.1');
CREATE TABLE IF NOT EXISTS likes (
    user_id INTEGER NOT NULL REFERENCES users(id), map_id INTEGER NOT NULL REFERENCES maps(id), created_at TEXT NOT NULL,
    PRIMARY KEY (map_id, user_id));
"""
MAPS = ("SELECT maps.*, users.username, (SELECT COUNT(*) FROM likes WHERE likes.map_id = maps.id) AS likes "
        "FROM maps LEFT JOIN users ON users.id = maps.user_id")


def storage():
    path = Path(os.environ.get("AIM_MAPPER_STORAGE", ROOT / "storage"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def db():
    con = sqlite3.connect(storage() / "maps.db")
    con.row_factory = sqlite3.Row
    # case-insensitive search beyond ASCII, which SQLite's own lower() and LIKE stop at
    con.create_function("fold", 1, str.casefold, deterministic=True)
    con.executescript(SCHEMA)
    # columns added since the first version: the maps made before have none (no user, generated alone)
    columns = {r["name"] for r in con.execute("PRAGMA table_info(maps)")}
    for name, kind in (("user_id", "INTEGER REFERENCES users(id)"), ("generation", "TEXT"), ("stars", "REAL"),
                       ("model", "TEXT NOT NULL DEFAULT 'v0.1'")):   # the maps made before were all made by v0.1
        if name not in columns:
            con.execute(f"ALTER TABLE maps ADD COLUMN {name} {kind}")
    if "stars" not in columns:
        with con:
            for row in con.execute("SELECT id, osz_path FROM maps").fetchall():
                con.execute("UPDATE maps SET stars = ? WHERE id = ?", (stars_of(row["osz_path"]), row["id"]))
    return con


def stars_of(osz_path):
    """The star rating of a stored map, None when its .osz is gone or unreadable."""
    try:
        with zipfile.ZipFile(storage() / osz_path) as z:
            return stars(next(z.read(n) for n in z.namelist() if n.endswith(".osu")).decode())
    except (OSError, zipfile.BadZipFile, StopIteration):
        return None


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
