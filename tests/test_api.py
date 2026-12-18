import io
import sqlite3
import subprocess
import zipfile
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from aim_mapper.api import app, auth, maps
from tests.test_generate import beat_wav


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AIM_MAPPER_STORAGE", str(tmp_path))
    return TestClient(app)


@pytest.fixture
def player(client, monkeypatch):
    """A client logged in with osu!."""
    assert log_in(client, monkeypatch).status_code == 307
    return client


def log_in(client, monkeypatch, username="Player"):
    """The OAuth flow, with osu! itself replaced."""
    monkeypatch.setenv("OSU_CLIENT_ID", "1")
    monkeypatch.setenv("OSU_CLIENT_SECRET", "secret")
    monkeypatch.setattr(auth, "osu_me", lambda code: {"id": 7, "username": username, "avatar_url": "https://a.ppy.sh/7"})
    r = client.get("/api/auth/login", follow_redirects=False)
    assert r.headers["location"].startswith("https://osu.ppy.sh/oauth/authorize?")
    state = parse_qs(urlparse(r.headers["location"]).query)["state"][0]
    return client.get("/api/auth/callback", params={"code": "good", "state": state}, follow_redirects=False)


def test_login_logout(client, monkeypatch):
    assert client.get("/api/auth/login").status_code == 503   # no osu! application set up
    assert client.get("/api/auth/me").status_code == 401
    r = log_in(client, monkeypatch)
    assert r.headers["location"] == "/" and "httponly" in r.headers["set-cookie"].lower()
    assert client.get("/api/auth/me").json() == {"id": 7, "username": "Player", "avatar_url": "https://a.ppy.sh/7"}
    # a new login updates the name, and keeps one user
    log_in(client, monkeypatch, username="Renamed")
    assert client.get("/api/auth/me").json()["username"] == "Renamed"
    assert client.post("/api/auth/logout").status_code == 204 and client.get("/api/auth/me").status_code == 401


def test_login_refused(client, monkeypatch):
    log_in(client, monkeypatch)
    client.post("/api/auth/logout")
    client.get("/api/auth/login", follow_redirects=False)
    assert client.get("/api/auth/callback", params={"code": "good", "state": "forged"}, follow_redirects=False).status_code == 400
    assert client.get("/api/auth/callback", follow_redirects=False).headers["location"] == "/"   # the player said no on osu!
    client.cookies.set("session", "made up")
    assert client.get("/api/auth/me").status_code == 401


def test_old_base(client, tmp_path):
    """A base made before the osu! login keeps its maps, without a user."""
    con = sqlite3.connect(tmp_path / "maps.db")
    con.execute("CREATE TABLE maps (id INTEGER PRIMARY KEY, title TEXT NOT NULL, artist TEXT NOT NULL, created_at TEXT NOT NULL, "
                "settings TEXT NOT NULL, notes INTEGER NOT NULL, summary TEXT NOT NULL, osz_path TEXT NOT NULL)")
    con.execute("INSERT INTO maps VALUES (1, 'Song', 'Band', '2026-12-18T00:00:00+00:00', '{}', 100, '', 'a.osz')")
    con.commit()
    assert [(m["title"], m["user_id"], m["username"]) for m in client.get("/api/maps").json()] == [("Song", None, None)]


def post(client, name="song.ogg", data=b"OggS", **fields):
    return client.post("/api/maps", files={"song": (name, data)}, data={"title": "Song", "artist": "Band", **fields})


def test_generate_list_download(player):
    """The real chain: an ogg in, a map stored, listed and downloaded."""
    client = player
    ogg = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "ogg", "pipe:1"], input=beat_wav(), capture_output=True, check=True).stdout
    r = post(client, data=ogg, title="Ünïcode title", artist="Some Band", density="0.4", cross_screen="true", seed="1", jumps="")
    assert r.status_code == 201, r.text
    m = r.json()
    assert m["settings"] == {"density": 0.4, "cross_screen": True, "seed": 1} and m["notes"] > 50 and m["summary"].startswith("BPM: 180.0")
    assert (m["user_id"], m["username"]) == (7, "Player")
    assert client.get("/api/maps").json() == [m]
    d = client.get(f"/api/maps/{m['id']}/osz")
    assert d.status_code == 200 and "Some%20Band%20-%20%C3%9Cn%C3%AFcode%20title" in d.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(d.content)) as z:
        assert sorted(z.namelist()) == ["Some Band - Ünïcode title (Carbonator) [Extreme].osu", "audio.ogg"]
        text = z.read(z.namelist()[0]).decode()
    for line in ("Title:Ünïcode title", "Artist:Some Band", "Creator:Carbonator", "Version:Extreme", "AudioFilename: audio.ogg"):
        assert f"\n{line}\n" in text
    # two maps of the same song never share a .osz name
    assert post(client, data=ogg, title="Ünïcode title", artist="Some Band", seed="1").json()["osz_path"] != m["osz_path"]


def test_rejects_bad_input(client, monkeypatch):
    monkeypatch.setattr(maps, "MAX_BYTES", 100)
    assert post(client).status_code == 401
    log_in(client, monkeypatch)
    assert post(client, title="two\nlines").status_code == 422
    assert post(client, artist="  ").status_code == 422
    assert client.post("/api/maps", files={"song": ("a.ogg", b"OggS")}, data={"title": "Song"}).status_code == 422
    assert post(client, density="2").status_code == 422
    assert post(client, offset="430").status_code == 422   # offset without bpm
    assert post(client, name="song.wav", data=b"RIFF").status_code == 415
    assert post(client, name="song.mp3", data=b"OggS").status_code == 415
    assert post(client, data=b"OggS" + bytes(100)).status_code == 413
    assert post(client, name="song.mp3", data=b"ID3 not really an mp3").status_code == 415   # ffmpeg cannot read it
    assert client.get("/api/maps").json() == [] and client.get("/api/maps/1/osz").status_code == 404
