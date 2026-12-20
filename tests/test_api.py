import io
import sqlite3
import subprocess
import zipfile
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from aim_mapper.api import app, auth, maps
from aim_mapper.api.preview import preview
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


def log_in(client, monkeypatch, username="Player", id=7):
    """The OAuth flow, with osu! itself replaced."""
    monkeypatch.setenv("OSU_CLIENT_ID", "1")
    monkeypatch.setenv("OSU_CLIENT_SECRET", "secret")
    monkeypatch.setattr(auth, "osu_me", lambda code: {"id": id, "username": username, "avatar_url": f"https://a.ppy.sh/{id}"})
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
    # a profile is public
    assert client.get("/api/users/7").json() == {"id": 7, "username": "Renamed", "avatar_url": "https://a.ppy.sh/7"}
    assert client.get("/api/users/8").status_code == 404


def test_login_refused(client, monkeypatch):
    log_in(client, monkeypatch)
    client.post("/api/auth/logout")
    client.get("/api/auth/login", follow_redirects=False)
    assert client.get("/api/auth/callback", params={"code": "good", "state": "forged"}, follow_redirects=False).status_code == 400
    assert client.get("/api/auth/callback", follow_redirects=False).headers["location"] == "/"   # the player said no on osu!
    client.cookies.set("session", "made up")
    assert client.get("/api/auth/me").status_code == 401


def test_old_base(client, tmp_path):
    """A base made before the osu! login and the star rating keeps its maps, without a user, rated from their .osz."""
    with zipfile.ZipFile(tmp_path / "b.osz", "w") as z:
        z.writestr("map.osu", "osu file format v14\n\n[HitObjects]\n" + "".join(f"{i % 2 * 400 + 50},192,{1000 + i * 150},1,0\n" for i in range(40)))
    con = sqlite3.connect(tmp_path / "maps.db")
    con.execute("CREATE TABLE maps (id INTEGER PRIMARY KEY, title TEXT NOT NULL, artist TEXT NOT NULL, created_at TEXT NOT NULL, "
                "settings TEXT NOT NULL, notes INTEGER NOT NULL, summary TEXT NOT NULL, osz_path TEXT NOT NULL)")
    con.execute("INSERT INTO maps VALUES (1, 'Song', 'Band', '2026-12-18T00:00:00+00:00', '{}', 100, '', 'a.osz')")   # its .osz is gone
    con.execute("INSERT INTO maps VALUES (2, 'Other', 'Band', '2026-12-18T00:00:00+00:00', '{}', 40, '', 'b.osz')")
    con.commit()
    listed = client.get("/api/maps").json()["maps"]
    assert [(m["title"], m["user_id"], m["username"], m["model"]) for m in listed] == [("Other", None, None, "v0.1"), ("Song", None, None, "v0.1")]
    assert listed[0]["stars"] > 1 and listed[1]["stars"] is None


def post(client, name="song.ogg", data=b"OggS", **fields):
    return client.post("/api/maps", files={"song": (name, data)}, data={"title": "Song", "artist": "Band", **fields})


def test_generate_list_download(player):
    """The real chain: an ogg in, 4 maps stored, listed and downloaded."""
    client = player
    ogg = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "ogg", "pipe:1"], input=beat_wav(), capture_output=True, check=True).stdout
    r = post(client, data=ogg, title="Ünïcode title", artist="Some Band", density="0.4", cross_screen="true", seed="1", jumps="")
    assert r.status_code == 201, r.text
    made = r.json()
    # the given seed gives the first map, the next seeds the others
    assert [m["settings"] for m in made] == [{"density": 0.4, "cross_screen": True, "seed": s} for s in (1, 2, 3, 4)]
    assert client.get("/api/maps").json() == {"maps": made, "page": 1, "pages": 1}
    osu_texts = set()
    for m in made:
        with zipfile.ZipFile(io.BytesIO(client.get(f"/api/maps/{m['id']}/osz").content)) as z:
            osu_texts.add(z.read(z.namelist()[0]))
    assert len(osu_texts) == 4 and len({m["osz_path"] for m in made}) == 4   # 4 different maps, never two .osz of the same name
    m = made[0]
    # the preview draws every note, and plays the song of the .osz
    p = client.get(f"/api/maps/{m['id']}/preview").json()
    assert len(p["objects"]) == m["notes"]
    # the strain graph covers the map, from its second object to its end, in sections of 400 ms
    s = p["strains"]
    assert s["section"] == 400 and s["start"] <= p["objects"][1]["t"] < s["start"] + 400
    assert s["start"] + len(s["values"]) * 400 >= p["objects"][-1]["end"] and max(s["values"]) > 0
    assert all(x["stars"] > 1 for x in made)   # the star rating is stored with the map
    a = client.get(f"/api/maps/{m['id']}/audio")
    assert a.content == ogg and a.headers["content-type"] == "audio/ogg"
    assert m["notes"] > 50 and m["summary"].startswith("BPM: 180.0") and (m["user_id"], m["username"]) == (7, "Player")
    d = client.get(f"/api/maps/{m['id']}/osz")
    assert d.status_code == 200 and "Some%20Band%20-%20%C3%9Cn%C3%AFcode%20title" in d.headers["content-disposition"]
    with zipfile.ZipFile(io.BytesIO(d.content)) as z:
        assert sorted(z.namelist()) == ["Some Band - Ünïcode title (Carbonator) [Extreme].osu", "audio.ogg"]
        text = z.read(z.namelist()[0]).decode()
    for line in ("Title:Ünïcode title", "Artist:Some Band", "Creator:Carbonator", "Version:Extreme", "AudioFilename: audio.ogg"):
        assert f"\n{line}\n" in text


def fake_make_map(monkeypatch):
    """make_map without the models; returns the seeds it was given."""
    seeds = []
    monkeypatch.setattr(maps, "make_map", lambda *a, artist, model: seeds.append(a[10]) or ("[HitObjects]\n256,192,1000,1,0\n", "summary"))
    return seeds


def test_random_seeds(player, monkeypatch):
    seeds = fake_make_map(monkeypatch)
    first, second = (post(player).json() for _ in range(2))
    assert [m["settings"]["seed"] for m in first + second] == seeds
    assert len(set(seeds[:4])) == 4 and seeds[:4] != seeds[4:]
    # the maps of one generation are shown together
    assert len({m["generation"] for m in first}) == 1 and first[0]["generation"] != second[0]["generation"]


def test_preview():
    """Times, combos and paths, the end of sliders from the timing points."""
    text = """[Difficulty]
CircleSize:4
ApproachRate:10
SliderMultiplier:1

[TimingPoints]
0,500,4,2,0,60,1,0
2000,-50,4,2,0,60,0,0

[HitObjects]
100,100,1000,5,0,0:0:0:0:
200,100,1500,2,0,L|300:100,1,100
200,200,2500,6,0,L|200:300,2,100
"""
    p = preview(text)
    assert (p["preempt"], round(p["radius"], 2)) == (450, 36.48)
    o = p["objects"]
    assert [(x["t"], x["end"], x["combo"], x["number"], x["slides"]) for x in o] == [(1000, 1000, 1, 1, 1), (1500, 2000, 1, 2, 1), (2500, 3000, 2, 1, 2)]
    assert o[0]["path"] == [[100, 100]] and o[1]["path"][0] == [200, 100] and o[1]["path"][-1] == [300, 100] and o[2]["path"][-1] == [200, 300]


def test_models(player, monkeypatch):
    """The version of the generator: the latest by default, kept with the maps."""
    fake_make_map(monkeypatch)
    monkeypatch.setattr(maps, "MODELS", ["v0.1", "v0.2"])
    assert player.get("/api/maps/models").json() == ["v0.1", "v0.2"]
    assert [m["model"] for m in post(player, versions="1").json() + post(player, versions="1", model="v0.1").json()] == ["v0.2", "v0.1"]
    assert post(player, model="v9").status_code == 422


def test_list_pages(player, monkeypatch):
    """The list goes by pages of generations, the latest first, searched on the title and the artist."""
    fake_make_map(monkeypatch)
    for i in range(maps.PAGE + 1):
        post(player, versions="2", title=f"Song {i}")
    post(player, versions="1", title="Ünïcode", artist="Other Band")

    def listed(**params):
        r = player.get("/api/maps", params=params).json()
        return [m["title"] for m in r["maps"]], r["pages"]

    titles, pages = listed()
    assert pages == 2 and titles[:3] == ["Ünïcode", "Song 10", "Song 10"] and len(titles) == 1 + 2 * (maps.PAGE - 1)
    assert listed(page=2) == (["Song 1", "Song 1", "Song 0", "Song 0"], 2)
    assert listed(page=3) == ([], 2)
    # every word, in any case, in the title or the artist
    assert listed(q="song 1") == (["Song 10"] * 2 + ["Song 1"] * 2, 1)
    assert listed(q="ÜNÏ band") == (["Ünïcode"], 1)
    assert listed(q="%") == ([], 1)
    assert player.get("/api/maps", params={"page": 0}).status_code == 422
    # the maps of one player, for their profile
    assert listed(user=7, q="ünï") == (["Ünïcode"], 1) and listed(user=7)[1] == 2 and listed(user=8) == ([], 1)


def test_likes(player, monkeypatch):
    """A player likes a map once, may take it back; everybody sees how many like it."""
    fake_make_map(monkeypatch)
    a, b = (m["id"] for m in post(player, versions="2").json())

    def listed():
        return {m["id"]: (m["likes"], m["liked"]) for m in player.get("/api/maps").json()["maps"]}

    assert player.put(f"/api/maps/{a}/like").json() == player.put(f"/api/maps/{a}/like").json() == {"likes": 1, "liked": True}
    assert listed() == {a: (1, True), b: (0, False)}
    # a player's liked maps, for their profile: only the version liked, not the whole generation
    assert [m["id"] for m in player.get("/api/maps", params={"liked": 7}).json()["maps"]] == [a]
    assert player.get("/api/maps", params={"liked": 8}).json()["maps"] == []
    log_in(player, monkeypatch, username="Other", id=8)
    assert player.put(f"/api/maps/{a}/like").json() == {"likes": 2, "liked": True}
    assert player.delete(f"/api/maps/{a}/like").json() == {"likes": 1, "liked": False}
    player.post("/api/auth/logout")
    assert listed() == {a: (1, False), b: (0, False)}
    assert player.put(f"/api/maps/{a}/like").status_code == 401
    log_in(player, monkeypatch)
    assert player.put("/api/maps/999/like").status_code == player.delete("/api/maps/999/like").status_code == 404


def test_versions(player, monkeypatch):
    seeds = fake_make_map(monkeypatch)
    assert [m["settings"]["seed"] for m in post(player, versions="2", seed="5").json()] == [5, 6]
    assert len(post(player, versions=str(maps.MAX_VERSIONS)).json()) == maps.MAX_VERSIONS
    assert post(player, versions="0").status_code == post(player, versions=str(maps.MAX_VERSIONS + 1)).status_code == 422
    assert len(seeds) == 2 + maps.MAX_VERSIONS


def test_all_or_nothing(player, monkeypatch, tmp_path):
    """A failure on the third map stores none of the four."""
    fake_make_map(monkeypatch)
    calls = []
    monkeypatch.setattr(maps, "section", lambda text, name: calls.append(1) or (1 / 0 if len(calls) == 3 else [""]))
    with pytest.raises(ZeroDivisionError):
        post(player)
    assert player.get("/api/maps").json()["maps"] == [] and list(tmp_path.glob("*.osz")) == []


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
    assert client.get("/api/maps").json()["maps"] == []
    assert client.get("/api/maps/1/osz").status_code == client.get("/api/maps/1/preview").status_code == client.get("/api/maps/1/audio").status_code == 404
