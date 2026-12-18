import io
import subprocess
import zipfile

import pytest
from fastapi.testclient import TestClient

from aim_mapper import api
from tests.test_generate import beat_wav


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AIM_MAPPER_STORAGE", str(tmp_path))
    return TestClient(api.app)


def post(client, name="song.ogg", data=b"OggS", **fields):
    return client.post("/api/maps", files={"song": (name, data)}, data={"title": "Song", "artist": "Band", **fields})


def test_generate_list_download(client):
    """The real chain: an ogg in, a map stored, listed and downloaded."""
    ogg = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-f", "ogg", "pipe:1"], input=beat_wav(), capture_output=True, check=True).stdout
    r = post(client, data=ogg, title="Ünïcode title", artist="Some Band", density="0.4", cross_screen="true", seed="1", jumps="")
    assert r.status_code == 201, r.text
    m = r.json()
    assert m["settings"] == {"density": 0.4, "cross_screen": True, "seed": 1} and m["notes"] > 50 and m["summary"].startswith("BPM: 180.0")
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
    monkeypatch.setattr(api, "MAX_BYTES", 100)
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
