"""Generate maps from an uploaded song, list the maps, download one."""
import json
import math
import random
import re
import subprocess
import threading
import uuid
import zipfile
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from ..generate import VERSIONS, make_map
from ..osu_file import section
from .auth import current_user, logged_in
from .db import MAPS, db, now, storage
from .difficulty import stars

MAX_BYTES = 20 * 1024 * 1024
MAX_VERSIONS = 5
PAGE = 10   # generations per page of the list
MODELS = list(VERSIONS)
GENERATING = threading.Lock()

router = APIRouter(prefix="/api/maps")


def one_line(name, value):
    """Title and artist are written as is in the .osu: one line, no control characters."""
    value = value.strip()
    if not value or len(value) > 200 or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise HTTPException(422, f"{name}: one line of 1 to 200 characters")
    return value


def is_song(suffix, data):
    """The extension, and the first bytes of the file: an ID3 tag or an mp3 frame header, or an Ogg page."""
    if suffix == ".mp3":
        return data[:3] == b"ID3" or (len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0)
    return suffix == ".ogg" and data[:4] == b"OggS"


def file_name(text):
    """Safe for every file system, and for osu! which names its folder after the .osz."""
    return re.sub(r'[<>:"/\\|?*]', "_", text)


def to_json(row):
    return {**dict(row), "settings": json.loads(row["settings"])}


@router.post("", status_code=201)
def create_maps(
    song: UploadFile = File(...),
    title: str = Form(...),
    artist: str = Form(...),
    density: float | None = Form(None, ge=0, le=1),
    sliders: float | None = Form(None, ge=0, le=1),
    bursts: float | None = Form(None, ge=0, le=1),
    combos: float | None = Form(None, ge=0, le=1),
    jumps: float | None = Form(None, gt=0, le=1000),
    contrast: float | None = Form(None, gt=0, le=1000),
    cross_screen: bool | None = Form(None),
    bpm: float | None = Form(None, ge=30, le=600),
    offset: float | None = Form(None),
    triplets: bool | None = Form(None),
    seed: int | None = Form(None, ge=0),
    versions: int = Form(4, ge=1, le=MAX_VERSIONS),
    model: str | None = Form(None),
    user=Depends(current_user),
):
    model = model or MODELS[-1]
    if model not in MODELS:
        raise HTTPException(422, f"model: one of {', '.join(MODELS)}")
    title, artist = one_line("title", title), one_line("artist", artist)
    suffix = Path(song.filename or "").suffix.lower()
    data = song.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"the song must be under {MAX_BYTES // 2**20} MB")
    if not is_song(suffix, data):
        raise HTTPException(415, "the song must be an mp3 or ogg file")
    if offset is not None and bpm is None:
        raise HTTPException(422, "offset goes with bpm")
    settings = {k: v for k, v in dict(density=density, sliders=sliders, bursts=bursts, combos=combos, jumps=jumps, contrast=contrast,
                                      cross_screen=cross_screen, bpm=bpm, offset=offset, triplets=triplets).items() if v is not None}
    # a given seed gives the first map, and the next seeds the others; otherwise they are random
    seeds = [seed + i for i in range(versions)] if seed is not None else random.sample(range(1_000_000), versions)
    try:
        with GENERATING:
            made = [(s, *make_map(data, "audio" + suffix, title, (density, sliders, bursts, combos), jumps, contrast, cross_screen,
                                  bpm, offset, triplets, s, artist=artist, model=model)) for s in seeds]
    except subprocess.CalledProcessError:
        raise HTTPException(415, "ffmpeg could not read this song")
    written, generation = [], uuid.uuid4().hex   # the maps of one generation are shown together
    try:
        with db() as con:
            ids = []
            for s, text, summary in made:
                # a random name: osu! replaces a map whose .osz has the same name
                osz = storage() / f"{uuid.uuid4().hex}.osz"
                written.append(osz)
                with zipfile.ZipFile(osz, "w", zipfile.ZIP_DEFLATED) as z:
                    z.writestr(file_name(f"{artist} - {title} (Carbonator) [Extreme].osu"), text)
                    z.writestr("audio" + suffix, data)
                ids.append(con.execute("INSERT INTO maps (title, artist, created_at, settings, notes, summary, osz_path, user_id, generation, stars, model) "
                                       "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                       (title, artist, now(), json.dumps({**settings, "seed": s}), len(section(text, "HitObjects")), summary,
                                        osz.name, user["id"], generation, stars(text), model)).lastrowid)
            return [{**to_json(con.execute(f"{MAPS} WHERE maps.id = ?", (i,)).fetchone()), "liked": False} for i in ids]
    except Exception:   # all the maps or none: the base is rolled back, the files removed
        for osz in written:
            osz.unlink(missing_ok=True)
        raise


@router.get("/models")
def models():
    return MODELS


@router.get("")
def list_maps(q: str = "", page: int = Query(1, ge=1), user: int | None = None, liked: int | None = None, me=Depends(logged_in)):
    """A page of generations whose title and artist hold every word of q, made by user and liked by liked if given, the latest first;
    the maps of a generation in the order they were made. With liked, a generation shows only the versions that player liked."""
    words = q.casefold().split()
    conditions, params = ["instr(fold(maps.title || ' ' || maps.artist), ?) > 0"] * len(words), [*words]
    if user is not None:
        conditions.append("maps.user_id = ?")
        params.append(user)
    if liked is not None:
        conditions.append("maps.id IN (SELECT map_id FROM likes WHERE user_id = ?)")
        params.append(liked)
    where = " AND ".join(conditions) or "1"
    # a map made before generations existed is a generation of its own
    groups = f"SELECT COALESCE(generation, 'map ' || id) AS key, MAX(id) AS last FROM maps WHERE {where} GROUP BY key"
    with db() as con:
        total = con.execute(f"SELECT COUNT(*) FROM ({groups})", params).fetchone()[0]
        rows = con.execute(f"WITH page AS ({groups} ORDER BY last DESC LIMIT ? OFFSET ?) "
                           f"{MAPS} JOIN page ON page.key = COALESCE(maps.generation, 'map ' || maps.id) WHERE {where} "
                           "ORDER BY page.last DESC, maps.id",
                           (*params, PAGE, (page - 1) * PAGE, *params))
        found = [to_json(r) for r in rows]
        # which of them the player looking has liked
        ids = [m["id"] for m in found]
        liked = {r[0] for r in con.execute(f"SELECT map_id FROM likes WHERE user_id = ? AND map_id IN ({','.join('?' * len(ids))})",
                                            (me["id"], *ids))} if me and ids else set()
        return {"maps": [{**m, "liked": m["id"] in liked} for m in found], "page": page, "pages": max(1, math.ceil(total / PAGE))}


def find_map(map_id):
    with db() as con:
        row = con.execute("SELECT * FROM maps WHERE id = ?", (map_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "no such map")
    return row


@router.get("/{map_id}/osz")
def download(map_id: int):
    row = find_map(map_id)
    return FileResponse(storage() / row["osz_path"], media_type="application/x-osu-beatmap-archive",
                        filename=file_name(f"{row['artist']} - {row['title']} [{row['osz_path'][:8]}].osz"))
