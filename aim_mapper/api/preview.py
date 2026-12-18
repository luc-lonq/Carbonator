"""What the browser needs to play a map back: its objects, ready to draw, and its song."""
import mimetypes
import zipfile

from fastapi import APIRouter
from fastapi.responses import Response

from ..osu_file import section, slider_path
from ..shapes import resample
from .db import storage
from .difficulty import strains
from .maps import find_map

router = APIRouter(prefix="/api/maps")


def preempt(ar):
    """How long before its time an object appears, in ms."""
    return 1200 - 150 * (ar - 5) if ar >= 5 else 1200 + 120 * (5 - ar)


def preview(text):
    """The objects of a .osu: times, combo numbers and paths in osu! pixels, the end of sliders computed from the timing points."""
    difficulty = dict(l.split(":", 1) for l in section(text, "Difficulty"))
    sm = float(difficulty["SliderMultiplier"])
    points = [[float(v) for v in l.split(",")[:7]] for l in section(text, "TimingPoints")]
    reds = [(t, beat) for t, beat, *_, red in points if red == 1]
    objects, combo, number = [], 0, 0
    for line in section(text, "HitObjects"):
        f = line.split(",")
        x, y, t, kind = float(f[0]), float(f[1]), float(f[2]), int(f[3])
        if kind & 4 or not objects:
            combo, number = combo + 1, 0
        number += 1
        o = {"t": round(t), "end": round(t), "combo": combo, "number": number, "path": [[x, y]], "slides": 1}
        if kind & 2:
            slides, length = int(f[6]), float(f[7])
            beat = next((b for rt, b in reversed(reds) if rt <= t), reds[0][1])
            last = next((p for p in reversed(points) if p[0] <= t), None)
            sv = 1 if last is None or last[6] == 1 else -100 / last[1]   # a red line resets the slider speed
            o["end"] = round(t + length / (sm * 100 * sv) * beat * slides)
            # evenly spaced points: the ball moves along them at a constant speed
            o["path"] = resample(slider_path(x, y, f[5], length), max(2, round(length / 8))).round(1).tolist()
            o["slides"] = slides
        objects.append(o)
    return {"preempt": preempt(float(difficulty["ApproachRate"])), "radius": 54.4 - 4.48 * float(difficulty["CircleSize"]), "objects": objects}


def read_osz(map_id, wanted):
    """Name and bytes of the file of the map's .osz whose name passes wanted."""
    with zipfile.ZipFile(storage() / find_map(map_id)["osz_path"]) as z:
        name = next(n for n in z.namelist() if wanted(n))
        return name, z.read(name)


@router.get("/{map_id}/preview")
def map_preview(map_id: int):
    text = read_osz(map_id, lambda n: n.endswith(".osu"))[1].decode()
    p = preview(text)
    return {**p, "strains": strains(text, p["objects"])}


@router.get("/{map_id}/audio")
def audio(map_id: int):
    name, data = read_osz(map_id, lambda n: n.startswith("audio."))
    return Response(data, media_type=mimetypes.guess_type(name)[0] or "application/octet-stream")
