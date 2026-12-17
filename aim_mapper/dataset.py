"""Labels each map of the collection and writes data/labels.csv. A map can have several labels.

big_jump     : the jumps are big.
cross_screen : they are big jumps that go from one edge of the screen to the opposite one.
aim_speed    : the jumps follow each other at 240 BPM or more. With cross_screen, it is extremely hard.

A map is judged on its most intense half: the calm parts of a song necessarily have small jumps,
they must not lower the score.
A map is kept if it has big jumps (cross_screen included): aim_speed alone is not enough.

Usage: python -m aim_mapper.dataset [threshold]   (minimal share of jumps in the intense half, 0.5 by default)
"""
import csv
import hashlib
import io
import sys
import zipfile
from collections import Counter

import numpy as np

from . import DATA
from .osu_file import section

COLLECTION, LABELS_CSV = DATA / "CARBONE'S AIM COLLECTION 2026-12-16 18-02-15.zip", DATA / "labels.csv"
BIG_PX = 300       # big jump: minimal distance between two notes; the osu! playfield is 512 x 384
EDGE_PX = 64       # cross screen: start less than 64 px from an edge, end less than 64 px from the opposite edge
SPEED_MS = 127     # aim speed: 240 BPM, i.e. 125 ms between two notes on 1/2 (+ 2 ms of rounding)
JUMP_MS = 300      # above, it is too slow to be aim (1/2 at 100 BPM)
VELOCITY = 1.6     # px/ms: minimal size of an aim jump depending on its speed, 200 px at 240 BPM
SPEED_PX = 180     # below, it is a spaced stream, not a jump
BREAK_MS = 1000    # above, it is a break, not a movement
PASSAGE = 32       # number of movements per passage (4 measures on 1/2)
MIN_OBJECTS = 50   # drops empty difficulties and "for title / for uploading" ones
LABELS = ["big_jump", "cross_screen", "aim_speed"]
STATUSES = ["kept", "rejected", "duplicate", "too_short"]


def read_objects(text):
    """Table (x, y, time, type) of the objects of a .osu file."""
    lines = (l.split(",") for l in section(text, "HitObjects"))
    return np.array([[float(v) for v in l[:4]] for l in lines if len(l) >= 4]).reshape(-1, 4)


def intense_half(jumps):
    """Share of jumps in the most intense half of the map."""
    passages = np.sort([p.mean() for p in np.array_split(jumps, max(1, len(jumps) // PASSAGE))])
    return passages[len(passages) // 2:].mean()


def measure(o):
    """Share of each sort of jump in the intense half of a map, or None if it has no movement."""
    # shortcut: a slider counts from its head, compute its end if slider maps get the wrong labels
    spinner = (o[:, 3].astype(int) & 8) > 0
    dt = np.diff(o[:, 2])
    ok = (dt > 0) & (dt <= BREAK_MS) & ~spinner[1:] & ~spinner[:-1]
    if not ok.any():
        return None
    before, after, dt = o[:-1, :2][ok], o[1:, :2][ok], dt[ok]
    px = np.hypot(*(after - before).T)
    big = (px >= BIG_PX) & (dt <= JUMP_MS)
    crosses = ((np.minimum(before, after) <= EDGE_PX) & (np.maximum(before, after) >= np.array([512, 384]) - EDGE_PX)).any(axis=1)
    speed = (px >= np.clip(VELOCITY * dt, SPEED_PX, BIG_PX)) & (dt <= SPEED_MS)
    return {"big_share": round(intense_half(big), 3), "cross_share": round(intense_half(big & crosses), 3),
            "speed_share": round(intense_half(speed), 3),
            "median_gap_px": round(np.median(px)), "median_delay_ms": round(np.median(dt))}


def classify(measures, n_objects, threshold):
    """Status of the map, and its labels (0 or 1)."""
    if n_objects < MIN_OBJECTS or measures is None:
        return {"status": "too_short", **dict.fromkeys(LABELS, 0)}
    labels = {e: int(measures[p] >= threshold) for e, p in zip(LABELS, ("big_share", "cross_share", "speed_share"))}
    return {"status": "kept" if labels["big_jump"] or labels["cross_screen"] else "rejected", **labels}


def mark_duplicates(rows):
    """Same positions = same map at another speed or another AR: the best ranked one is kept."""
    originals = {}
    for r in sorted(rows, key=lambda r: ["kept", "rejected", "too_short"].index(r["status"])):
        original = originals.setdefault(r.pop("positions"), r["osu_path"])
        r["duplicate_of"] = ""
        if r["status"] != "too_short" and original != r["osu_path"]:
            r["status"], r["duplicate_of"] = "duplicate", original


def main(threshold=0.5):
    rows = []
    empty = dict.fromkeys(measure(np.array([[0, 0, 0, 1], [1, 0, 100, 1]])), 0)
    with zipfile.ZipFile(COLLECTION) as z:
        for m in csv.DictReader(io.TextIOWrapper(z.open("manifest.csv"), "utf-8-sig")):
            if m["mode"] != "0":
                continue
            o = read_objects(z.read(m["osu_path"]).decode("utf-8-sig", "replace"))
            measures = measure(o)
            rows.append({**classify(measures, len(o), threshold), **(measures or empty), "objects": len(o),
                         **{c: m[c] for c in ("artist", "title", "diff", "creator", "beatmap_id", "osu_path")},
                         "positions": hashlib.md5(o[:, :2].tobytes()).hexdigest()})
    mark_duplicates(rows)
    rows.sort(key=lambda r: -r["big_share"] - r["cross_share"] - r["speed_share"])
    with open(LABELS_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
    for s in STATUSES:
        print(f"{s:12}{sum(r['status'] == s for r in rows):5} maps")
    print("\nAmong the kept maps:")
    mixes = Counter(" + ".join(e for e in LABELS if r[e]) for r in rows if r["status"] == "kept")
    for name, n in mixes.most_common():
        print(f"{n:5}  {name}")


if __name__ == "__main__":
    main(*map(float, sys.argv[1:2]))
