"""Turn the notes of a map into the objects the model places: circle, slider, whole burst."""
import numpy as np

from .audio import fold_step

BURST_MS = 100   # two circles closer than this form a burst; above, they are jumps
BURST_MAX = 8    # a longer stream is cut into pieces of 8 notes

# columns of a table of notes
X, Y, T, IS_SLIDER, END_X, END_Y, END_T, DIRECTION, SHAPE, LENGTH, SPANS, COMBO = range(12)
# kinds and columns of a table of objects
CIRCLE, SLIDER, BURST = 0, 1, 2
FIELDS = ["note", "n_notes", "kind", "forced", "x", "y", "t", "end_x", "end_y", "end_t",
          "direction", "shape_id", "length", "spans", "spacing", "new_combo"]


def jump_bpm(t):
    """The BPM at which the jumps of the map would be on 1/2: 260 for a 130 BPM song mapped on 1/4. t: times of the notes (ms)."""
    d = np.diff(t)
    return 15000 / fold_step(np.median(d[d >= BURST_MS]) / 2)


def fast_notes(m):
    """True for each note less than BURST_MS after a circle."""
    d = np.diff(m[:, T])
    return np.r_[False, (d > 0) & (d < BURST_MS) & (m[:-1, IS_SLIDER] == 0)]


def to_objects(m):
    """One row per object. A burst sometimes ends on a slider: it stays separate, but its start is forced."""
    fast, objects, i = fast_notes(m), [], 0
    forced = False
    while i < len(m):
        n = 1
        while i + n < len(m) and fast[i + n] and not m[i + n, IS_SLIDER] and n < BURST_MAX:
            n += 1
        last = i + n - 1
        goes_on = last + 1 < len(m) and fast[last + 1]     # the next note continues the burst (slider, or cut stream)
        o = dict(note=i, n_notes=n, kind=CIRCLE, forced=forced, x=m[i, X], y=m[i, Y], t=m[i, T], end_x=m[last, END_X],
                 end_y=m[last, END_Y], end_t=m[last, END_T], direction=m[i, DIRECTION], shape_id=m[i, SHAPE],
                 length=m[i, LENGTH], spans=m[i, SPANS], spacing=0, new_combo=m[i, COMBO])
        if m[i, IS_SLIDER]:
            o["kind"] = SLIDER
        elif n > 1 or goes_on:
            v = m[last + goes_on, :2] - m[i, :2]
            o.update(kind=BURST, direction=np.arctan2(v[1], v[0]), spacing=np.hypot(*v) / (n - 1 + goes_on))
        objects.append([o[c] for c in FIELDS])
        forced, i = goes_on, i + n
    return np.array(objects, dtype=float)


def measure_intensity(o, times):
    """Average jump size (px) in the 4 seconds around each time; NaN when there are too few.

    A jump goes from the end of an object to the start of the next one, as for a player."""
    o = {c: np.asarray(o[c], "f8") for c in ("x", "y", "t", "end_x", "end_y", "end_t", "forced")}
    jump = np.hypot(o["x"][1:] - o["end_x"][:-1], o["y"][1:] - o["end_y"][:-1])
    useful = (o["forced"][1:] == 0) & (o["t"][1:] - o["end_t"][:-1] <= 1000)
    when, total = o["t"][1:][useful], np.r_[0, np.cumsum(jump[useful])]
    a, b = np.searchsorted(when, times - 2000), np.searchsorted(when, times + 2000)
    return np.where(b - a >= 6, (total[b] - total[a]) / np.maximum(b - a, 1), np.nan)
