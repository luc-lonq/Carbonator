import numpy as np

from aim_mapper.dataset import LABELS, classify, mark_duplicates, measure, read_objects


def alternate(px, ms, n=64):
    return np.array([[px * (i % 2), 0, i * ms, 1] for i in range(n + 1)], dtype=float)


def labels(o):
    c = classify(measure(o), len(o), 0.5)
    return [e for e in LABELS if c[e]]


def test_read_objects():
    assert len(read_objects("[HitObjects]\n0,0,0,1,0\n400,0,150,1,0\n")) == 2
    assert measure(read_objects("[HitObjects]\n")) is None


def test_labels():
    assert labels(alternate(400, 150)) == ["big_jump"]                    # big, but not up to the edge
    assert labels(alternate(500, 150)) == ["big_jump", "cross_screen"]    # 200 BPM: not aim speed
    assert labels(alternate(200, 125)) == ["aim_speed"]                   # 240 BPM
    assert classify(measure(alternate(200, 125)), 65, 0.5)["status"] == "rejected"   # fast, but without big jumps
    assert labels(alternate(500, 125)) == LABELS
    assert labels(alternate(200, 150)) == []                              # average size at 200 BPM
    assert labels(alternate(120, 50)) == []                               # spaced stream
    calm, strong = alternate(50, 150), alternate(400, 150)
    strong[:, 2] += calm[-1, 2] + 5000
    assert labels(np.vstack([calm, strong])) == ["big_jump"]              # the calm part does not lower the score


def test_duplicates():
    slow, fast = {"positions": "x", "osu_path": "slow", "status": "rejected"}, {"positions": "x", "osu_path": "fast", "status": "kept"}
    mark_duplicates([slow, fast])
    assert (slow["status"], fast["status"]) == ("duplicate", "kept")
