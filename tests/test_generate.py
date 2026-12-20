import io
import wave

import numpy as np
import pytest

from aim_mapper import rhythm
from aim_mapper.generate import VERSIONS, first_point, make_map, timing_lines, to_notes
from aim_mapper.objects import COMBO, IS_SLIDER
from aim_mapper.osu_file import section


def test_timing_lines():
    """120 BPM then 150: the red line comes first, never two lines at the same time, and relative speeds are right."""
    lines = timing_lines({0: 500, 2: 400}, [100.4, 8100, 16100, 22500], np.array([1.0, 0.8, 1.25, 1.0]), [0, 0, 3, 3])
    assert lines == ["100,500.000000000,4,2,0,60,1,0", "8100,-125.000000,4,2,0,60,0,0", "16100,400.000000000,4,2,0,60,1,1", "22500,-125.000000,4,2,0,60,0,1"]


def test_to_notes_and_first_point():
    notes = to_notes(np.array([rhythm.NOTHING, rhythm.START]), np.array([False, True]), np.array([[0, 60, 0], [60, 60, 1]]))
    assert notes[0, [IS_SLIDER, COMBO]].tolist() == [0, 1]   # no room left for a slider
    assert first_point(np.array([[-1200, 400, 400], [400, 2000, 400]]), 10) == 0 and first_point(np.array([[-1150, 450, 400]]), 10) == -1150


def beat_wav():
    """A 30 s synthetic beat at 180 BPM, as the bytes of a .wav."""
    rate, rng = 16000, np.random.default_rng(0)
    x = rng.normal(0, 1e-3, 30 * rate)
    for k, t in enumerate(np.arange(0.5, 29, 60 / 180 / 2)):
        x[int(t * rate):int(t * rate) + 1600] += (0.6 if k % 2 == 0 else 0.3) * np.sin(np.arange(1600) * 0.05) * np.exp(-np.arange(1600) / 400)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, rate, 0, "NONE", ""))
        w.writeframes((x.clip(-1, 1) * 32000).astype("<i2").tobytes())
    return out.getvalue()


@pytest.mark.parametrize("model", VERSIONS)
def test_make_map(model):
    """The whole chain with the real models."""
    wav = beat_wav()
    text, summary = make_map(wav, "audio.wav", "test", model=model)
    assert summary.startswith("BPM: 180.0")
    objects = np.array([[float(v) for v in l.split(",")[:4]] for l in section(text, "HitObjects")])
    assert len(objects) > 50 and (np.diff(objects[:, 2]) > 0).all() and int(objects[0, 3]) & 4
    assert (objects[:, 0] >= 0).all() and (objects[:, 0] <= 512).all() and (objects[:, 1] >= 0).all() and (objects[:, 1] <= 384).all()
    points = [l.split(",") for l in section(text, "TimingPoints")]
    assert points[0][6] == "1" and all(float(a[0]) < float(b[0]) for a, b in zip(points, points[1:]))
    assert text == make_map(wav, "audio.wav", "test", model=model)[0]   # same seed, same map
