import numpy as np

from aim_mapper.objects import (BURST, CIRCLE, COMBO, FIELDS, IS_SLIDER, SLIDER, T, X, jump_bpm, measure_intensity, to_objects)
from aim_mapper.osu_file import slider_path
from aim_mapper.shapes import MIRROR, N_SHAPES, PATHS, STRAIGHT, osu_curve, recognize, rotate


def test_jump_bpm():
    assert round(jump_bpm(np.cumsum([0, 115, 115, 58, 115, 231, 115]))) == 261 and jump_bpm(np.arange(9) * 182) == 15000 / 91


def test_to_objects():
    notes = np.zeros((6, 12))
    notes[[0, 4], COMBO] = 1
    notes[:, X], notes[:, T], notes[4, IS_SLIDER] = [0, 100, 110, 120, 130, 400], [0, 300, 370, 440, 510, 900], 1
    o = to_objects(notes)   # circle, burst of 3 circles, forced slider, circle
    column = lambda name: o[:, FIELDS.index(name)].tolist()
    assert column("kind") == [CIRCLE, BURST, SLIDER, CIRCLE] and column("forced") == [0, 0, 1, 0] and column("new_combo") == [1, 0, 1, 0]
    assert np.isclose(column("spacing")[1], 10)


def test_measure_intensity():
    o = {c: np.zeros(40) for c in ("x", "y", "t", "end_x", "end_y", "end_t", "forced")}
    o["t"] = o["end_t"] = np.arange(40) * 200.0
    o["x"] = o["end_x"] = np.arange(40) % 2 * 300.0   # back and forth jumps of 300 px
    i = measure_intensity(o, np.array([4000.0, 60000.0]))
    assert i[0] == 300 and np.isnan(i[1])


def test_shapes():
    assert (MIRROR[MIRROR] == np.arange(N_SHAPES)).all() and np.allclose(PATHS[MIRROR], PATHS * [1, -1], atol=1e-6)
    assert np.allclose(np.hypot(*np.diff(PATHS, axis=1).transpose(2, 0, 1)).sum(1), 1, atol=0.06)
    for f in range(N_SHAPES):   # a shape rotated and scaled is recognized
        g, direction = recognize(np.array([200, 150]) + rotate(PATHS[f] * 180, 2.0), 180)
        assert g == f and abs(direction - 2.0) < 0.01
    assert osu_curve(STRAIGHT, PATHS[STRAIGHT] * 100) == "L|100:0"
    assert osu_curve(15, np.array([10, 10]) + PATHS[15] * 200).count("|") == 3   # a bend: the point is repeated


def test_slider_path():
    assert np.allclose(slider_path(0, 0, "L|100:0", 60)[-1], [60, 0])
    assert np.allclose(slider_path(0, 0, "L|100:0", 130)[-1], [130, 0])
    assert np.allclose(slider_path(0, 0, "P|50:50|100:0", 50 * np.pi)[-1], [100, 0], atol=0.5)
    assert np.allclose(slider_path(0, 0, "B|50:0|50:0|50:50", 100)[-1], [50, 50])
