import numpy as np
import torch
from torch import nn

from aim_mapper.objects import CIRCLE
from aim_mapper.placement import (CELL, CENTRES, CIRCLE_PX, COLUMNS, HISTORY, MEMORIES, N_DIRECTIONS, NO_CELL, Palette, PlacementModel, axis_angle,
                                  combo_position, heading_after, likely, readable, same_angle, too_close)
from aim_mapper.shapes import N_SHAPES, STRAIGHT, TEMPLATE

at = lambda x, y=100: np.array([[x, y]]) * CELL + CELL / 2
cell = lambda x, y=100: int(y * COLUMNS + x)


def test_readable():
    gap = lambda c, x, y: np.hypot(*(CENTRES[c] - at(x, y)[0]))
    assert readable(cell(10, 10), 1000, [(800, at(10, 10))]) == cell(10, 10)          # exactly on top: kept
    assert readable(cell(10, 10), 1000, [(300, at(12, 10))]) == cell(10, 10)          # the other note is already gone
    c = readable(cell(10, 10), 1000, [(800, at(12, 10))])
    assert CIRCLE_PX <= gap(c, 12, 10) < 90 and gap(c, 10, 10) < 60                   # half on top: moved, but not far
    assert readable(cell(10, 10), 1000, [(800, at(10, 10)), (300, at(11, 10))]) != cell(10, 10)   # 3rd time in the same place


def test_same_angle():
    gain = same_angle(at(10, 10)[0], 0.0, np.pi / 2)   # moving right, then turned by a quarter turn
    assert gain[cell(10, 15)] > -0.01 and gain[cell(10, 5)] < -1.99


def test_too_close():
    jumps = [(1.0, 120)] * 4   # jumps of 300 px when 300 px were wanted
    assert too_close(300, jumps, 1000, [(880, at(10, 10))])[[cell(12, 10), cell(22, 10)]].tolist() == [True, False]
    assert not too_close(300, jumps, 1000, [(940, at(10, 10))]).any()             # twice as fast: allowed
    assert not too_close(100, jumps, 1000, [(880, at(10, 10))])[cell(14, 10)]     # calm passage: the small jump is wanted


def test_likely():
    kept = likely(torch.tensor([[0.02, 0.6, 0.36, 0.02]]).log()).softmax(-1)[0]
    assert kept[1:3].min() > 0.3 and kept[[0, 3]].max() < 1e-3


def test_object_by_object_reading_matches_full_reading():
    torch.manual_seed(0)
    m, n = PlacementModel(width=64, layers=2, heads=4).eval(), 40
    inputs = torch.randn(2, n, 17), torch.randint(0, NO_CELL + 1, (2, n, HISTORY + 1)), torch.randint(-1, N_DIRECTIONS, (2, n, MEMORIES, 2))
    caches = [[] for _ in m.blocks]
    with torch.no_grad():
        one_by_one = torch.cat([m.read(*(x[:, [k]] for x in inputs), caches, k) for k in range(n)], 1)
        assert torch.allclose(one_by_one, m.read(*inputs), atol=1e-4)


def test_gesture_score_ignores_rotation():
    """Turning the whole scene by a quarter turn does not change the score of a gesture."""
    torch.manual_seed(0)
    m, h, c = PlacementModel(width=64, layers=2, heads=4).eval(), torch.randn(1, 64), cell(16, 12)
    nn.init.normal_(m.gesture.weight)
    left, up = (torch.tensor([[cell(16 + dx, 12 + dy)] + [NO_CELL] * (HISTORY - 1) + [c]]) for dx, dy in ((-8, 0), (0, -8)))
    to_the_right, down = m.score_cells(h, left, torch.tensor([0.0])), m.score_cells(h, up, torch.tensor([np.pi / 2]).float())
    assert torch.allclose(to_the_right[0, cell(21, 15)], down[0, cell(13, 17)], atol=1e-3)
    nowhere = m.score_cells(h, left, torch.tensor([float("nan")]))
    assert torch.equal(nowhere[0, cell(21, 12)], nowhere[0, cell(11, 12)])


def test_headings_and_combos():
    assert heading_after(0.0, np.array([0, 100]), CIRCLE, -1, 0, False) == np.pi / 2 and heading_after(0.5, np.zeros(2), CIRCLE, -1, 0, False) == 0.5
    assert axis_angle([0, 8, 16, 24]).tolist() == [0] * 4 and axis_angle([1, 7, 9, 15, 17, 31]).tolist() == [1] * 6 and axis_angle(4) == 4
    rank, size = combo_position([0, 0, 1, 0, 0, 1])
    assert rank.tolist() == [0, 1, 0, 1, 2, 0] and size.tolist() == [2, 2, 3, 3, 3, 1]


def test_palette():
    p, l = Palette(), torch.zeros(N_SHAPES)
    possible = lambda *section: np.unique(TEMPLATE[(p.restrict(l, *section) > -1e8).numpy()]).tolist()
    assert possible(1, False) == [4, 5, STRAIGHT] and len(possible(1, True)) == 11
    p.remember(8, 9, 1, False)   # a slightly curved slider, 11 degrees from the vertical
    assert possible(3, False) == [STRAIGHT] and possible(0, False) == [4, STRAIGHT]   # kiai takes the other shape, and the curve is fixed
    assert TEMPLATE[p.restrict(l, 1, False).argmax()] == 4 and np.flatnonzero(p.directions() == 1).tolist() == [1, 7, 9, 15, 17, 23, 25, 31]
    assert np.flatnonzero(Palette(0).directions() == 1).tolist() == [0, 8, 16, 24]   # an angle given from the start (v0.1.1)
