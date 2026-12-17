import numpy as np
import torch

from aim_mapper.intensity import BUILDUP, CALM, KIAI, NORMAL, IntensityModel, label_sections, listen, to_jump_sizes
from aim_mapper.progress import bar
from aim_mapper.rhythm import CIRCLE, END, HISTORY, HOLD, NOTHING, START, UNKNOWN, RhythmModel, generate, limits, model_input


def untrained():
    torch.manual_seed(0)
    grid = np.column_stack([np.arange(300) * 60.0, np.full(300, 60.0), np.arange(300) % 4])
    return RhythmModel().eval(), model_input(np.random.default_rng(0).integers(-50, 50, (300, 96)).astype("i1"), grid)


def test_generated_rhythm_follows_the_rules():
    m, x = untrained()
    labels, combos = generate(m, [x, x[:200]], [np.array([0.4, 0.3, 0.05, 0.3], "f4")] * 2)
    for a, b in zip(labels, combos):   # a new combo is always on a note, and the first note opens one
        assert np.isin(a[b], (CIRCLE, START)).all() and b[np.flatnonzero(np.isin(a, (CIRCLE, START)))[0]] and 0 < b.sum() < len(a) / 2
    assert [len(a) for a in labels] == [300, 200]
    for a in labels:   # never a hold or an end without a start, and never a cut slider
        assert all((y in (HOLD, END)) == (b in (START, HOLD)) for b, y in zip(a, a[1:]))
        assert np.convolve(np.isin(a, (CIRCLE, START)).astype(int), np.ones(6, int)).max() <= 5   # at 250 BPM, never more than 5 notes in a row
    silence, slider, _, allowed, loud = limits(x)
    assert np.convolve(labels[0] == HOLD, np.ones(slider, int), "valid").max() < slider   # no endless slider
    holes = np.convolve(labels[0] == NOTHING, np.ones(silence, int), "valid") == silence
    assert not holes[~allowed[silence - 1:]].any()   # no long silence while the music plays
    empty = np.convolve(labels[0] == NOTHING, np.ones(4, int), "valid") == 4
    assert loud[3:].any() and not empty[loud[3:]].any()   # when it is loud, never 4 empty steps in a row


def test_step_by_step_decoding_matches_full_decoding():
    m, x = untrained()
    written = generate(m, [x], [np.array([0.4, 0.3, 0.05, 0.3], "f4")])[0][0]
    previous = torch.stack([torch.cat([torch.full((k + 1,), UNKNOWN), torch.as_tensor(written)[:-1]])[:300] for k in range(HISTORY)], -1)[None]
    with torch.no_grad():
        h = m.encode(torch.as_tensor(x)[None], torch.tensor([[0.4, 0.3, 0.05, 0.3]]))
        full, state, steps = m.decode(h, previous)[0], None, []
        for k in range(300):
            l, state = m.decode(h[:, k:k + 1], previous[:, k:k + 1], state)
            steps.append(l)
    assert torch.allclose(full, torch.cat(steps, 1), atol=1e-4)


def test_jump_sizes():
    m, x = IntensityModel().eval(), np.random.default_rng(0).normal(size=(500, 203)).astype("f4")
    (z, kiai), (z_flat, _) = listen(m, x), listen(m, x * 0.01)
    i, flat = to_jump_sizes(z[::2]), to_jump_sizes(z_flat[::2])
    assert i.shape == (250,) and abs(i.mean() - 315) < 10 and i.min() == 159 and 0 < kiai.min() < kiai.max() < 1
    assert i.max() == flat.max() == 433   # an almost flat song still gets its big jumps


def test_sections():
    z, kiai = np.repeat([0, 1, 1, 2, 3, 3, 1, 0.5], 64), np.repeat([0, 0.1, 0.2, 0.3, 0.9, 0.9, 0.1, 0], 64)
    assert label_sections(z, kiai, np.arange(512) // 64).tolist() == [CALM, NORMAL, NORMAL, BUILDUP, KIAI, KIAI, NORMAL, CALM]


def test_progress_bar():
    assert "[###############...............]  50 %  1 min 30 left" in bar(50, 100, 90) and "100 %  done in 2 min 05" in bar(4000, 4000, 125)
