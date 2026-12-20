import numpy as np
import pytest

from aim_mapper.audio import (DECODE_DELAY_MS, FINE_HOP, SAMPLE_RATE, band_energy, find_tempo, fold_step, onset_strength, sound_end,
                              split_measures, step_grid, track_tempo, triplet_measures)


def metronome(times, strong):
    """Onsets of a metronome. times: in seconds."""
    x = np.random.default_rng(0).normal(0, 1e-3, int(SAMPLE_RATE * (times[-1] + 1))).astype("f4")
    for t, s in zip(times, strong):
        x[int(t * SAMPLE_RATE):int(t * SAMPLE_RATE) + 800] += (1 if s else 0.5) * np.sin(np.arange(800) * 0.3) * np.exp(-np.arange(800) / 200)
    return onset_strength(band_energy(x, FINE_HOP, 512))


def test_sound_end():
    assert sound_end(np.r_[np.ones(SAMPLE_RATE * 3), np.full(SAMPLE_RATE * 2, 1e-3)]) == 3000


@pytest.mark.parametrize("bpm, parts", [(174, 2), (123, 3), (150, 3)])
def test_constant_tempo(bpm, parts):
    """A metronome starting at 400 ms, with notes on halves or thirds of a beat."""
    t = np.arange(0.4, 59, 60 / bpm / parts)
    onsets = metronome(t, np.arange(len(t)) % parts == 0)
    assert len(track_tempo(onsets)[0]) == 1
    beat, offset, triplets = find_tempo(onsets)
    assert any(np.isclose(60000 / beat, bpm * k, rtol=1e-4) for k in (0.5, 1, 2)) and triplets == (parts == 3)
    assert abs((offset + DECODE_DELAY_MS - 400 + beat / 2) % beat - beat / 2) < 15


def test_tempo_change():
    """160 BPM for 30 s, then 200 BPM for 60 s."""
    t = np.r_[np.arange(0.4, 30, 60 / 160 / 2), np.arange(30.4, 90, 60 / 200 / 2)]
    points, _ = track_tempo(metronome(t, np.r_[np.arange(158) % 2 == 0, np.arange(len(t) - 158) % 2 == 0]))
    assert abs(60000 / points[0][1] - 160) < 1 and abs(60000 / points[-1][1] - 200) < 0.1 and abs(points[-1][0] - 30400) < 2000


def test_quarters_inside_triplets():
    """120 BPM in 1/3, except 32 beats in 1/4 in the middle."""
    parts = np.r_[np.full(80, 3), np.full(32, 4), np.full(48, 3)]
    t = 0.4 + np.concatenate([(k + np.arange(p) / p) * 0.5 for k, p in enumerate(parts)])
    onsets = metronome(t, np.concatenate([np.arange(p) == 0 for p in parts]))
    measures = split_measures([(400 - DECODE_DELAY_MS, 500)], 80000)
    assert (~triplet_measures(onsets, measures, True)).sum() == 16   # at 120 BPM, a measure of the grid lasts 2 beats


def test_triplets_inside_quarters():
    """228 BPM in 1/4, except 16 beats in 1/3 in the middle."""
    parts = np.r_[np.full(160, 4), np.full(16, 3), np.full(160, 4)]
    t = 0.4 + np.concatenate([(k + np.arange(p) / p) * 60 / 228 for k, p in enumerate(parts)])
    onsets = metronome(t, np.concatenate([np.arange(p) == 0 for p in parts]))
    found = triplet_measures(onsets, split_measures([(400 - DECODE_DELAY_MS, 60000 / 228)], t[-1] * 1000), False)
    assert found.sum() == 4 and found[41:45].all()   # the first measure starts before 0.4 s


def test_grid():
    assert [fold_step(60000 / bpm / 4) for bpm in (150, 160, 240)] == [50, 93.75, 62.5]   # 2 steps: 1/4 at 150 BPM, 1/2 at 160
    g = step_grid(split_measures([(100, 400), (1700, 300)], 4100), [False, False, True, False])   # 150 BPM, then 200 BPM with a triplet measure
    assert g[0, 0] == 0 and g[1, 0] == 50 and np.allclose(g[g[:, 0] >= 1700][:3, 0], [1700, 1750, 1800]) and g[-1, 1] == 75
    assert set(g[g[:, 2] >= 4][:, 1]) == {50} and abs(np.diff(g[:, 0]).max() - 75) < 1e-6 and np.diff(g[:, 0]).min() > 49
