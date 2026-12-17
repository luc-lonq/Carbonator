"""Compares generated maps with the ones of mappers, on the test songs the models never heard.

python -m aim_mapper.evaluate

It needs the three files of data/ written by notebooks 01 to 03, the models, scipy and scikit-learn. About 5 minutes on 2 CPU cores.
Run it before and after each change: a lower training error does not always give better maps.
"""
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from . import DATA, generate, rhythm
from .objects import SLIDER, measure_intensity
from .placement import axis_angle
from .shapes import N_SHAPES, TEMPLATE
from .test_songs import TEST_SONGS

STEPS_PER_SECTION = 64   # 16 beats
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


def generate_like_the_mapper(x, grid):
    """A generated map on the grid of a mapper, with the same columns as a real one, and the type of section of each object."""
    c = generate.compose(x, grid, np.arange(len(grid)) // STEPS_PER_SECTION, {0: 4 * np.median(grid[:, 1])})
    o = c.objects.copy()
    start, end = (np.array([path[i] for _, _, _, path in c.placed]) for i in (0, -1))
    (o["x"], o["y"]), (o["end_x"], o["end_y"]) = start.T, end.T
    o["shape_id"] = [f if 0 <= f < N_SHAPES else 0 for _, _, f, _ in c.placed]
    o["direction"] = np.arctan2(*(end - start).T[::-1])
    return o, c


def movements(o):
    """(size in px, direction, free time in ms) of each jump, from the end of an object to the start of the next one."""
    v = o[["x", "y"]].to_numpy()[1:] - o[["end_x", "end_y"]].to_numpy()[:-1]
    return np.hypot(*v.T), np.arctan2(v[:, 1], v[:, 0]), o.t.to_numpy()[1:] - o.end_t.to_numpy()[:-1]


def describe(o):
    """The measures of a map."""
    px, angle, free = movements(o)
    t, xy, sliders = o.t.to_numpy(), o[["x", "y"]].to_numpy(), o[o.kind == SLIDER]
    near, turn = free < 700, wrap(np.diff(angle))
    steady = near[1:] & near[:-1] & (np.abs(np.diff(free)) < 15) & (px[1:] > 40) & (px[:-1] > 40)
    pairs = steady[1:] & steady[:-1]
    level = intensity_around(o)
    out = {"notes per second": o.n_notes.sum() / (t[-1] - t[0]) * 1000, "slider share": len(sliders) / o.n_notes.sum(),
           "average jump (px)": px[near].mean(), "jump variation": px[near].std() / px[near].mean(),
           "calm / intense contrast (px)": np.quantile(level, 0.9) - np.quantile(level, 0.1),
           "notes near the edge": np.mean((np.abs(xy - [256, 192]) > [208, 152]).any(1)),
           "constant angle": np.mean(np.abs(np.diff(np.abs(turn)))[pairs] < np.radians(20)),
           "same rotation": np.mean((turn[1:] * turn[:-1] > 0)[pairs]), "maps with a break over 3 s": float((free > 3000).any())}
    if len(sliders) >= 12:
        top = lambda v: np.sort(np.bincount(v))[::-1] / len(v)
        out["sliders in the 2 main shapes"] = top(TEMPLATE[sliders.shape_id.astype(int)])[:2].sum()
        out["sliders at the main angle"] = top(axis_angle(np.round(sliders.direction / (np.pi / 16)).astype(int) % 32))[0]
    return out


def intensity_around(o):
    """Average jump size around each object, where it is known."""
    level = measure_intensity(o, o.t.to_numpy())
    return level[np.isfinite(level)]


def combo_agreement(a, b, shared):
    """F1 score: do two maps open their new combos on the same notes, among the notes they share?"""
    return 2 * (a & b & shared).sum() / max((a & shared).sum() + (b & shared).sum(), 1)


def judge_features(o, width=12):
    """What the judge sees in windows of 12 objects, to tell mappers from the model."""
    o = o.assign(end_x=o.end_x + (o.x // 16) * 16 + 8 - o.x, end_y=o.end_y + (o.y // 16) * 16 + 8 - o.y,
                 x=(o.x // 16) * 16 + 8, y=(o.y // 16) * 16 + 8)   # the model only uses the centre of 16 px cells: same thing for mappers
    px, angle, free = movements(o)
    turn, xy, rows = wrap(np.diff(angle)), o[["x", "y"]].to_numpy(), []
    for i in range(width, len(xy), 4):
        l, h, p = px[i - width:i - 1], turn[i - width:i - 2], xy[i - width:i]
        if (free[i - width:i - 1] > 1000).any():
            continue
        back = lambda k: np.hypot(*(p[k:] - p[:-k]).T)
        rows.append([l.mean(), l.std() / l.mean(), l.max(), l.min(), abs(l[::2].mean() - l[1::2].mean()) / l.mean(),
                     np.abs(h).mean(), np.abs(h).std(), np.abs(h).min(), np.abs(h).max(), np.mean(np.sign(h[1:]) != np.sign(h[:-1])),
                     *(f(back(k)) for k in (2, 4) for f in (np.mean, np.std, np.min)), *(back(k).mean() for k in (3, 5, 6)),
                     *np.abs(p.mean(0) - [256, 192]), *np.ptp(p, 0), np.abs(np.cos(angle[i - width:i - 1])).mean(),
                     np.mean((np.abs(p - [256, 192]) > [216, 162]).any(1)), np.hypot(*(p[width // 2:].mean(0) - p[:width // 2].mean(0)))])
    return np.array(rows)


def judge(real, generated):
    """AUC of a classifier telling mappers from the model, on songs it never saw: 0.5 = cannot tell, 1 = always right."""
    parts = [(judge_features(o), y, k) for k, pair in enumerate(zip(real, generated)) for y, o in enumerate(pair)]
    X, y, song = (np.concatenate(v) for v in zip(*((f, np.full(len(f), y), np.full(len(f), k)) for f, y, k in parts)))
    scores = []
    for fold in range(4):
        test = song % 4 == fold
        model = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.07, max_leaf_nodes=12, random_state=0).fit(X[~test], y[~test])
        scores.append(roc_auc_score(y[test], model.predict_proba(X[test])[:, 1]))
    return np.mean(scores)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)   # a map may have no calm section, no slider...
    d, songs = np.load(DATA / "objects.npz"), np.load(DATA / "sequences.npz")["song"]
    table, ends = pd.DataFrame(d["objects"].astype("f8"), columns=d["fields"]), np.r_[0, d["ends"]]
    numbers, starts, inputs, grids, labels, _, combos = rhythm.load_data()
    song_of, is_note = songs[numbers], lambda e: np.isin(e, (rhythm.CIRCLE, rhythm.START))
    chosen = [np.flatnonzero(song_of == s)[0] for s in np.unique(song_of) if s in TEST_SONGS]

    real, generated, sections, agreement, rng = [], [], [], [], np.random.default_rng(0)
    for n, j in enumerate(chosen, 1):
        print(f"\rgenerating {n}/{len(chosen)}", end="", flush=True)
        human = table.iloc[ends[numbers[j]]:ends[numbers[j] + 1]].reset_index(drop=True)
        o, c = generate_like_the_mapper(inputs[j], grids[j])
        real.append(human)
        generated.append(o)
        section = np.arange(len(grids[j])) // STEPS_PER_SECTION
        for who, t in (("mappers", human), ("generated", o)):
            px, angle, free = movements(t)
            kind = c.types[section[np.searchsorted(grids[j][:, 0], t.t - 3).clip(0, len(section) - 1)]]
            for k, name in enumerate(("calm", "normal", "build-up", "kiai")):
                here, seconds = kind == k, (c.types[section] == k).sum() * np.median(grids[j][:, 1]) / 1000
                if seconds >= 8 and here.sum() >= 10:
                    sections.append((name, who, t.n_notes[here].sum() / seconds, np.mean(t.kind[here] == SLIDER), np.median(px[here[1:] & (free < 700)])))
        opens, shared, beats = combos[j] > 0, is_note(c.labels) & is_note(labels[j]), grids[j][:, 2] % (4 if grids[j][0, 2] < 4 else 6) == 0
        beats &= is_note(labels[j])
        metronome = beats & (rng.random(len(beats)) < opens.sum() / max(beats.sum(), 1))   # as many new combos as the mapper, on beats
        agreement.append((combo_agreement(c.new_combos, opens, shared), combo_agreement(metronome, opens, is_note(labels[j])), c.new_combos[is_note(c.labels)].mean(), opens[is_note(labels[j])].mean()))

    humans = {}   # two mappers on the same song and the same grid
    for a, b in combinations(range(len(numbers)), 2):
        i, n = max(starts[a], starts[b]), min(starts[a] + len(labels[a]), starts[b] + len(labels[b]))
        if n - i > 500:
            cut = lambda v, k: v[k][i - starts[k]:n - starts[k]]
            shared = is_note(cut(labels, a)) & is_note(cut(labels, b))
            if shared.sum() > 100:
                humans.setdefault(song_of[a], []).append(combo_agreement(cut(combos, a) > 0, cut(combos, b) > 0, shared))

    A, B = (pd.DataFrame(map(describe, v)) for v in (real, generated))
    print(f"\r{len(chosen)} test songs, one map each" + " " * 10)
    print(pd.DataFrame({"mappers": A.mean(), "generated": B.mean(), "average gap": (A - B).abs().mean(),
                        "correlation": [A[c].corr(B[c], method="spearman") for c in A], "spread (1 = mappers)": B.std() / A.std()}).round(2).to_string())
    print("\n" + pd.DataFrame(sections, columns=["section", "", "notes per second", "slider share", "median jump (px)"]).groupby(["section", ""]).mean().round(2).to_string())
    model, metronome, share, wanted = np.mean(agreement, 0)
    print(f"\nnew combos on the same notes as the mapper: {model:.2f} (metronome {metronome:.2f}, another mapper {np.mean([np.mean(v) for v in humans.values()]):.2f}); share {share:.0%}, mappers {wanted:.0%}")
    print(f"judge, mappers against generated maps: {judge(real, generated):.2f} (0.5 = cannot tell); mappers against mappers: {judge(real[::2], real[1::2]):.2f}")


if __name__ == "__main__":
    main()
