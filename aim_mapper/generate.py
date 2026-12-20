"""A song in, an aim map out.

python -m aim_mapper.generate song.mp3
python -m aim_mapper.generate song.mp3 --density 0.45 --sliders 0.3 --bursts 0.2 --seed 2
python -m aim_mapper.generate song.mp3 --jumps 330 --contrast 80
python -m aim_mapper.generate song.mp3 --cross-screen            (or --no-cross-screen; by default, yes if the song is slow)
python -m aim_mapper.generate song.mp3 --bpm 182 --offset 430    (if the detected BPM is wrong)
python -m aim_mapper.generate song.mp3 --triplets                (or --no-triplets; if 1/3 rhythms are not detected properly)

It needs ffmpeg and the files of models/. The map goes to generated/.
"""
import argparse
import time
import zipfile
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from . import MODELS, ROOT, audio, intensity, placement, rhythm, shapes
from .objects import BURST, COMBO, END_T, FIELDS, IS_SLIDER, LENGTH, SLIDER, SPANS, T, jump_bpm, to_objects


VERSIONS = {
    "v0.1": dict(weights="v0.1", angles=None, local_speed=False, mapper_jumps=False, after_slider=(1, 1), repeats=False),
    "v0.1.1": dict(weights="v0.1", angles=placement.MAP_ANGLES, local_speed=True, mapper_jumps=True, after_slider=(0.85, 0.7), repeats=True),
}
LATEST = list(VERSIONS)[-1]
TEMPERATURE = 0.85    # boldness of the rhythm: lower = more regular, but fewer sliders
SPEED = 0.8           # px per ms inside a slider: the median of the dataset, then adjusted to the BPM
NEIGHBOURS = 20       # the map follows the habits of the dataset maps within this many BPM
CROSS_SCREEN = 230    # below this BPM, jumps go from one edge to the other
SM_MAX = 3.6          # osu! does not allow more for SliderMultiplier
SECTION = 4           # in measures: within a section, sliders keep the same shape and the same speed
AR, CS, OD, HP = 10, 4, 9, 4   # median settings of the dataset, with a slightly softer OD
OSU_TEMPLATE = """osu file format v14

[General]
AudioFilename: {audio}
AudioLeadIn: 0
PreviewTime: -1
Countdown: 0
SampleSet: Soft
StackLeniency: 0.5
Mode: 0

[Metadata]
Title:{title}
TitleUnicode:{title}
Artist:{artist}
ArtistUnicode:{artist}
Creator:Carbonator
Version:Extreme
Source:
Tags:
BeatmapID:0
BeatmapSetID:-1

[Difficulty]
HPDrainRate:{hp}
CircleSize:{cs}
OverallDifficulty:{od}
ApproachRate:{ar}
SliderMultiplier:{sm:.4f}
SliderTickRate:1

[TimingPoints]
{points}

[HitObjects]
{objects}
"""


@lru_cache
def load_model(cls, name, weights=""):
    """A trained model from models/ (the last training) or from one of its folders (weights), loaded once."""
    model = cls()
    model.load_state_dict(torch.load(MODELS / weights / f"{name}.pt", map_location="cpu")["weights"])
    return model.eval()


def habits(bpm, cross_screen, weights=""):
    """The usual settings of the dataset maps at a similar BPM (medians), written by notebook 03.
    jumps: their jump size at each intensity rank (intensity.RANKS)."""
    d = np.load(MODELS / weights / "bpm_profiles.npz")
    close = np.abs(d["bpm"] - bpm) <= NEIGHBOURS
    if cross_screen:
        close &= d["cross_screen"]
    return {c: np.median(d[c][close], axis=0) for c in d.files}


def to_notes(labels, new_combos, grid):
    """The labels become a table of notes, like those of the notebooks (positions still empty)."""
    starts = np.flatnonzero(np.isin(labels, (rhythm.CIRCLE, rhythm.START)))
    notes = np.zeros((len(starts), 12))
    notes[:, COMBO] = new_combos[starts]
    notes[:, T] = notes[:, END_T] = grid[starts, 0]
    notes[:, SPANS] = 1
    ends = np.flatnonzero(labels == rhythm.END)
    for n, k in zip(notes, starts):
        if labels[k] == rhythm.START and k < len(grid) - 1:   # on the last step, a slider would have no length
            j = np.searchsorted(ends, k)
            n[IS_SLIDER], n[END_T] = 1, grid[ends[j] if j < len(ends) else len(grid) - 1, 0]
            n[LENGTH] = SPEED * (n[END_T] - n[T])
    return notes


def slider_speeds(wanted, section, n, beats, average):
    """Slider speed relative to SPEED, for the n sections: `average`, or faster when intense. beats: {section: beat length} at the red lines."""
    intense = pd.Series((wanted - wanted.mean()) / max(wanted.std(), 1)).groupby(section).mean()
    v = (average * (1 + 0.13 * intense.reindex(range(n)).interpolate(limit_direction="both")).clip(0.7, 1.3)).round(1).to_numpy(copy=True)
    # a red line resets the base speed: it is kept for the whole section, without a green line at the same time
    first = min(beats)
    base = min(v[first], SM_MAX * 100 / SPEED / beats[first]) * beats[first]
    for k, beat in beats.items():
        v[k] = base / beat
    return v


def timing_lines(beats, starts, speed, types):
    """The [TimingPoints] lines, in order. beats: {section: beat length}; starts: start time of each section."""
    points, current = [], None
    for k in range(min(beats), len(starts)):   # the first one is red: it is the base of the map, with nothing before it or at the same time
        wanted = speed[k], int(types[k] == intensity.KIAI)
        if k in beats:
            reference = speed[k]
            points.append(f"{round(starts[k])},{beats[k]:.9f},4,2,0,60,1,{wanted[1]}")
        elif wanted != current:
            points.append(f"{round(starts[k])},{-100 * reference / speed[k]:.6f},4,2,0,60,0,{wanted[1]}")
        current = wanted
    return points


def first_point(measures, t):
    """Time of the first red line: the start of the measure of the first note t, or a later beat if it is negative."""
    start, _, beat = measures[np.searchsorted(measures[:, 0], t + 1) - 1]
    positive = start + max(0, np.ceil(-start / beat)) * beat
    return positive if positive <= t + 1 else start


def write_osu(notes, objects, placed, points, sm, audio_name, title, artist="?"):
    xy = placement.note_positions(placed, objects.kind)
    forms = [f for (_, _, f, path), kind in zip(placed, objects.kind) for _ in (path if kind == BURST else path[:1])]
    paths = [p for (_, _, _, path), kind in zip(placed, objects.kind) for p in ([None] * len(path) if kind == BURST else [path])]
    assert len(xy) == len(forms) == len(paths) == len(notes)
    lines = []
    for n, (x, y), f, path in zip(notes, xy, forms, paths):
        kind = 1 + 4 * int(n[COMBO])
        x, y, t = round(x), round(y), round(n[T])
        if not n[IS_SLIDER]:
            lines.append(f"{x},{y},{t},{kind},0,0:0:0:0:")
            continue
        lines.append(f"{x},{y},{t},{kind + 1},0,{shapes.osu_curve(f, path)},1,{n[LENGTH]:.4f}")
    return OSU_TEMPLATE.format(audio=audio_name, title=title, artist=artist, hp=HP, cs=CS, od=OD, ar=AR, sm=sm, points="\n".join(points), objects="\n".join(lines))


def split_sections(red_points, duration):
    """(measures, section number of each measure, {section: beat length} at the red lines). A BPM change opens a section."""
    measures, section, beats = audio.split_measures(red_points, duration), [], {}
    starts = [0, *(int(np.searchsorted(measures[:, 0], t - 1)) for t, _ in red_points[1:]), len(measures)]
    for a, b in zip(starts, starts[1:]):
        k = section[-1] + 1 if section else 0
        beats[k] = measures[a, 2]
        section += [k + i // SECTION for i in range(b - a)]
    return measures, np.array(section), beats


def compose(x, grid, section, beats, controls=(None,) * 4, jump=None, contrast=None, cross_screen=None, seed=0, model=LATEST):
    """The three models in a row: rhythm, intensity, placement.

    x: model input at each step; section: section number of each step; beats: {section: beat length} at the red lines.
    controls: density, slider, burst and new combo shares; whatever is None follows the habits at this BPM."""
    v = VERSIONS[model]
    bpm = 15000 / np.median(grid[:, 1])   # two steps make a jump
    forced, cross_screen = cross_screen, bool(bpm <= CROSS_SCREEN) if cross_screen is None else cross_screen
    usual = habits(bpm, cross_screen, v["weights"])
    controls = [usual[c] if v is None else v for v, c in zip(controls, ("density", "sliders", "bursts", "combos"))]
    (labels,), (new_combos,) = rhythm.generate(load_model(rhythm.RhythmModel, "rhythm", v["weights"]), [x], [np.array(controls, "f4")], TEMPERATURE, seed)
    notes = to_notes(labels, new_combos, grid)
    objects = pd.DataFrame(to_objects(notes), columns=FIELDS)
    step = np.searchsorted(grid[:, 0], objects.t - 1)
    z, kiai = intensity.listen(load_model(intensity.IntensityModel, "intensity", v["weights"]), x)
    # each measure follows the maps at its own speed: in a song in 1/3, the 1/4 passages jump faster, so smaller
    local = 15000 / grid[step, 1]
    local = np.where((not v["local_speed"]) | (np.abs(local / bpm - 1) < 0.1), bpm, np.round(local))
    cross = local <= CROSS_SCREEN if forced is None else np.full(len(local), forced)
    profile = np.empty((len(step), len(intensity.RANKS)))
    for b, c in set(zip(local, cross)):
        h = habits(b, c, v["weights"])
        shape = (h["jumps"] - h["jump"]) / h["contrast"] if v["mapper_jumps"] else (np.array(intensity.PROFILE) - intensity.LEVEL) / intensity.SPREAD
        profile[(local == b) & (cross == c)] = (jump or h["jump"]) + (contrast or h["contrast"]) * shape
    wanted = intensity.to_jump_sizes(z[step], profile)
    # right after a slider, mappers jump less far, and even less when the next note comes soon (measured on the test songs)
    after = np.r_[False, objects.kind.to_numpy()[:-1] == SLIDER]
    soon = np.r_[np.inf, objects.t.to_numpy()[1:] - objects.end_t.to_numpy()[:-1]] < 1.6 * grid[step, 1]
    far, near = v["after_slider"]
    wanted = wanted * np.where(after, np.where(soon, near, far), 1)
    types, section = intensity.label_sections(z, kiai, section), section[step]
    # the map starts at its first note: the BPM of this section is the first timing point
    first = section[0]
    beats = {first: beats[max(k for k in beats if k <= first)], **{k: beat for k, beat in beats.items() if k > first}}
    speed = slider_speeds(wanted, section, len(types), beats, usual["speed"] / SPEED)
    objects["length"] *= speed[section]
    notes[objects.note.astype(int), LENGTH] = objects.length
    placed = placement.place(load_model(placement.PlacementModel, "placement", v["weights"]), [objects], [wanted], [cross],
                             [jump_bpm(notes[:, T]) * local / bpm], [types[section]], seed=seed,
                             angles=v["angles"])[0]
    return SimpleNamespace(labels=labels, new_combos=new_combos, notes=notes, objects=objects, placed=placed, section=section,
                           types=types, beats=beats, speed=speed, bpm=bpm, cross_screen=cross_screen, usual=usual, wanted=wanted)


def make_map(song, audio_name, title, controls=(None,) * 4, jump=None, contrast=None, cross_screen=None, bpm=None,
             offset=None, triplets=None, seed=0, artist="?", model=LATEST):
    """Bytes of a song, its name inside the .osz, the title and artist -> (text of the .osu, summary of what was heard)."""
    x = audio.decode(song)
    energy = audio.band_energy(x, audio.FINE_HOP, 512)
    onsets = audio.onset_strength(energy)
    red_points, mostly_triplets = audio.track_tempo(onsets)
    if bpm:
        red_points = [(offset if offset is not None else audio.find_tempo(onsets)[1], 60000 / bpm)]
    measures, measure_section, beats = split_sections(red_points, min(audio.sound_end(x), len(x) / audio.SAMPLE_RATE * 1000 - audio.STEP_MAX))
    in_three = audio.triplet_measures(onsets, measures, mostly_triplets, VERSIONS[model]["repeats"]) if triplets is None else np.full(len(measures), triplets)
    grid = audio.step_grid(measures, in_three)
    heard = (audio.step_audio(audio.normalize(energy), grid[:, 0], grid[:, 1]) * 24).round().clip(-127, 127)
    section = measure_section[np.searchsorted(measures[:, 0], grid[:, 0] + 1) - 1]
    c = compose(rhythm.model_input(heard, grid), grid, section, beats, controls, jump, contrast, cross_screen, seed, model)
    starts, first = measures[np.unique(measure_section, return_index=True)[1], 0], c.section[0]
    starts[first] = first_point(measures, c.objects.t[0])
    points = timing_lines(c.beats, starts, c.speed, c.types)
    edges = np.flatnonzero(np.diff(np.r_[0, in_three != mostly_triplets, 0]))
    summary = (f"BPM: {', '.join(f'{60000 / beat:.1f} at {max(t, 0) / 1000:.0f} s' for t, beat in red_points)}\n"
               f"rhythm: in {'1/3' if mostly_triplets else '1/4'}"
               + "".join(f", in {'1/4' if mostly_triplets else '1/3'} from {measures[i, 0] / 1000:.0f} to {measures[j - 1, 1] / 1000:.0f} s" for i, j in zip(edges[::2], edges[1::2]))
               + f"{', cross screen' if c.cross_screen else ''}\nset on maps at {c.bpm:.0f} BPM ± {NEIGHBOURS}: jumps of {c.usual['jump']:.0f} px, "
                 f"{c.usual['sliders']:.0%} sliders, {c.usual['combos']:.0%} new combos\nsections: " + "".join("cnbK"[k] for k in c.types) + " (calm, normal, build-up, Kiai)")
    sm = SPEED * c.speed[first] * c.beats[first] / 100
    return write_osu(c.notes, c.objects, c.placed, points, sm, audio_name, title, artist), summary


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("song", type=Path)
    a.add_argument("--density", type=float, help="notes per grid step: 0.3 sparse, 0.5 dense (by default, depends on the BPM)")
    a.add_argument("--sliders", type=float, help="slider share: usually 0.2 to 0.3 (by default, depends on the BPM)")
    a.add_argument("--bursts", type=float, help="burst share: 0 none, 0.08 a few, 0.2 many (by default, depends on the BPM)")
    a.add_argument("--combos", type=float, help="share of notes opening a new combo: usually 0.2 to 0.45 (by default, depends on the BPM)")
    a.add_argument("--jumps", type=float, help="average jump size in px (by default, depends on the BPM)")
    a.add_argument("--contrast", type=float, help="difference between calm and intense passages, in px (by default, depends on the BPM)")
    a.add_argument("--cross-screen", action=argparse.BooleanOptionalAction, help="jumps from one edge to the other (by default, yes if the song is slow)")
    a.add_argument("--bpm", type=float, help="if the detected BPM is wrong")
    a.add_argument("--offset", type=float, help="time of a first beat, in ms (with --bpm)")
    a.add_argument("--triplets", action=argparse.BooleanOptionalAction, help="if 1/3 rhythms are not detected properly")
    a.add_argument("--seed", type=int, default=0, help="change it for another version of the map")
    a.add_argument("--model", choices=list(VERSIONS), default=LATEST, help="version of the generator")
    a = a.parse_args()
    # a name never used before: osu! stores a map in a folder with its name, and replaces the one already there
    name = f"{a.song.stem} {a.model} {time.strftime('%d-%m %Hh%Mm%S')}"
    text, summary = make_map(a.song.read_bytes(), "audio" + a.song.suffix, name, (a.density, a.sliders, a.bursts, a.combos),
                             a.jumps, a.contrast, a.cross_screen, a.bpm, a.offset, a.triplets, a.seed, model=a.model)
    out = ROOT / "generated" / f"{name}.osz"
    out.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{name}.osu", text)
        z.write(a.song, "audio" + a.song.suffix)
    print(f"{summary}\nseed {a.seed}, {text.count(chr(10), text.index('[HitObjects]')) - 1} notes -> {out}")


if __name__ == "__main__":
    main()
