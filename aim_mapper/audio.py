"""Audio: decoding, band energies, tempo tracking and the beat grid."""
import subprocess
from functools import lru_cache

import numpy as np

SAMPLE_RATE, BANDS = 16000, 32
FINE_HOP = 80            # one column every 5 ms
DECODE_DELAY_MS = 20     # with this decoding, an onset is heard 20 ms after the time of the note
STEP_MIN, STEP_MAX = 50, 100   # one grid step, in ms; two steps make a jump. Below 150 BPM mappers jump on 1/4, above on 1/2


def decode(file_bytes):
    """Bytes of an mp3, ogg or wav -> mono samples at SAMPLE_RATE."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", "pipe:0", "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
                          "-f", "f32le", "pipe:1"], input=file_bytes, capture_output=True, check=True).stdout
    return np.frombuffer(raw, "f4")


def sound_end(x):
    """Time (ms) at which the music really stops: after it, everything is more than 40 dB below the average volume."""
    volume = (x[:len(x) // 1600 * 1600].reshape(-1, 1600) ** 2).mean(1)   # slices of 100 ms
    return (np.flatnonzero(volume > volume.mean() * 1e-4)[-1] + 1) * 100


@lru_cache
def mel_filters(nfft):
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    hz = 700 * (10 ** (np.linspace(mel(30), mel(SAMPLE_RATE / 2), BANDS + 2) / 2595) - 1)
    f = np.fft.rfftfreq(nfft, 1 / SAMPLE_RATE)
    rising = (f - hz[:-2, None]) / (hz[1:-1] - hz[:-2])[:, None]
    falling = (hz[2:, None] - f) / (hz[2:] - hz[1:-1])[:, None]
    return np.maximum(0, np.minimum(rising, falling)).astype("f4").T


def band_energy(x, hop, nfft):
    """Log energy per frequency band, shape (time, bands)."""
    x = np.pad(x, (nfft // 2, nfft))
    frames = np.lib.stride_tricks.sliding_window_view(x, nfft)[::hop]
    window = np.hanning(nfft).astype("f4")
    return np.concatenate([np.log(1e-5 + (np.abs(np.fft.rfft(b * window)) ** 2).astype("f4") @ mel_filters(nfft))
                           for b in np.array_split(frames, len(frames) // 2000 + 1)])


def normalize(energy):
    """Each band relative to the whole song: mean 0, standard deviation 1."""
    return ((energy - energy.mean(0)) / (energy.std(0) + 1e-3)).astype("f4")


def mean_between(S, start, end):
    """Mean of S between two columns, for each step."""
    total = np.vstack([np.zeros((1, S.shape[1])), np.cumsum(S, axis=0, dtype="f8")])
    start, end = start.clip(0, len(S) - 1), end.clip(1, len(S))
    return (total[end] - total[start]) / np.maximum(end - start, 1)[:, None]


def step_audio(S, ms, step):
    """What is heard at each grid step: just before, the onset, then up to the next step. S: normalized fine band energy."""
    i = np.round((ms + DECODE_DELAY_MS) / 5).astype(int)
    n = np.round(step / 5).astype(int)
    return np.hstack([mean_between(S, i - 7, i - 3), mean_between(S, i - 1, i + 4),
                      mean_between(S, i + 4, i + n - 3)]).astype("f2")


def onset_strength(energy):
    """Strength of the onsets over time: how much the energy rises, all bands together."""
    a = np.maximum(0, np.diff(energy, axis=0, prepend=energy[:1])).mean(1)
    return (a - a.mean()) / a.std()


def fold_step(step):
    """Halve or double a duration until it lies between STEP_MIN and STEP_MAX."""
    while step >= STEP_MAX:
        step /= 2
    while step < STEP_MIN:
        step *= 2
    return step


def fold_beat(beat):
    """A beat between 250 and 500 ms (120 to 240 BPM)."""
    while beat >= 500:
        beat /= 2
    while beat < 250:
        beat *= 2
    return beat


def find_tempo(onsets):
    """(beat length in ms, time of a first beat in ms, True if the song is in triplets). Main tempo only, see `track_tempo`."""
    n = 2 ** 19
    f = np.fft.rfftfreq(n, 0.005)
    k = np.flatnonzero((f >= 1000 / 90) & (f < 1000 / 45))
    spectrum = np.abs(np.fft.rfft(onsets, n))
    # a good step repeats, and so do its double, its quadruple...
    step = 1000 / f[k[sum(spectrum[np.round(k / 2 ** l).astype(int)] for l in range(4)).argmax()]]
    strength = lambda *periods: sum(spectrum[round(1000 / p / f[1]) + np.arange(-2, 3)].max() for p in periods)
    # in triplets, onsets also fall on thirds of a beat; thresholds measured on 790 songs of the dataset
    if triplets := strength(4 / 6 * step, 8 / 6 * step, 8 / 3 * step) > 0.92 * strength(step, 2 * step, 4 * step):
        beat = 4 * step
    elif triplets := strength(6 * step, 12 * step) > 0.55 * strength(4 * step, 8 * step):   # the step was already a sixth of a beat
        beat = 6 * step
    else:
        beat = 4 * step
    bpm = 15000 / fold_step(beat / 4)
    for rounded, tolerance in ((round(bpm), 2e-4), (round(bpm * 2) / 2, 1e-4)):   # real BPMs are often round numbers
        if abs(bpm / rounded - 1) < tolerance:
            beat *= bpm / rounded
            break
    beat = fold_beat(beat)
    levels = [beat / 6, beat / 3, beat] if triplets else [beat / 4, beat / 2, beat]
    x, score = np.arange(0, beat, 2.5), 0
    for p in levels:
        phases = np.arange(0, p, 2.5)
        mean = np.array([onsets[np.round(np.arange(q, len(onsets) * 5 - 5, p) / 5).astype(int)].mean() for q in phases])
        score = score + mean[np.round((x % p) / 2.5).astype(int).clip(max=len(mean) - 1)]
    return beat, x[score.argmax()] - DECODE_DELAY_MS, bool(triplets)


WINDOW, WINDOW_HOP = 2400, 400   # in 5 ms columns: the tempo is measured again on 12 s, every 2 s


def local_tempos(onsets, beat):
    """Every 2 s: is the main tempo `beat` still heard, and which tempo is the strongest? Returns (reliable, beat length in ms)."""
    n, cost = 2 ** 16, 60
    f = np.fft.rfftfreq(n, 0.005)
    candidates = np.geomspace(250, 500, 600, endpoint=False)
    padded, scores, reliable = np.pad(onsets, WINDOW // 2), [], []
    for start in range(0, len(onsets), WINDOW_HOP):
        spectrum = np.abs(np.fft.rfft(padded[start:start + WINDOW] * np.hanning(WINDOW), n))
        strength = lambda p: spectrum[np.round(1000 / p / f[1]).astype(int)]
        rate = lambda p: strength(p) + strength(p / 2) + np.maximum(strength(p / 3), strength(p / 4))
        score = rate(candidates)
        # thresholds measured on 916 songs: a constant BPM is almost never mistaken for a change
        reliable.append(rate(beat) > 0.5 * score.max() or score.max() < 10 * spectrum[f < 20].mean())
        scores.append(score / score.max())
    # the strongest tempo over time, without jumping from one window to the next (Viterbi)
    transition = -cost * np.minimum(np.subtract.outer(np.log(candidates), np.log(candidates)) ** 2, 0.02)
    total, back = scores[0], []
    for score in scores[1:]:
        choice = total[:, None] + transition
        back.append(choice.argmax(0))
        total = choice.max(0) + score
    path = [total.argmax()]
    for step in back[::-1]:
        path.append(step[path[-1]])
    reliable = np.convolve(np.pad(reliable, 1, "edge").astype(int), [1, 1, 1], "valid") >= 2   # a lone window does not count
    local = candidates[path[::-1]]
    ratio = local / fold_beat(beat) * np.array([[1], [2], [1 / 2], [3 / 2], [2 / 3], [4 / 3], [3 / 4]])
    return reliable | (np.abs(ratio - 1) < 0.01).any(0), local   # the same tempo counted differently is not a change


def track_beats(strength, period):
    """Beats (in columns) of a passage where the tempo moves. strength: onsets; period: wanted beat length, per column."""
    total, back = strength.copy(), np.full(len(strength), -1)
    for t in range(len(strength)):
        p = period[t]
        gaps = np.arange(int(p * 0.9), min(int(p * 1.1) + 1, t) + 1)
        if len(gaps):
            score = total[t - gaps] - 300 * np.log(gaps / p) ** 2
            if score.max() > 0:
                total[t] += score.max()
                back[t] = t - gaps[score.argmax()]
    last = int(period[-1])
    beats = [len(strength) - last + total[-last:].argmax()]
    while back[beats[-1]] >= 0:
        beats.append(back[beats[-1]])
    return np.array(beats[::-1])


def to_timing_points(beats):
    """Beats (ms) cut into pieces of constant BPM: [(time, beat length)], within 15 ms."""
    points, i = [], 0
    while i < len(beats) - 4:
        j, line = i + 4, None
        while j < len(beats):
            k = np.arange(j - i + 1)
            attempt = np.polyfit(k, beats[i:j + 1], 1)
            if line is not None and np.abs(np.polyval(attempt, k) - beats[i:j + 1]).max() > 15:
                break
            line, end = attempt, j
            j += 1
        points.append((line[1], line[0]))
        i = end
    return points


def track_tempo(onsets):
    """([(time in ms, beat length in ms)...], True if the song is mostly in triplets). A single point if the BPM is constant."""
    beat, offset, triplets = find_tempo(onsets)
    reliable, local = local_tempos(onsets, beat)
    strength = np.maximum(np.maximum(onsets, np.append(onsets[1:], 0)), np.append(0, onsets[:-1])).clip(-1, 4)
    main = (offset + DECODE_DELAY_MS + np.arange(np.ceil(-offset / beat), (len(onsets) * 5 - offset) / beat - 1) * beat) / 5
    edges = np.flatnonzero(np.diff(np.r_[1, reliable.astype(int), 1]))
    points, resumed = [], 0   # resumed: column where the main tempo starts again
    for i, j in zip(edges[::2], edges[1::2]):
        u, v = max(0, i * WINDOW_HOP - WINDOW // 2), min(len(onsets), j * WINDOW_HOP + WINDOW // 2)   # wide: the exact limit is found below
        beats = u + track_beats(strength[u:v], np.interp(np.arange(u, v), np.arange(len(reliable)) * WINDOW_HOP, local) / 5)
        # on each side, the limit is where the beats of the main tempo stop falling on onsets
        here = np.round(main[(main >= u) & (main < v)]).astype(int)
        gain = (np.bincount((beats - u).astype(int), strength[beats.astype(int)], v - u)
                - np.bincount(here.clip(u, v - 1) - u, strength[here.clip(0, len(onsets) - 1)], v - u))
        total, middle = np.cumsum(gain), (max(i * WINDOW_HOP, u) + min(j * WINDOW_HOP, v)) // 2 - u
        start = u + total[:middle].argmin()
        if (start - resumed) * 5 < 4000:   # too short to come back to the main tempo
            start = resumed
        end = v if j == len(reliable) else u + middle + total[middle:].argmax()
        piece = to_timing_points(beats[(beats >= start) & (beats <= end)] * 5.0 - DECODE_DELAY_MS)
        if not piece or (end - start) * 5 < 4000:
            continue
        if start > resumed:
            points.append(resumed)
        points += piece
        resumed = end
    if resumed < len(onsets):
        points.append(resumed)
    # a point at the main tempo falls on one of its beats
    snap = lambda c: main[min(np.searchsorted(main, c), len(main) - 1)] * 5 - DECODE_DELAY_MS if c else offset
    return [(snap(p), beat) if np.isscalar(p) else p for p in points], triplets


def split_measures(red_points, duration):
    """Start, end and beat length (ms) of each 4-beat measure. red_points: list of (time, beat length)."""
    out = []
    for i, (t0, beat) in enumerate(red_points):
        beat = fold_beat(beat)
        end = red_points[i + 1][0] if i + 1 < len(red_points) else duration
        k = np.arange(np.floor(-t0 / (4 * beat)) if i == 0 else 0, np.ceil((end - t0) / (4 * beat)))
        starts = t0 + k * 4 * beat
        out.append(np.column_stack([starts, np.minimum(starts + 4 * beat, end), np.full(len(k), beat)]))
    m = np.concatenate(out)
    return m[m[:, 1] - m[:, 0] > STEP_MAX / 2]   # a bit of measure without any step, just before a BPM change


def step_grid(measures, triplets):
    """For each step: time (ms), step length (ms), position in the beat (0 to 3; 4 to 9 in triplets). triplets: one bool per measure."""
    parts = []
    for (start, end, beat), in_three in zip(measures, triplets):
        n = 6 if in_three else 4
        step = fold_step(beat / n)
        k = np.arange(np.ceil((end - start) / step - 0.5))
        parts.append(np.column_stack([start + k * step, np.full(len(k), step), k % n + 4 * in_three]))
    g = np.concatenate(parts)
    return g[g[:, 0] >= 0]


def repeats_in_thirds(onsets, measures):
    """For each measure: does the onset strength repeat every third of a beat rather than every quarter or half?

    Unlike the places of the onsets, this does not depend on where the beats start exactly."""
    x, out = onsets.clip(0, 4), np.zeros(len(measures))
    for k, (start, end, beat) in enumerate(measures):
        s = x[int((start + DECODE_DELAY_MS) / 5):int((end + DECODE_DELAY_MS) / 5)]
        if len(s) < 20:
            continue
        s = s - s.mean()
        r = lambda lag: max(((s[:-l] * s[l:]).mean() for l in range(int(lag / 5) - 1, int(lag / 5) + 3) if 0 < l < len(s)), default=0)
        out[k] = ((r(beat / 3) + r(2 * beat / 3)) / 2 - max((r(beat / 4) + r(3 * beat / 4)) / 2, r(beat / 2))) / ((s * s).mean() + 1e-6)
    return out


def triplet_measures(onsets, measures, mostly, repeats=True):
    """For each measure: do the onsets fall on thirds of a beat rather than quarters?

    An unclear measure follows its neighbours, or the rest of the song. mostly: the song is mostly in triplets.
    repeats: in a song mostly in 1/4, judge by repeats_in_thirds (False: by the places of the onsets, as in v0.1)."""
    if mostly or not repeats:   # tuned on 800 songs: 99.9 % of 1/4 measures kept, and 3 out of 4 passages in 1/4 found inside a triplet song
        wide = np.maximum(np.maximum(onsets, np.append(onsets[1:], 0)), np.append(0, onsets[:-1])).clip(-1, 4)
        column = lambda place: np.round((measures[:, :1] + (np.arange(4) + place) * measures[:, 2:] + DECODE_DELAY_MS) / 5).astype(int).clip(0, len(onsets) - 1)
        strength = lambda place: wide[column(place)].mean(1)
        evidence = (strength(1 / 3) + strength(2 / 3)) / 2 - np.maximum((strength(1 / 4) + strength(3 / 4)) / 2, strength(1 / 2))
        evidence, cost = evidence.clip(-1.5, 1.5) + (0.4 if mostly else -0.4), 1.5
    else:   # tuned on 766 songs in 1/4: 99.8 % of their measures kept, a quarter of their measures in 1/3 found
        evidence, cost = repeats_in_thirds(onsets, measures).clip(-0.3, 0.3) - 0.03, 0.2
    quarter, third, back = 0.0, 0.0, []
    for x in evidence:
        back.append((third - cost > quarter, third >= quarter - cost))
        quarter, third = max(quarter, third - cost) - x, max(third, quarter - cost) + x
    in_three = [third > quarter]
    for choice in back[:0:-1]:
        in_three.append(choice[int(in_three[-1])])
    return np.array(in_three[::-1], dtype=bool)
