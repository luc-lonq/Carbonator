"""Rhythm model: at each grid step, nothing, a circle or a slider (start, hold, end), and whether the note opens a new combo."""
import numpy as np
import torch
from torch import nn

from . import DATA

NOTHING, CIRCLE, START, HOLD, END, UNKNOWN = range(6)
OPENS = 5     # added to CIRCLE or START in what the model reads back: the note opened a new combo
HISTORY = 8   # previous labels given directly
CONTROLS = ["notes per step", "slider share", "burst share", "new combo share"]
BREAK = 32    # a longer silence (about 2 seconds) is a break: it does not count in the density
SILENCE_MS, QUIET = 500, -0.5   # a longer silence is only allowed when the volume is clearly below the average of the song
LOUD = 0      # above the average volume: never more than 4 empty steps, and enough notes over 16 steps, as mappers do
SLIDER_MS = 400                 # 97 % of mapper sliders are shorter
COMBO_TEMPERATURE = 0.4         # low: otherwise one randomly placed new combo shifts all the following ones
ALLOWED = torch.tensor([[k in (HOLD, END) for k in range(5)],         # after a start or a hold: hold or end
                        [k not in (HOLD, END) for k in range(5)]])    # otherwise: nothing, circle or start


def model_input(audio, grid):
    """What the model hears at each step: the audio of the step, and its average over about 5 seconds."""
    audio = audio.astype("f4") / 24
    total = np.vstack([np.zeros((1, audio.shape[1])), np.cumsum(audio, axis=0, dtype="f8")])
    i = np.arange(len(audio))
    a, b = (i - 38).clip(0), (i + 39).clip(max=len(audio))
    around = (total[b] - total[a]) / (b - a)[:, None]
    step = (grid[:, 1:2] - 65) / 15
    place = np.eye(10, dtype="f4")[grid[:, 2].astype(int)]
    return np.hstack([audio, around, step, place]).astype("f4")


def load_data(path=DATA / "rhythm.npz"):
    """Per map, from its first to its last note: map number, start in the grid, model input, grid, labels, kiai, new combos."""
    d = dict(np.load(path))
    maps = []
    for m, a, e, k, n in zip(d["map"], d["start"], *(np.split(d[c], d["ends"][:-1]) for c in ("labels", "kiai", "new_combo"))):
        first, last = np.flatnonzero(np.isin(e, (CIRCLE, START)))[[0, -1]]
        played, g = slice(first, last + 1), d["grid"][a:a + len(e)]
        maps.append((m, a + first, model_input(d["audio"][a:a + len(e)], g)[played], g[played], e[played], k[played], n[played]))
    numbers, starts, inputs, grids, labels, kiai, new_combos = zip(*maps)
    return np.array(numbers), np.array(starts), inputs, grids, labels, kiai, new_combos


def measure(labels, new_combos):
    """The controls of a rhythm, in the order of CONTROLS."""
    starts = np.flatnonzero(np.isin(labels, (CIRCLE, START)))
    gaps = np.diff(starts)
    if not (gaps <= BREAK).any():
        return np.zeros(4, "f4")
    return np.array([1 / gaps[gaps <= BREAK].mean(), np.mean(labels[starts] == START), np.mean(gaps == 1), np.mean(new_combos[starts])], "f4")


def dilated_filters(width, dropout):
    """Wider and wider filters, up to about 8 seconds on each side."""
    return nn.ModuleList(nn.Sequential(nn.GroupNorm(1, width), nn.Conv1d(width, width, 3, padding=d, dilation=d),
                                       nn.GELU(), nn.Dropout(dropout), nn.Conv1d(width, width, 1))
                         for d in (1, 2, 4, 8, 16, 32, 64))


class RhythmModel(nn.Module):
    def __init__(self, n_input=203, width=192, memory=256):
        super().__init__()
        self.input = nn.Linear(n_input + len(CONTROLS), width)
        self.encoder = dilated_filters(width, 0.15)
        # the decoder is a GRU, which remembers everything it has written so far
        self.previous = nn.Embedding(8, 16)
        self.decoder = nn.GRU(width + HISTORY * 16, memory, batch_first=True)
        self.output = nn.Sequential(nn.Dropout(0.15), nn.Linear(memory + width, width), nn.GELU(), nn.Linear(width, 6))   # 5 labels, then new combo

    def encode(self, x, controls):
        """x: (batch, step, input); controls: (batch, 4)."""
        centre, spread = torch.tensor([[0.38, 0.25, 0.04, 0.33], [0.07, 0.1, 0.05, 0.1]], device=x.device)
        c = (controls - centre) / spread   # otherwise a small difference in density goes unnoticed
        h = self.input(torch.cat([x, c[:, None].expand(-1, x.shape[1], -1)], -1)).transpose(1, 2)
        for block in self.encoder:
            h = h + block(h)
        return h.transpose(1, 2)

    def decode(self, h, previous, state=None):
        """previous: (batch, step, HISTORY) labels already written, the most recent first."""
        m, state = self.decoder(torch.cat([h, self.previous(previous).flatten(2)], -1), state)
        return self.output(torch.cat([m, h], -1)), state

    def forward(self, x, controls, previous):
        return self.decode(self.encode(x, controls), previous)[0]


def limits(x):
    """Longest silence (steps), longest slider (steps), longest burst (notes), steps where a break is allowed, steps where the music is loud."""
    x = np.asarray(x)
    step = np.median(x[:, 192]) * 15 + 65
    volume = np.convolve(x[:, :96].mean(1), np.ones(9) / 9, "same")
    # a silence ends on a beat; above 200 BPM, no burst of more than 5 notes
    return 4 * int(SILENCE_MS / step / 4), 2 * int(SLIDER_MS / step / 2), 5 if step < 75 else 8, volume < QUIET, volume > LOUD


@torch.no_grad()
def generate(model, inputs, controls, temperature=0.85, seed=0):
    """(labels, new combos): two lists, one sequence per song. inputs: list of arrays (step, input)."""
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    n = max(map(len, inputs))
    x = torch.stack([nn.functional.pad(torch.as_tensor(e), (0, 0, 0, n - len(e))) for e in inputs]).to(device)
    h = model.encode(x, torch.as_tensor(np.stack(controls)).to(device))
    previous = torch.full((len(inputs), 1, HISTORY), UNKNOWN, device=device)
    allowed, state, written, opened = ALLOWED.to(device), None, [], []
    silence_max, slider_max, burst_max, breaks, louds = zip(*map(limits, inputs))
    silence_max, slider_max, burst_max = (torch.tensor(v, device=device) for v in (silence_max, slider_max, burst_max))
    breaks = torch.stack([torch.from_numpy(np.pad(c, (0, n - len(c)), constant_values=True)) for c in breaks]).to(device)
    louds = torch.stack([torch.from_numpy(np.pad(c, (0, n - len(c)))) for c in louds]).to(device)
    empty = torch.zeros(len(inputs), 15, dtype=torch.long, device=device)   # were the 15 previous steps empty?
    started = torch.zeros(len(inputs), dtype=torch.bool, device=device)
    silence = run = held = torch.zeros(len(inputs), dtype=torch.long, device=device)   # empty steps, consecutive notes and held slider, just before
    for k in range(n):
        l, state = model.decode(h[:, k:k + 1], previous, state)
        last = previous[:, 0, 0]
        rule = allowed[(~((last == START) | (last == START + OPENS) | (last == HOLD))).long()]   # a started slider must end
        rule[:, NOTHING] &= (silence + 1 < silence_max) | breaks[:, k]
        rule[:, NOTHING] &= ~louds[:, k] | ((silence < 3) & (empty.sum(1) < 11))
        rule[:, [CIRCLE, START]] &= (run < burst_max)[:, None]
        rule[:, HOLD] &= held < slider_max - 1
        e = torch.multinomial((l[:, 0, :5] / temperature).masked_fill(~rule, -1e9).softmax(-1), 1)
        written.append(e)
        note = (e[:, 0] == CIRCLE) | (e[:, 0] == START)
        new_combo = note & (~started | (torch.rand(len(e), device=device) < (l[:, 0, 5] / COMBO_TEMPERATURE).sigmoid()))   # the first note always opens one
        started |= note
        opened.append(new_combo[:, None])
        silence = torch.where(e[:, 0] == NOTHING, silence + 1, 0)
        empty = torch.cat([empty[:, 1:], (e == NOTHING).long()], 1)
        held = torch.where(e[:, 0] == HOLD, held + 1, 0)
        run = torch.where(note, run + 1, 0)
        previous = torch.cat([(e + OPENS * new_combo[:, None])[:, None], previous[:, :, :-1]], -1)
    return tuple([v[:len(x)] for v, x in zip(torch.cat(t, 1).cpu().numpy(), inputs)] for t in (written, opened))
