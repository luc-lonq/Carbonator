"""Placement model: where each object goes, with which shape and which direction."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .objects import BURST, CIRCLE, SLIDER
from .shapes import ENTRY, EXIT, N_SHAPES, PATHS, STRAIGHT, TEMPLATE, rotate

CONTEXT = 64              # the model sees 64 objects back: beyond that, it learns almost nothing more
HISTORY = 16              # starts of the 16 previous objects, plus the end of the last one
MEMORIES = 3              # shape and direction of the previous object and of the last two sliders (-1 = none)
GESTURES = 5              # previous jumps whose size and angle are given
CELL, COLUMNS, ROWS = 16, 32, 24
NO_CELL = COLUMNS * ROWS
SPACINGS = np.array([0, 6, 14, 22, 30, 40, 50, 65, 90])   # shapes of a burst, in px
N_FORMS, N_DIRECTIONS = N_SHAPES + len(SPACINGS), 32
CIRCLE_PX, VISIBLE_MS = 72, 600   # a circle is 73 px wide at CS 4, and stays on screen for about this long
THEME = 20                # within a section, the chosen slider shape is 20 times more likely
CURVES, SPECIALS = (4, 5), range(13, 21)   # templates of the slight curves (45 and 25 degrees) and of the shapes with several points
OFF_ANGLE = 0.01          # weight of a slider without the angle of the map: only if the others leave the playfield
MAP_ANGLES = [0, 0.881, 0.087, 0.028, 0.004]   # main slider angle of 1378 dataset maps (0 to 4, see axis_angle), never 0
SLOW_MS, REGULAR = 160, 2   # between two notes further apart than this, the gesture prefers to keep the same angle; how strongly
LONG_PX = 150             # a longer slider may also take the special shape of the map
CENTRES = np.column_stack([np.arange(NO_CELL) % COLUMNS, np.arange(NO_CELL) // COLUMNS]) * CELL + CELL / 2


def to_cell(x, y):
    return (np.clip(y, 0, 383) // CELL * COLUMNS + np.clip(x, 0, 511) // CELL).astype("i8")


def log_ms(ms):
    return np.log((np.clip(ms, 0, 2000) + 15) / 150)


def combo_position(new_combo):
    """(rank of each object in its combo, 0 for the first; size of this combo)."""
    new_combo = np.asarray(new_combo, dtype=bool)
    starts = np.flatnonzero(np.r_[True, new_combo[1:]])   # the first object always opens a combo
    sizes = np.diff(np.r_[starts, len(new_combo)])
    return np.arange(len(new_combo)) - np.repeat(starts, sizes), np.repeat(sizes, sizes)


def describe_objects(o, intensity, cross_screen, bpm):
    """What the model knows about each object: the rhythm around it, its kind, its length, its place in the combo, the wanted intensity (px),
    and for the whole map: is it cross screen, and at which BPM its notes jump (see jump_bpm)."""
    t, end_t = o.t.to_numpy(), o.end_t.to_numpy()
    silence = np.r_[2000, t[1:] - end_t[:-1]]   # from the end of the previous object to the start of this one
    since = np.r_[2000, np.diff(t)]
    rank, size = combo_position(o.new_combo)
    return np.column_stack([
        log_ms(silence), log_ms(since), log_ms(end_t - t), log_ms(np.r_[silence[1:], 2000]),
        o.kind == SLIDER, o.kind == BURST, o.n_notes / 8, o.length.clip(upper=600) / 200, o.spans % 2, o.forced,
        rank == 0, np.r_[rank[1:] == 0, True], rank.clip(0, 8) / 4, size.clip(0, 12) / 4,
        (np.asarray(intensity) - 300) / 80, np.full(len(o), cross_screen), np.full(len(o), (bpm - 230) / 40)]).astype("f4")


def heading_after(heading, jump, kind, f, direction, returns):
    """Which way the player is moving (radians) at the end of an object. NaN at the beginning.

    jump: the move that brought them to the start of the object; returns: slider with an even number of spans, which ends where it started."""
    if kind == SLIDER:
        return direction + ENTRY[f] + np.pi if returns else direction + EXIT[f]
    if kind == BURST and f != N_SHAPES:
        return direction
    return np.arctan2(jump[1], jump[0]) if np.hypot(*jump) > CELL else heading   # a stacked note does not change the gesture


def describe_pairs():
    """For any two cells: the distance (in 10 levels) and the angle (5 waves) from one to the other. Zero if the first one is NO_CELL."""
    c = torch.from_numpy(CENTRES).float()
    v = c[None] - c[:, None]
    levels = torch.linspace(0, 560, 10)
    distances = torch.exp(-((v.norm(dim=-1, keepdim=True) - levels) / 62) ** 2)
    angles = torch.atan2(v[..., 1], v[..., 0])[..., None] * torch.arange(1, 6)
    with_none = lambda x: torch.cat([x, torch.zeros(1, *x.shape[1:])])
    return with_none(distances), with_none(torch.cat([angles.cos(), angles.sin()], -1))


def describe_cells():
    c = torch.arange(NO_CELL)
    xy = torch.stack([(c % COLUMNS + 0.5) / COLUMNS, (c // COLUMNS + 0.5) / COLUMNS], 1)
    waves = torch.tensor([(i, j) for i in range(-8, 9) for j in range(9) if (i, j) != (0, 0)]).float()
    angles = torch.pi * xy @ waves.T
    return torch.cat([torch.cat([angles.sin(), angles.cos()], 1), torch.zeros(1, 2 * len(waves))])


def rotary(x, angles):
    """Position of each object in the sequence, written as a rotation (RoPE): only the gap between two objects matters."""
    a, b = x.chunk(2, -1)
    return torch.cat([a * angles.cos() - b * angles.sin(), a * angles.sin() + b * angles.cos()], -1)


class Block(nn.Module):
    """A transformer layer. cache: what it kept from the previous objects, to generate without reading everything again."""
    def __init__(self, width, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, nn.Dropout(dropout)
        self.norm, self.qkv, self.mix = nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(4 * width, width))

    def forward(self, x, angles, cache=None):
        q, k, v = self.qkv(self.norm(x)).unflatten(-1, (3, self.heads, -1)).permute(2, 0, 3, 1, 4)
        q, k = rotary(q, angles), rotary(k, angles)
        if cache is not None:
            cache[:] = k, v = [torch.cat([old, new], 2)[:, :, -CONTEXT:] for old, new in zip(cache, (k, v))] if cache else [k, v]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=cache is None)
        x = x + self.dropout(self.mix(a.transpose(1, 2).flatten(2)))
        return x + self.dropout(self.mlp(x))


class PlacementModel(nn.Module):
    def __init__(self, n_rhythm=17, width=192, layers=4, heads=6, dropout=0.15):
        super().__init__()
        self.register_buffer("cells", describe_cells(), persistent=False)
        distances, angles = describe_pairs()
        self.register_buffer("distances", distances, persistent=False)
        self.register_buffer("angles", angles, persistent=False)
        self.register_buffer("centres", torch.tensor([[c % COLUMNS, c // COLUMNS] for c in range(NO_CELL)] + [[0, 0]]) * CELL / 300, persistent=False)
        self.register_buffer("speeds", 1000 ** -torch.linspace(0, 1, width // heads // 2), persistent=False)
        n, levels, waves = self.cells.shape[1], distances.shape[-1], angles.shape[-1]
        self.rhythm = nn.Linear(n_rhythm, width)
        self.previous = nn.Linear((HISTORY + 1) * n, width)
        self.gestures = nn.Linear(3 * GESTURES, width)
        self.old_form, self.old_direction = nn.Embedding(N_FORMS + 1, 32), nn.Embedding(N_DIRECTIONS + 1, 32)
        self.memories = nn.Linear(MEMORIES * 64, width)
        self.blocks = nn.ModuleList(Block(width, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        # three ways to score a cell: its place on the playfield, the gesture to get there, its distance to the last 5 starts
        self.place = nn.Linear(width, n)
        self.gesture = nn.Linear(width, levels * (1 + waves))
        self.comeback = nn.Linear(width, 5 * levels)
        for output in (self.place, self.gesture, self.comeback):
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)
        self.start = nn.Linear(n + 9, width)
        self.form = nn.Embedding(N_FORMS, width)
        self.to_form = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, N_FORMS))
        self.to_direction = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2 * N_DIRECTIONS))
        allowed = torch.ones(3, N_FORMS, dtype=torch.bool)
        allowed[SLIDER, N_SHAPES:] = allowed[BURST, :N_SHAPES] = False
        self.register_buffer("allowed", allowed, persistent=False)

    def last_gestures(self, p):
        """Size of the last jumps, and how much the player turned between two jumps."""
        d = p[..., :GESTURES + 1]
        v = self.centres[d[..., :-1]] - self.centres[d[..., 1:]]
        exists = (d[..., 1:] != NO_CELL).float()
        angle = torch.atan2(v[..., 1], v[..., 0])
        turn = F.pad(angle[..., :-1] - angle[..., 1:], (0, 1))
        both = F.pad(exists[..., 1:], (0, 1))
        return torch.cat([v.norm(dim=-1) * exists, turn.cos() * both, turn.sin() * both], -1)

    def read(self, t, p, s, caches=None, rank=0):
        """t: the rhythm; p: the previous positions; s: the previous shapes and directions. caches: one list per layer."""
        x = self.rhythm(t) + self.previous(self.cells[p].flatten(2)) + self.gestures(self.last_gestures(p))
        x = x + self.memories(torch.cat([self.old_form(s[..., 0] + 1), self.old_direction(s[..., 1] + 1)], -1).flatten(2))
        angles = torch.arange(rank, rank + x.shape[1], device=x.device)[:, None] * self.speeds
        for i, block in enumerate(self.blocks):
            x = block(x, angles, None if caches is None else caches[i])
        return self.norm(x)

    def score_cells(self, h, p, heading):
        """heading: direction of the current gesture, in radians (NaN: none)."""
        score = self.place(h) @ self.cells[:NO_CELL].T
        k = heading.nan_to_num()[..., None] * torch.arange(1, 6, device=h.device)
        base, cosine, sine = self.gesture(h).unflatten(-1, (self.distances.shape[-1], -1)).split([1, 5, 5], -1)
        c, s = ((f(k) * ~heading.isnan()[..., None])[..., None, :] for f in (torch.cos, torch.sin))
        weights = torch.cat([base, cosine * c - sine * s, cosine * s + sine * c], -1)   # the angle is counted from the gesture
        by_angle = self.distances[p[..., HISTORY]] @ weights
        score = score + by_angle[..., 0] + (by_angle[..., 1:] * self.angles[p[..., HISTORY]]).sum(-1)
        for i, w in enumerate(self.comeback(h).chunk(5, -1)):
            score = score + (self.distances[p[..., i]] @ w[..., None])[..., 0]
        return score

    def depart(self, h, c, end):
        """(h, with the chosen start and the momentum of the player; direction of the momentum)"""
        v = self.centres[c] - self.centres[end]
        angle = torch.atan2(v[..., 1], v[..., 0])
        waves = angle[..., None] * torch.arange(1, 5, device=c.device)
        momentum = torch.cat([v.norm(dim=-1, keepdim=True), waves.sin(), waves.cos()], -1) * (end != NO_CELL)[..., None]
        return h + self.start(torch.cat([self.cells[c], momentum], -1)), angle

    def score_forms(self, h, c, end, kind):
        return self.to_form(self.depart(h, c, end)[0]).masked_fill(~self.allowed[kind], -1e9)

    def score_directions(self, h, c, end, f):
        h, angle = self.depart(h, c, end)
        field, momentum = self.to_direction(h + self.form(f)).chunk(2, -1)   # the direction on the playfield, and relative to the momentum
        k = torch.arange(N_DIRECTIONS, device=c.device) - (angle / (2 * np.pi / N_DIRECTIONS)).round().long()[..., None]
        return field + momentum.gather(-1, k % N_DIRECTIONS)


HEADINGS = np.arange(N_DIRECTIONS) * 2 * np.pi / N_DIRECTIONS
SLIDER_PATHS = np.stack([[rotate(p, a) for a in HEADINGS] for p in PATHS])   # each slider shape in each direction, for a length of 1
LINES = np.column_stack([np.cos(HEADINGS), np.sin(HEADINGS)])[:, None]


def possible_paths(f, xy, length, n_steps):
    """The 32 possible paths of a form: (direction, point, xy)."""
    if f < N_SHAPES:
        return xy + SLIDER_PATHS[f] * length
    return xy + LINES * SPACINGS[f - N_SHAPES] * np.arange(n_steps + 1)[None, :, None]


def overflow(p):
    """How many px each path leaves the playfield by."""
    return np.maximum(-p, p - [512, 384]).max(axis=(1, 2)).clip(min=0)


def too_close(wanted_jump, last_jumps, t, previous):
    """The cells that would make a small jump between two circles when the four previous ones were twice as big.

    last_jumps: (jump size / wanted size, free time) of the previous jumps. previous: (end, path) of the last objects."""
    end, path = previous[-1]
    free = t - end
    if len(last_jumps) < 4 or free > 500 or free < 0.75 * last_jumps[-1][1]:   # after a break, or a faster note: allowed
        return np.zeros(NO_CELL, dtype=bool)
    usual = np.median([jump for jump, _ in last_jumps[-4:]]) * wanted_jump
    return np.hypot(*(CENTRES - path[-1]).T) < min(usual / 2, 200)


def same_angle(end, heading, turn):
    """What each cell gains if the player turns there as much as on the previous jump (0), or the opposite way (-2). turn: in radians."""
    v = CENTRES - end
    return np.cos(np.arctan2(v[:, 1], v[:, 0]) - heading - turn) - 1


def readable(c, t, previous, forbidden=False):
    """Moves the chosen cell, as little as possible, if a note would be confusing there.

    Confusing: half over a note still on screen, or in the same place for the 3rd time. Mappers stack two notes
    exactly, or do not let them touch. previous: (end, path) of the last 8 objects."""
    distance = lambda p: np.hypot(*(CENTRES[:, None] - p).T)   # (point, cell)
    bad = (distance(np.array([path[0] for _, path in previous])) < CIRCLE_PX).sum(0) >= 2
    bad |= forbidden
    for end, path in previous:
        if t - end <= VISIBLE_MS:
            d = distance(path)
            bad |= (d.min(0) < CIRCLE_PX) & ((d[0] > 1) | (d[0][c] > 20))   # stacking: only if it was already almost on top
    return np.where(bad, np.inf, np.hypot(*(CENTRES - CENTRES[c]).T)).argmin()


def likely(l, share=0.95):
    """Drops the most unlikely choices (5 % all together): they produced a small jump in the middle of big ones."""
    p, i = l.softmax(-1).sort(-1, descending=True)
    return l.masked_fill(torch.zeros_like(l, dtype=torch.bool).scatter(-1, i, p.cumsum(-1) - p >= share), -1e9)


def axis_angle(d):
    """Angle of a direction (0 to 31) with the closest axis, horizontal or vertical: 0 to 4, in steps of 11.25 degrees."""
    d = np.asarray(d) % (N_DIRECTIONS // 4)
    return np.minimum(d, N_DIRECTIONS // 4 - d)


class Palette:
    """The sliders of a map: the straight one, one slight curve, one special shape for the long ones, and a single angle with the axes.

    The first slider of each sort picks its shape, and it is kept for the whole map. Within a section, one of the shapes dominates.
    angle: the angle of every slider with the axes, 0 to 4 (see axis_angle); None: the first slider picks it (v0.1)."""
    def __init__(self, angle=None):
        self.curve, self.special, self.angle, self.themes = None, None, angle, {}

    def restrict(self, l, section, long):
        """The scores l of the shapes, limited to the palette. section: type of section."""
        choices = [STRAIGHT, *(CURVES if self.curve is None else [self.curve])]
        if long:
            choices += SPECIALS if self.special is None else [self.special]
        theme, opposite = (self.themes.get((s, long)) for s in (section, (section + 2) % 4))   # kiai differs from normal, build-up from calm
        template = torch.from_numpy(TEMPLATE).to(l.device)
        l = l.masked_fill(~torch.isin(template, torch.tensor(choices, device=l.device)), -1e9)
        if theme is not None:
            return l + np.log(THEME) * (template == theme)
        return l if opposite is None else l.masked_fill(template == opposite, -1e9)

    def directions(self):
        """The weight of each direction."""
        return np.ones(N_DIRECTIONS) if self.angle is None else np.where(axis_angle(np.arange(N_DIRECTIONS)) == self.angle, 1, OFF_ANGLE)

    def remember(self, f, d, section, long):
        template = int(TEMPLATE[f])
        if template in CURVES:
            self.curve = self.curve or template
        elif template in SPECIALS:
            self.special = self.special or template
        self.themes.setdefault((section, long), template)
        if self.angle is None:
            self.angle = int(axis_angle(d))


@torch.no_grad()
def place(model, maps, intensities, cross_screen, bpm, sections=None, temperature=0.8, seed=0, angles=MAP_ANGLES):
    """Returns (x, y, form, path) per object. maps: one table of objects per map.

    intensities: wanted jump size per object; cross_screen: one bool per map or per object; bpm: jump BPM per map or per object;
    sections: type of section per object, the map then keeps the same slider shapes and the same slider angle (see Palette);
    angles: how likely each slider angle is (None: the first slider picks it, as in v0.1)."""
    device = model.norm.weight.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    draw = lambda l: torch.multinomial(l.softmax(-1), 1)[:, 0]
    sizes = [len(o) for o in maps]
    n_max = max(sizes)
    batch = lambda v: torch.from_numpy(np.stack([np.concatenate([x, np.zeros((n_max - len(x), *x.shape[1:]), x.dtype)]) for x in v]))
    t = batch([describe_objects(o, i, c, b) for o, i, c, b in zip(maps, intensities, cross_screen, bpm)]).to(device)
    kind = batch([o.kind.to_numpy("i8") for o in maps]).to(device)
    forced, length, n_notes = (batch([o[c].to_numpy("f8") for o in maps]).numpy() for c in ("forced", "length", "n_notes"))
    returns = batch([(o.spans % 2 == 0).to_numpy() for o in maps]).numpy()
    p, s = np.full((len(maps), HISTORY + 1), NO_CELL), np.full((len(maps), MEMORIES, 2), -1)
    placed, jumps, next_xy, caches = [[] for _ in maps], [[] for _ in maps], [None] * len(maps), [[] for _ in model.blocks]
    start, end = ([o[c].to_numpy("f8") for o in maps] for c in ("t", "end_t"))
    headings, turns, palettes, last_xy = np.full(len(maps), np.nan), np.full(len(maps), np.nan), [Palette(None if angles is None else rng.choice(5, p=angles)) for _ in maps], None
    for k in range(n_max):
        h = model.read(t[:, [k]], *(torch.from_numpy(x).to(device)[:, None] for x in (p, s)), caches, k)[:, 0]
        came_from = torch.from_numpy(p[:, HISTORY]).to(device)
        previous = [[(end[j][i], placed[j][i][3]) for i in range(max(0, k - 8), k)] if k < sizes[j] else [] for j in range(len(maps))]
        forbidden = np.zeros((len(maps), NO_CELL), dtype=bool)
        for j, seen in enumerate(previous):
            if seen and kind[j, k - 1] == kind[j, k] == CIRCLE:
                forbidden[j] = too_close(intensities[j][k], jumps[j], start[j][k], seen)
        l_cell = model.score_cells(h, torch.from_numpy(p).to(device), torch.from_numpy(headings).float().to(device))
        l_cell = l_cell.masked_fill(torch.from_numpy(forbidden).to(device), -1e9)
        for j in range(len(maps)):
            if 0 < k < sizes[j] and start[j][k] - start[j][k - 1] > SLOW_MS and not np.isnan(turns[j]):
                l_cell[j] += REGULAR * torch.from_numpy(same_angle(last_xy[j], headings[j], turns[j])).float().to(device)
        c = draw(likely(l_cell / temperature)).cpu().numpy()
        c = np.array([readable(x, start[j][k], previous[j], forbidden[j]) if previous[j] else x for j, x in enumerate(c)])
        xy = np.column_stack([c % COLUMNS, c // COLUMNS]) * CELL + CELL / 2
        for j in range(len(maps)):
            if forced[j, k] and k < sizes[j]:   # the continuation of a burst
                xy[j] = np.clip(next_xy[j], 0, [511, 383])
        c = torch.from_numpy(to_cell(xy[:, 0], xy[:, 1])).to(device)
        l_form = model.score_forms(h, c, came_from, kind[:, k])   # no temperature: otherwise it copies itself and only makes straight sliders
        for j in range(len(maps)):
            if sections is not None and k < sizes[j] and kind[j, k] == SLIDER:
                l_form[j, :N_SHAPES] = palettes[j].restrict(l_form[j, :N_SHAPES], sections[j][k], length[j, k] > LONG_PX)
        f = draw(l_form)
        p_direction = (model.score_directions(h, c, came_from, f) / temperature).softmax(-1).cpu().numpy()
        f, order = f.cpu().numpy(), l_form.argsort(-1, descending=True).cpu().numpy()
        jump = xy - last_xy if k else np.zeros_like(xy)   # from the end of the previous object
        last_xy = xy.copy()
        for j in range(len(maps)):
            if k >= sizes[j]:
                continue
            f_j, d_j, path = -1, -1, xy[[j]]
            if kind[j, k] != CIRCLE:
                n_steps = int(n_notes[j, k] - 1 + (k + 1 < sizes[j] and forced[j, k + 1]))
                low, high = (N_SHAPES, N_FORMS) if kind[j, k] == BURST else (0, N_SHAPES)
                candidates = [f[j], *(x for x in order[j] if low <= x < high)]
                outside = [overflow(possible_paths(x, xy[j], length[j, k], n_steps)) for x in candidates]
                # the first form that fits in the playfield; otherwise the one that leaves it the least
                q = next((q for q, x in enumerate(outside) if x.min() <= 0), int(np.argmin([x.min() for x in outside])))
                f_j, weights = candidates[q], p_direction[j] * (outside[q] <= max(0, outside[q].min())) + 1e-12 * (outside[q] <= outside[q].min())
                paths = possible_paths(f_j, xy[j], length[j, k], n_steps)
                visible = [path[0] for end_, path in previous[j] if start[j][k] - end_ <= VISIBLE_MS and np.hypot(*(path[0] - xy[j])) > 1]
                if kind[j, k] == SLIDER and visible:   # a slider does not run over a note still on screen
                    weights = weights * (np.hypot(*(paths[:, :, None] - np.array(visible)).transpose(3, 0, 1, 2)).min((1, 2)) > CIRCLE_PX) + 1e-9 * weights
                if kind[j, k] == SLIDER and sections is not None:
                    weights = weights * palettes[j].directions()
                d_j = rng.choice(N_DIRECTIONS, p=weights / weights.sum())
                path = paths[d_j]
                if kind[j, k] == BURST:
                    next_xy[j], path = path[-1], path[:int(n_notes[j, k])]
                    last_xy[j] = path[-1]
                elif not returns[j, k]:
                    last_xy[j] = path[-1]
            if previous[j]:
                jumps[j].append((np.hypot(*jump[j]) / intensities[j][k], start[j][k] - end[j][k - 1]))
            placed[j].append((*xy[j], f_j, path))
            s[j, 0] = f_j, -1 if f_j == N_SHAPES else d_j   # a stacked burst has no direction
            if kind[j, k] == SLIDER:
                s[j, 1:] = (f_j, d_j), s[j, 1]
                if sections is not None:
                    palettes[j].remember(f_j, d_j, sections[j][k], length[j, k] > LONG_PX)
            turns[j] = np.arctan2(jump[j][1], jump[j][0]) - headings[j] if kind[j, k] == CIRCLE and np.hypot(*jump[j]) > CELL else np.nan
            headings[j] = heading_after(headings[j], jump[j], kind[j, k], f_j, HEADINGS[d_j], returns[j, k])
        p = np.column_stack([c.cpu().numpy(), p[:, :HISTORY - 1], to_cell(last_xy[:, 0], last_xy[:, 1])])
    return placed


def note_positions(placed, kinds):
    """Position of each note, with bursts unfolded."""
    return np.concatenate([path if kind == BURST else path[:1] for kind, (_, _, _, path) in zip(kinds, placed)])
