"""Slider shapes: 13 arcs, and 8 shapes with several points (wave, bend...) with their mirrors.

Every shape has a length of 1 and goes from left to right; a slider is a shape, a direction and a length.
"""
import numpy as np

CURVATURES = np.radians([-200, -130, -95, -70, -45, -25, 0, 25, 45, 70, 95, 130, 200])
POINTS = 24   # points of a path


def resample(p, n=POINTS):
    """n evenly spaced points along a path."""
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    return np.column_stack([np.interp(np.linspace(0, d[-1], n), d, c) for c in p.T])


def rotate(p, angle):
    c, s = np.cos(angle), np.sin(angle)
    return p @ np.array([[c, s], [-s, c]])


def heading(p):
    """Direction (radians) from the first to the last point."""
    return np.arctan2(*(p[-1] - p[0])[::-1])


def arc(curvature):
    angles = curvature * (np.linspace(0, 1, POINTS) - 0.5)
    step = np.column_stack([np.cos(angles), np.sin(angles)]) / (POINTS - 1)
    return np.vstack([[0, 0], np.cumsum((step[1:] + step[:-1]) / 2, axis=0)])


def wave(height):
    """(path, control points) of an S-shaped Bezier curve."""
    c, t = np.array([[0, 0], [0.35, height], [0.65, -height], [1, 0]]), np.linspace(0, 1, 200)[:, None]
    return (1 - t) ** 3 * c[0] + 3 * t * (1 - t) ** 2 * c[1] + 3 * t ** 2 * (1 - t) * c[2] + t ** 3 * c[3], c


def bends(lengths, angles):
    """(path, control points) of straight segments; angles: in degrees, at each bend."""
    headings = np.radians(np.cumsum([0, *angles]))
    c = np.vstack([[0, 0], np.cumsum(np.array(lengths)[:, None] * np.column_stack([np.cos(headings), np.sin(headings)]), axis=0)])
    return c, np.vstack([c[:1], np.repeat(c[1:-1], 2, axis=0), c[-1:]])   # a repeated point is a sharp angle in osu!


SPECIAL = {"wave": wave(0.4), "big wave": wave(1.0), "early bend": bends([0.3, 0.7], [-60]),
           "late bend": bends([0.7, 0.3], [-60]), "middle bend": bends([0.5, 0.5], [-95]),
           "early return": bends([0.35, 0.65], [-140]), "late return": bends([0.65, 0.35], [-140]),
           "square": bends([1 / 3] * 3, [-90, -90])}
PATHS, CONTROLS = [arc(c) for c in CURVATURES], []
for path, control in SPECIAL.values():   # length 1, horizontal chord
    size, angle = np.hypot(*np.diff(path, axis=0).T).sum(), -heading(path)
    PATHS.append(resample(rotate(path / size, angle)))
    CONTROLS.append(rotate(control / size, angle))
PATHS = np.stack(PATHS + [p * [1, -1] for p in PATHS[13:]])
CONTROLS += [c * [1, -1] for c in CONTROLS]
N_SHAPES, STRAIGHT = len(PATHS), 6
MIRROR = np.r_[np.arange(12, -1, -1), np.arange(21, 29), np.arange(13, 21)]   # the same shape, curved the other way
# the type of slider, whatever its side: straight, slightly curved, curved, very curved, then the 8 special shapes
FAMILY = np.r_[3, 3, 2, 2, 1, 1, 0, 1, 1, 2, 2, 3, 3, np.arange(4, 12), np.arange(4, 12)]
FAMILY_NAMES = ["straight", "slightly curved", "curved", "very curved", *SPECIAL]
TEMPLATE = np.minimum(np.arange(N_SHAPES), MIRROR)   # the same shape, whichever way it turns
_slopes = np.diff(PATHS, axis=1)
ENTRY, EXIT = (np.arctan2(_slopes[:, k, 1], _slopes[:, k, 0]) for k in (0, -1))   # direction of the start and of the end


def recognize(points, length):
    """(closest shape, direction in radians) of a real slider."""
    p, direction = resample(points) - points[0], heading(points)
    p = rotate(p / length, -direction)
    return int(((PATHS - p) ** 2).sum((1, 2)).argmin()), direction


def osu_curve(f, path):
    """The path of shape f in .osu format. path: the real points of the slider."""
    if f == STRAIGHT:
        letter, points = "L", path[[-1]]
    elif f < len(CURVATURES):   # an arc, given by its middle and its end
        letter, points = "P", np.array([(path[11] + path[12]) / 2, path[-1]])
    else:
        length = np.hypot(*(path[-1] - path[0])) / PATHS[f][-1, 0]
        letter, points = "B", path[0] + rotate(CONTROLS[f - 13][1:] * length, heading(path))
    return letter + "".join(f"|{x:.0f}:{y:.0f}" for x, y in points)
