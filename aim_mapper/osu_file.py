"""Read .osu files: sections and slider paths."""
import numpy as np


def section(text, name):
    """The lines of a section of a .osu file."""
    return [l for l in text.partition(f"[{name}]")[2].partition("\n[")[0].splitlines() if l.strip()]


def bezier(p):
    t = np.linspace(0, 1, max(9, 4 * len(p)))[:, None]
    q = np.repeat(p[None], len(t), 0)
    while q.shape[1] > 1:
        q = q[:, :-1] * (1 - t[:, None]) + q[:, 1:] * t[:, None]
    return q[:, 0]


def circle_arc(a, b, c):
    """Arc of a circle from a to c through b."""
    d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
    if abs(d) < 1e-3:   # aligned points
        return np.array([a, b, c])
    na, nb, nc = a @ a, b @ b, c @ c
    centre = np.array([na * (b[1] - c[1]) + nb * (c[1] - a[1]) + nc * (a[1] - b[1]),
                       na * (c[0] - b[0]) + nb * (a[0] - c[0]) + nc * (b[0] - a[0])]) / d
    start, end = (np.arctan2(*(p - centre)[::-1]) for p in (a, c))
    way = np.sign(d)
    angles = start + way * np.linspace(0, (way * (end - start)) % (2 * np.pi), 24)
    return centre + np.hypot(*(a - centre)) * np.column_stack([np.cos(angles), np.sin(angles)])


def slider_path(x, y, curve, length):
    """Points of the path, cut (or extended straight) to the right length."""
    letter, *points = curve.split("|")
    p = np.array([[x, y], *([float(v) for v in q.split(":")] for q in points)])
    if letter == "P" and len(p) == 3:
        q = circle_arc(*p)
    elif letter == "B":   # a repeated point separates two curves
        cuts = [i + 1 for i in range(1, len(p) - 1) if (p[i] == p[i + 1]).all()]
        q = np.concatenate([bezier(m) for m in np.split(p, cuts) if len(m) > 1] or [p])
    else:
        q = p
    distance = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    if distance[-1] == 0:
        return q[[0, 0]]
    i = min(np.searchsorted(distance, length), len(q) - 1)
    while distance[i] == distance[i - 1]:   # identical points at the end of the path
        i -= 1
    tip = q[i - 1] + (q[i] - q[i - 1]) * (length - distance[i - 1]) / (distance[i] - distance[i - 1])
    return np.vstack([q[:i], tip])
