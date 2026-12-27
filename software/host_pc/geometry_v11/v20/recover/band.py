"""Unresolved projected lid. Model its two transitions as one optical band.

An interior parallel edge closer than a few pixels suppresses traditional
line extraction. Here its separation is constrained by perspective, not
fitted by picking the second brightest stripe. The measured silhouette
is checked independently in both cameras. No Q6 sample is manufactured.
"""

import numpy as np

from ...joint import lines
from ...panels import need
from .. import roof

UPPER = np.array([1, 3, 7, 5])
RAYS = np.linspace(0.12, 0.88, 19)
OFFSETS = np.arange(-7.0, 9.0)
SHIFT = np.arange(-3.0, 3.01, 0.125)
BLUR = np.array([0.6, 0.9, 1.25, 1.65])


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def ray(uv, i, j):
    """Distance from the outer edge into the *finite* projected roof polygon."""
    origin = uv[i] + RAYS[:, None] * (uv[j] - uv[i])
    tangent = uv[j] - uv[i]
    direction = np.array([-tangent[1], tangent[0]])
    norm = np.linalg.norm(direction)
    need(norm > 0.0, "flat_projection")
    normal = direction / norm
    normal *= np.sign((uv[UPPER].mean(0) - uv[i]) @ normal)
    gap = np.full(len(origin), np.inf)
    for a, b in zip(UPPER, np.roll(UPPER, -1), strict=True):
        if {i, j} == {a, b}:
            continue
        side = uv[b] - uv[a]
        det = cross(normal, side)
        if abs(det) < 1.0e-8:
            continue
        v = uv[a] - origin
        t = cross(v, side) / det
        along = cross(v, normal) / det
        valid = (t > 0.0) & (along >= -1.0e-8) & (along <= 1.0 + 1.0e-8)
        gap = np.where(valid, np.minimum(t, gap), gap)
    return origin, normal, gap, norm


def response(samples, gap):
    """Per-profile least squares with variable projection of three intensities.

    Model I = B + a*S(t) + b*S(t-w), with optical width w and one
    common translation. S is a smooth step, with an unknown blur. Centre
    to eliminate B, invert only the two-column Gram matrix, and compare
    against a nested one-step model.
    """
    level = samples[:, None, None]
    p = OFFSETS[None, None, None, :] - SHIFT[None, None, :, None]
    k = 0.85 / BLUR[None, :, None, None]
    u = 0.5 + 0.5 * np.tanh(k * p)
    v = 0.5 + 0.5 * np.tanh(k * (p - gap[:, None, None, None]))

    def dc(x):
        return x - x.mean(-1, keepdims=True)

    def dot(x, y):
        return np.sum(x * y, axis=-1)

    x, y, data = map(dc, (u, v, level))
    xx, xy, yy = dot(x, x), dot(x, y), dot(y, y)
    xz, yz, zz = dot(x, data), dot(y, data), dot(data, data)
    det = xx * yy - xy * xy
    denom = np.maximum(1.0e-6, det)
    a = (yy * xz - xy * yz) / denom
    b = (xx * yz - xy * xz) / denom
    bkg = level.mean(-1) - a * u.mean(-1) - b * v.mean(-1)
    lid = bkg + a
    face = lid + b
    single = np.minimum(
        zz - xz * xz / np.maximum(xx, 1.0e-7), zz - yz * yz / np.maximum(yy, 1.0e-7)
    ).min((1, 2))
    fit = np.maximum(0.0, zz - xz * a - yz * b)
    # The same optical band must have two resolvable, opposite signed
    # transitions. A simple step at the meeting of two walls is insufficient.
    good = (
        (det > 1.0e-4)
        & (np.minimum(abs(a), abs(b)) >= 9.0)
        & (a * b < 0.0)
        & (np.minimum(np.minimum(bkg, lid), face) >= -4.0)
        & (np.maximum(np.maximum(bkg, lid), face) <= 259.0)
    )
    cost = np.where(good, fit, np.inf)
    n = len(samples)
    cols = cost.reshape(n, -1).argmin(1)
    eye = np.arange(n), cols // len(SHIFT), cols % len(SHIFT)
    gain = single - cost[eye]
    accepted = (
        np.isfinite(gain)
        & (gain > len(OFFSETS) * 2.0)
        & (cost[eye] < 0.55 * single)
        & (cost[eye] < 0.18 * zz[:, 0, 0])
        & (abs(SHIFT[eye[2]]) < 3.0)
    )
    return SHIFT[eye[2]], np.sign(a[eye]), accepted


def extract(eyes, points, cam):
    uv = lines.projection(points, cam)
    need(lines.facing(points, cam)[1, 0], "hidden_lid")
    edges = []
    targets = []
    scales = []
    for i, j, outer in lines.visible(points, cam):
        if not (outer and i & 1 and j & 1):
            continue
        projection = [ray(plane, i, j) for plane in uv]
        origin, normal, gaps, length = map(np.stack, zip(*projection, strict=True))
        probe = origin[:, :, None, :] + normal[:, None, None, :] * OFFSETS[None, None, :, None]
        rows, cols = eyes[0].shape
        keep = ((gaps >= 1.10) & (gaps <= 5.5)).all(0) & np.all(
            (probe > 1.0) & (probe < [cols - 2, rows - 2]), axis=(0, 2, 3)
        )
        if keep.sum() < 6 or length.min() < 12.0:
            continue
        signal = np.stack([lines.sample(im, x) for im, x in zip(eyes, probe, strict=True)])
        estimates = [response(v[keep], w[keep]) for v, w in zip(signal, gaps, strict=True)]
        delta, sign, ok = map(np.stack, zip(*estimates, strict=True))
        paired = ok.all(0) & (sign[0] == sign[1]) & (abs(delta[0] - delta[1]) <= 1.25)
        if paired.sum() < 6:
            continue
        dominant = np.sign(sign[0, paired].sum())
        align = np.median(delta[:, paired], axis=1, keepdims=True)
        paired &= (sign[0] == dominant) & (abs(delta - align) <= 1.0).all(0)
        if paired.sum() < max(6, 0.50 * keep.sum()):
            continue
        select = origin[:, keep][:, paired] + normal[:, None] * delta[:, paired, None]
        targets.append(select)
        edges.extend([(i, j)] * int(paired.sum()))
        scales.append(float(length.min()))
    need(len(scales) >= 1, "no_two_eye_band")
    return lines.Lines(
        np.asarray(edges), np.concatenate(targets, axis=1), np.ones(len(edges)), None, None, None
    )


def measure_lid(c, e, p):
    """Find height from the exterior ray evidence. No prior on height."""
    x = p.copy()
    for _ in range(2):
        hits = extract(e.eyes, roof.vertices(c, x), c.cam)

        def err(q):
            return hits.distance(lines.projection(roof.vertices(c, q), c.cam)).reshape(-1)

        change = np.zeros(6)
        change[-1] = 0.05
        derivative = (err(x + change) - err(x - change)) / 0.10
        need((abs(derivative) > 0.05).all(), "missing_height")
        delta = -err(x) / derivative
        x[-1] += np.median(delta)
    now = extract(e.eyes, roof.vertices(c, x), c.cam)
    residual = np.abs(now.distance(lines.projection(roof.vertices(c, x), c.cam)))
    need(np.max(np.median(residual, axis=1)) < 0.6, "asymmetric_lid")
    return x, len(now.edges)
