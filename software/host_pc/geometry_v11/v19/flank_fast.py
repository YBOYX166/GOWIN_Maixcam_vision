"""Current-burst numerical helpers for an open two-face nomination.

No fitted data or image pixels are retained. Keep the row count and order of
all GEMV calls; compressing them can change a floating-point decision at a tie.
"""
from functools import lru_cache

import numpy as np
from udp_contest_v9 import DTYPE, reliable

from .. import panels
from ..joint import lines
from ..panels import need
from ..quality import occlusion


@lru_cache(maxsize=1, typed=True)
def _rays(fx, fy, cx, cy):
    # The pinhole transform is separable in x and y. Use panels.rays itself
    # on the diagonal to preserve the calibration arithmetic and its dtype.
    axis = np.arange(640, dtype=np.intp)
    cam = dict(fx=fx, fy=fy, cx=cx, cy=cy)
    rx, ry, _ = panels.rays(np.column_stack([axis, axis]), cam).T
    bank = np.empty((480, 640, 3), dtype=rx.dtype)
    bank[..., 0], bank[..., 1], bank[..., 2] = rx, ry[:480, None], 1.
    return np.frombuffer(bank.tobytes(), bank.dtype).reshape(-1, 3)


def rows(q, valid, cam):
    """Keep original scan order and defer coordinate expansion to near rows."""
    ids = np.flatnonzero(valid)
    d = q.ravel()[ids] / 64.0 - cam["d_cx"]
    ok = (d > 3.0) & (d < 96.0) & (ids % q.shape[1] > d + 3.0)
    if not ok.all():
        d, ids = d[ok], ids[ok]
    if q.shape == (480, 640):
        bank = _rays(cam["fx"], cam["fy"], cam["cx"], cam["cy"])
        vectors = np.take(bank, ids, axis=0)
    else:
        y, x = np.divmod(ids, q.shape[1])
        vectors = panels.rays(np.column_stack([x, y]), cam)
    xyz = vectors * (cam["fx"] * cam["baseline_mm"] / d[:, None])
    return ids, d, vectors, xyz


def neighbours(rays, b, fb, fold, d, inside):
    """Only the independent side may vote; select it after the full ray dot."""
    rows = np.flatnonzero(inside)
    predicted = fb * (rays @ b)[rows] / fold
    keep = abs(d[rows] - predicted) < 0.75
    return rows[keep], predicted[keep]


def left_samples(base, vertical, cam):
    """Left native grid only. Defer the right grid to binocular photometry."""
    # Same operation order as panels.project(base[:,None,:] + vertical, cam).
    z = base[:, None, 2] + vertical[:, 2]
    x = base[:, None, 0] + vertical[:, 0]
    y = base[:, None, 1] + vertical[:, 1]
    x = np.rint((x / z) * cam["fx"] + cam["cx"]).astype("i")
    y = np.rint((y / z) * cam["fy"] + cam["cy"]).astype("i")
    return x, y, z


def window(local):
    """Cover every possible competitor and its two-pixel derivative halo."""
    ids = np.flatnonzero(local)
    need(len(ids) > 0, "no_exterior_step")
    # Quarter-pixel steps. The image/rim tests access +/-8 samples, then
    # np.gradient needs one further sample. The caller excludes 16 at each end.
    return slice(int(ids[0]) - 9, int(ids[-1]) + 10)


def options(eyes, grid, ends, outside, filled, background):
    """All three original photometric hypotheses on the bounded sweep."""
    step = np.gradient(grid, axis=1)
    unit = step / np.maximum(1.0e-6, np.linalg.norm(step, axis=-1))[..., None]
    grad = np.array(
        [
            lines.sample(i, p + 1.4 * t) - lines.sample(i, p - 1.4 * t)
            for i, p, t in zip(eyes, grid, unit, strict=True)
        ]
    )
    paired = np.minimum(abs(grad[0]), abs(grad[1])) * (grad[0] * grad[1] > 0.0)
    signed = np.sign(grad[0]) * np.clip(paired / 18.0, 0.0, 1.0)
    shared = abs(signed.mean(1))
    images = np.array([lines.sample(i, p) for i, p in zip(eyes, grid, strict=True)])
    loss = np.minimum(1.0, abs(images[0] - images[1]) / 48.0)
    # The outer nine positions are halo, never eligible for a vote.
    ii = np.arange(len(loss))
    right, left = np.minimum(ii + 8, len(ii) - 1), np.maximum(ii - 8, 0)
    delta = loss[right] - loss[left]
    gap = delta.mean(1)
    # A perpendicular boundary must terminate at an occluding silhouette.
    dirs = np.gradient(ends, axis=1)
    dirs /= np.maximum(1.0e-8, np.linalg.norm(dirs, axis=-1))[..., None]
    across = dirs[..., [1, 0]] * [-1.0, 1.0]
    transverse = np.array(
        [
            lines.sample(i, p + 1.7 * t) - lines.sample(i, p - 1.7 * t)
            for i, p, t in zip(eyes, ends, across, strict=True)
        ]
    )
    fall = np.maximum(0.0, abs(transverse[:, left]) - abs(transverse[:, right]))
    rim = np.minimum(1.0, fall.min(0).max(1) / 90.0)
    # Keep all three hypotheses, including discontinuities of opposite sign.
    paired_score = shared * (1.0 + 0.3 * rim)
    occluded = (gap > 0.18) & (background > 0.22) & ((delta > 0.10).mean(1) > 0.35) & (rim > 0.24)
    disocclusion = np.where(occluded, gap * (1.0 + rim), 0.0)
    contact = np.where(
        (rim > 0.24) & (outside < 0.10) & (filled > 0.6), rim / (1.0 + 2.0 * background), 0.0
    )
    return np.stack([paired_score, disocclusion, contact])


def contest(eyes, cam, base, vertical, ends, outside, filled, background, local):
    """Scatter eligible scores to their original columns before tie-breaking."""
    block = window(local)
    grid = lines.projection(base[block, None, :] + vertical, cam)
    scores = np.zeros((3, len(local)), dtype=float)
    scores[:, block] = options(eyes, grid, ends[:, block], outside[block], filled[block], background[block])
    scores[:, ~local] = 0.
    return scores


# Keep joint/facets.py byte-identical for the sealed E97 historical control.
# The fast path takes precomputed observations; test_flank_fast compares
# the entire control result against facets.flat_challenge.
def challenge_interior(cam, corners, points):
    """Run both flat-wall controls on the exact Interior of these corners."""
    keep = points.ray[:, 3] > .5
    idx = points.ray[keep, 3].astype(int)
    axes = lines.basis(corners)[0]
    rays = points.ray[keep, :3]
    design, observed = rays@axes[1:].T, points.code[keep]
    depth_error = points.error(corners, cam)[keep]
    weight = points.inverse_sigma[keep].copy()
    band = np.zeros(len(idx), bool)
    for plane in (1, 2):
        ids = np.flatnonzero(idx == plane)
        need(len(ids) >= 4, "short_face_unresolved")
        order = ids[np.argsort(rays[ids]@axes[0])]
        band[order[:len(order)//2]] = True
        weight[ids] /= np.linalg.norm(weight[ids])
    scores = []
    for check in (band, ~band):
        x, y = design[~check], observed[~check]
        w = weight[~check].copy()
        for _ in range(4):
            plane, _, rank, _ = np.linalg.lstsq(x*w[:, None], y*w, rcond=None)
            need(rank == 2, "degenerate_wall")
            w = weight[~check]/np.sqrt(1.+((x@plane-y)/.18)**2)
        err = design@plane-observed
        for k in (1, 2):
            test = check & (idx == k)
            scores.append([np.median(abs(err[test])), np.median(abs(depth_error[test]))])
    flat, corner = np.mean(scores, axis=0)
    return dict(flat_px=float(flat), solid_px=float(corner), gain_px=float(flat-corner))


def depths(raw, x, y):
    """Lower median on the original eight raw exposures, including weak Q6."""
    if (not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray) or x.shape != y.shape
            or x.size < 512 or x.dtype != np.intp or y.dtype != np.intp
            or x.min() < 0 or y.min() < 0 or x.max() >= 640 or y.max() >= 480
            or len(raw) != 8 or DTYPE.itemsize != 7 or DTYPE.fields["disp_q"][:2] != (np.dtype("<u2"), 4)
            or DTYPE.fields["conf"][:2] != (np.dtype("u1"), 6)
            or any(type(f) is not np.ndarray or f.dtype != DTYPE or f.shape != (480, 640)
                   or not f.flags.c_contiguous or f.flags.writeable for f in raw)):
        return occlusion.depths(raw, x, y)
    index = (y * 640 + x).ravel()
    layers = np.empty((8, len(index)), dtype="<u2")
    count = np.zeros(len(index), dtype="u1")
    for layer, frame in zip(layers, raw, strict=True):
        # One four-byte gather per address: right Y (ignored), Q6, confidence.
        words = np.ndarray((frame.size,), "<u4", buffer=frame, offset=3, strides=(7,))[index]
        q = np.ndarray(index.shape, "<u2", buffer=words, offset=1, strides=(4,))
        conf = np.ndarray(index.shape, "u1", buffer=words, offset=3, strides=(4,))
        ok = reliable(q, conf)
        count += ok
        layer[:] = np.where(ok, q, np.uint16(65535))
    # Bitonic merge. Only the four smallest elements can supply the lower
    # median, even with eight valid samples. Invalid samples sort last.
    scratch = np.empty_like(layers[0])

    def compare(i, j):
        np.minimum(layers[i], layers[j], out=scratch)
        np.maximum(layers[i], layers[j], out=layers[j])
        layers[i] = scratch

    for offset in (0, 4):
        for i, j in ((0, 1), (2, 3), (0, 2), (1, 3), (1, 2)):
            compare(i + offset, j + offset)
    for i in range(4):
        np.minimum(layers[i], layers[7-i], out=layers[i])
    for i, j in ((0, 2), (1, 3), (0, 1), (2, 3)):
        compare(i, j)
    rank = (np.maximum(count, 1) - 1) // 2
    code = np.take_along_axis(layers[:4], rank[None], axis=0)[0]
    return code.reshape(x.shape).astype("f") / 64., count.reshape(x.shape) >= 4
