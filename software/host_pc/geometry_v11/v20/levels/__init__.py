"""Independent height experiment using two parallel horizontal Q6 planes.

Only the camera and its own measurement can nominate image polygons.
No scale from the proposed box is used as a height observation. All
functions are diagnostic: they cannot authorise a station measurement.
"""

from dataclasses import dataclass
from hashlib import sha256
import numpy as np

from ... import measure, panels
from ...joint import lines
from ...panels import need
from .. import hd_probe as hd, wire
from ..perimeter.scene import _floor
from ..upright.window import support as window_support, within


def _median(q, ok):
    """Median of valid codes, including the midpoint of an even population."""
    n = ok.sum(0)
    ranked = np.sort(np.where(ok, q, np.uint16(65535)), axis=0)
    col = np.arange(len(n))
    mid = (ranked[np.maximum(n - 1, 0) // 2, col].astype(float) + ranked[n // 2, col]) / 128.0
    return mid, n


def _exclude(x, y, quad, ex, ey):
    return (
        (x < quad[:, 0].min() - ex)
        | (x > quad[:, 0].max() + ex)
        | (y < quad[:, 1].min() - ey)
        | (y > quad[:, 1].max() + ey)
    )


def _codes(frames, x, y):
    q = np.stack([f["disp_q"][y, x] for f in frames])
    conf = np.stack([f["conf"][y, x] for f in frames])
    return q, wire.reliable(q, conf)


def _ground(frames, cam, left, right):
    # Keep the box and neighbouring match windows out of both eye grids.
    step = 8 if cam["width"] == 1280 else 4
    y, x = np.mgrid[6 : cam["height"] - 6 : step, 6 : cam["width"] - 6 : step]
    keep = _exclude(x, y, left, 6.0, 6.0)
    x, y = x[keep], y[keep]
    q, ok = _codes(frames, x, y)
    other = x - np.rint(q / 64.0)
    ok &= (other >= 6) & (other < cam["width"] - 6) & _exclude(other, y, right, 7.0, 6.0)
    raw, count = _median(q, ok)
    code = raw - cam["d_cx"]
    good = (count >= 5) & (ok[:4].sum(0) >= 2) & (ok[4:].sum(0) >= 2) & (code > 2.0)
    rays = panels.rays(np.column_stack((x[good], y[good])), cam)
    p, _ = _floor(rays, code[good])
    # Keep only a sparse independent sample of the support for prediction checks.
    ids = np.flatnonzero(np.abs(rays @ p - code[good]) < 0.24)
    need(len(ids) >= 120, "missing_floor_cells")
    use = ids[:: max(1, (len(ids) + 511) // 512)]
    return p, rays[use], code[good][use]


def _roof(frames, cam, model):
    seed = hd.geometry(model, cam)
    vertices = np.asarray(seed["corners"])
    axes, _ = lines.basis(vertices)
    need(axes[0, 1] < -0.45 and lines.facing(vertices, cam)[1, 0], "top_not_visible")
    left, right = (np.asarray(seed[k]) for k in ("left", "right"))
    scope, _ = window_support(seed, cam)
    tile = next((t for t in scope.faces if t.axis == 0), None)
    need(tile is not None, "no_top_window")
    x, y = tile.x, tile.y
    q, ok = _codes(frames, x, y)
    # Check the actual right partner at every valid exposure, not just the
    # position suggested by the original pose or the fitted roof.
    quad = right[[1, 3, 7, 5]]
    other = x - np.rint(q / 64.0)
    ok &= within(quad, other, y, 6.0, 5.0)
    ok &= (q / 64.0 > cam["d_cx"]) & (other >= 6) & (other < cam["width"] - 6)
    raw, n = _median(q, ok)
    good = (n >= 5) & (ok[:4].sum(0) >= 2) & (ok[4:].sum(0) >= 2)
    need(good.sum() >= max(12, len(x) * 0.08), "top_unsupported")
    cells = tile.cells[good]
    mask = np.bincount(cells, minlength=16).reshape(4, 4) > 0
    need(mask.sum() >= 4 and min(mask.any(0).sum(), mask.any(1).sum()) >= 2, "top_patch")
    rays = panels.rays(np.column_stack((x[good], y[good])), cam)
    codes = np.vstack((raw[good], *(_median(q[k : k + 4], ok[k : k + 4])[0][good] for k in (0, 4))))
    return (left, right), cells, rays, codes - cam["d_cx"]


@dataclass(frozen=True, repr=False)
class Observation:
    cam: dict
    fingerprints: frozenset
    g: np.ndarray
    support: np.ndarray
    ground_codes: np.ndarray
    cells: np.ndarray
    rays: np.ndarray
    top_codes: np.ndarray

    def ceiling(self, p):
        """Ground d-b=p.r, top d-b=h/(h-H)*p.r. Equal weight per cell."""
        h = self.cam["fx"] * self.cam["baseline_mm"] / np.linalg.norm(p)
        floor = self.rays @ p
        need(np.isfinite(h) and h > 0.0 and np.min(floor) > 0.0 and self.top_codes.min() > 0.0, "horizon")
        heights = h * (1.0 - floor / self.top_codes)
        per_cell = np.array(
            [np.median(heights[:, self.cells == k], axis=1) for k in np.unique(self.cells)]
        )
        top, front, back = np.median(per_cell, axis=0)
        need(0.0 < min(top, front, back) <= max(top, front, back) < h, "incompatible_height")
        need(max(abs(front - top), abs(back - top)) <= 0.03 * top, "unstable_top")
        return float(top)

    def confirm(self, p, height):
        """Use previously chosen positions. Neither discard large residuals nor refit."""
        h = self.cam["fx"] * self.cam["baseline_mm"] / np.linalg.norm(p)
        need(0.0 < height < h, "incompatible_height")
        ground = np.abs(self.support @ p - self.ground_codes)
        need(np.median(ground) < 0.24, "ground_disagreement")
        prediction = (self.rays @ p) * (h / (h - height))
        for field in self.top_codes:
            error = np.abs(field - prediction)
            hit = error <= 0.75
            occupied = np.bincount(self.cells[hit], minlength=16).reshape(4, 4) > 0
            need(
                np.median(error) < 0.5
                and hit.sum() > len(error) * 0.5
                and hit.sum() >= 12
                and occupied.sum() >= 4
                and min(occupied.any(0).sum(), occupied.any(1).sum()) >= 2,
                "top_disagreement",
            )


def observe(frames, cam, model):
    """Input must come from a registered, static, already checked exposure sequence."""
    cam = hd.camera(cam)
    need(
        len(frames) == 8
        and all(
            type(f) is np.ndarray
            and f.shape == (cam["height"], cam["width"])
            and f.dtype == wire.DTYPE
            and f.flags.c_contiguous
            and not f.flags.writeable
            for f in frames
        ),
        "immutable_still",
    )
    need(model is not None and "dims" in model, "no_box")
    (left, right), cells, rays, code = _roof(frames, cam, model)
    keys = frozenset(sha256(f[k].tobytes()).digest() for f in frames for k in ("raw_left", "raw_right"))
    need(len(keys) == 16, "repeated_eye")
    p, support, ground = _ground(frames, cam, left, right)
    return Observation(cam, keys, p, support, ground, cells, rays, code)


def single(view):
    height = view.ceiling(view.g)
    view.confirm(view.g, height)
    return height


def shared(views):
    """Require three independently observed tops on a fixed rig.

    For each missing stop, use only the other two ground fits and their
    own roof cells. Reject incomplete rotations and all inconsistent folds.
    """
    need(len(views) == 3 and all(isinstance(v, Observation) for v in views), "incomplete_tops")
    need(
        len(set().union(*(v.fingerprints for v in views))) == 48
        and all(v.cam == views[0].cam for v in views),
        "repeated_or_changed_camera",
    )
    for i, held in enumerate(views):
        pair = [v for j, v in enumerate(views) if i != j]
        p = np.mean([v.g for v in pair], axis=0)
        estimate = float(np.mean([v.ceiling(p) for v in pair]))
        held.confirm(p, estimate)
        need(abs(single(held) - estimate) <= 0.03 * estimate, "cross_view_height")
    p = np.median([v.g for v in views], axis=0)
    result = float(np.median([v.ceiling(p) for v in views]))
    for v in views:
        v.confirm(p, result)
    return result


def replace_height(base, cam, height):
    """Controlled perturbation: same bottom vertices and axes, no rescaled range."""
    need(np.isfinite(height) and height > 0.0, "height_required")
    original = np.asarray(base["corners"])
    axes, _ = lines.basis(original)
    updated = original.copy()
    updated[1::2] = updated[::2] + height * axes[0]
    model = hd.geometry(dict(corners=updated), cam)
    need(np.array_equal(lines.facing(original, cam), lines.facing(updated, cam)), "changed_visibility")
    return dict(model, method=base.get("method", "walls"))


def inspect(frames, cam, base):
    try:
        obs = observe(frames, cam, base)
        height = single(obs)
        replace_height(base, obs.cam, height)
        return obs, dict(height=height, reason="ok")
    except measure.NUMERIC as exc:
        return None, dict(height=None, reason=str(exc)[:72])
