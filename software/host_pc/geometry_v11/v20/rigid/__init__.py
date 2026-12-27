"""Joint calibrated resection of THREE measured cuboids (off display path).

All observations come from the current ticket, on an explicitly confirmed
single parcel, fixed rig, fixed pivot. No angle, distance or box-size input.
Return a historical estimate only. This module never accumulates frames.
"""

from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from udp_contest_v9 import reliable
from ... import measure
from ...joint import lines, current
from ...panels import need
from ...quality import repeat_projection, solid_evidence
from .. import association, hd_probe, wire
from ..recover import band

EPS = np.diag([0.02] * 6 + [1.0e-5] * 3)
BITS = lines.COEFFICIENTS - 0.5


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    need(np.min(n) > 1.0e-6, "degenerate_basis")
    return x / n


@dataclass(frozen=True)
class Layout:
    """The three poses share metric dimensions and a single camera-space centre."""

    vertical: np.ndarray
    x: np.ndarray
    y: np.ndarray
    along: np.ndarray

    @classmethod
    def from_boxes(cls, boxes, cam, *, confirmed, fixed):
        need(confirmed is True and fixed is True and len(boxes) == 3, "confirmed_pivot_required")
        first = association.association(boxes, cam, fixed=True)
        bases, lens = map(
            np.stack, zip(*(lines.basis(np.asarray(b["corners"])) for b in boxes), strict=True)
        )
        up = unit(bases[:, 0].mean(0))
        x = unit(bases[:, 1] - np.outer(bases[:, 1] @ up, up))
        y = np.cross(up, x)
        y *= np.sign(np.sum(y * bases[:, 2], axis=-1, keepdims=True))
        obj = cls(up, x, y, lens[:, 1] >= lens[:, 2])
        center = np.mean([b["xyz"] for b in boxes], axis=0)
        params = np.r_[first["dims"], center, np.zeros(3)]
        return obj, params

    def vertices(self, p):
        size = p[:3]
        need(np.isfinite(p).all() and min(size) > 0 and size[0] >= size[1], "axis_inversion")
        a = np.cos(p[6:, None])
        b = np.sin(p[6:, None])
        long = np.where(self.along, size[0], size[1])
        cross = np.where(self.along, size[1], size[0])
        v = np.broadcast_to(self.vertical * size[2], (3, 3))
        u = (a * self.x + b * self.y) * long[:, None]
        w = (a * self.y - b * self.x) * cross[:, None]
        points = p[3:6] + BITS @ np.stack((v, u, w), axis=1)
        need((points[..., 2] > 0.0).all(), "behind_lens")
        return points


def image(f):
    need(
        type(f) is np.ndarray
        and f.shape == hd_probe.HD
        and f.dtype == wire.DTYPE
        and f.flags.c_contiguous
        and not f.flags.writeable,
        "expected_hd",
    )
    eyes = (f["left"], f["right"])
    q = f["disp_q"]
    mask = reliable(q, f["conf"])
    return eyes, q, mask


@dataclass(frozen=True)
class Feature:
    """Small linearization records. No full RGB or depth plane retained."""

    edges: object
    bands: object
    skin: object
    strength: np.ndarray
    scale: np.ndarray

    @classmethod
    def observe(cls, box, cam, frame):
        eyes, q, mask = image(frame)
        old = np.asarray(box["corners"])
        hd_probe.geometry(box, cam)
        edge = lines.extract(eyes, old, cam, radius=3.0)
        extra = None
        if not np.any(edge.edges[:, 0] & edge.edges[:, 1] & 1):
            try:
                extra = band.extract(eyes, old, cam)
            except measure.NUMERIC:
                pass
        # Observations with no separately visible roof retain only the
        # directions they measured. Other views may supply the height.
        skin = current.Patches(SimpleNamespace(cam=cam), old, q, mask, box["method"])
        sigma = np.tile(edge.spread, 2)
        if extra is not None:
            n = len(extra.edges)
            sigma = np.r_[sigma, np.full(2 * n, 0.85 * np.sqrt(max(1.0, n / 12.0)))]
        weight = np.zeros(len(skin.reference))
        e = skin.seed - skin.reference
        for k, ids in zip(skin.supported, skin.by_face, strict=True):
            g = e[ids]
            err = max(0.1, 1.4826 * np.median(abs(g - np.median(g))))
            # A dense facet should not overrule entire independent edges.
            weight[ids] = min(0.20, 16.0 / len(ids)) / err**2
        return cls(
            edge,
            extra,
            skin,
            np.r_[1.0 / sigma**2, weight],
            np.r_[np.full(len(sigma), 0.75), np.full(len(weight), 0.20)],
        )

    def errors(self, vertices, cam):
        uv = lines.projection(vertices, cam)
        edge = self.edges.distance(uv).ravel()
        if self.bands is not None:
            edge = np.r_[edge, self.bands.distance(uv).ravel()]
        return np.r_[edge, self.skin.predict(vertices) - self.skin.reference]


def system(layout, observations, cam):
    need(len(observations) == 3, "three_required")
    weights = np.concatenate([obs.strength for obs in observations])
    soft = np.concatenate([obs.scale for obs in observations])

    def residual(p):
        return np.concatenate(
            [obs.errors(v, cam) for obs, v in zip(observations, layout.vertices(p), strict=True)]
        )

    def value(p):
        r = residual(p)
        return float(np.sum(weights * soft**2 * (np.hypot(1.0, r / soft) - 1)))

    return residual, weights, soft, value


def solve(layout, visits, cam, start):
    """IRLS on L/W/H, centre XYZ and three independent turn angles."""
    residual, weights, soft, value = system(layout, visits, cam)
    p = start.copy()
    before = value(p)
    iterations = 0
    for _ in range(8):
        r = residual(p)
        jac = np.stack(
            [(residual(p + d) - residual(p - d)) / (2 * d[i]) for i, d in enumerate(EPS)], axis=-1
        )
        root = np.sqrt(weights / np.hypot(1.0, r / soft))
        matrix = root[:, None] * jac
        d = np.linalg.norm(matrix, axis=0)
        need((d > 1.0e-8).all(), "unmeasured_direction")
        dx, _, rank, s = np.linalg.lstsq(matrix / d, -root * r, rcond=None)
        need(rank == 9 and s[-1] / s[0] > 1.0e-5, "degenerate_turn")
        step = dx / d
        current_loss = value(p)
        proposals = [p + factor * step for factor in (1.0, 0.5, 0.25, 0.125)]
        choice = min(proposals, key=value)
        if value(choice) >= current_loss:
            break
        iterations += 1
        p = choice
        if np.linalg.norm(step[:6]) < 1.0e-4:
            break
    need(value(p) < before and iterations > 0, "no_information")
    return p, dict(iterations=iterations, before=before, after=value(p))


def check_views(boxes, layout, cam, x, validation):
    """Every endpoint must still support its pose after the joint change."""
    answer = []
    projections = repeat_projection.check([b["corners"] for b in boxes], x[:3], cam)
    need(projections["compatible"], "shape_shift")
    for b, points, frame in zip(boxes, layout.vertices(x), validation, strict=True):
        current_box = dict(
            hd_probe.geometry(dict(corners=points, dims=x[:3]), cam), method=b["method"]
        )
        old = np.asarray(b["corners"])
        need(np.array_equal(lines.facing(old, cam), lines.facing(points, cam)), "new_face")
        delta = lines.projection(points, cam) - lines.projection(old, cam)
        largest = float(np.linalg.norm(delta, axis=-1).max())
        need(largest <= repeat_projection.MAX_MOVE_PX, "changed_pivot")
        eyes, q, trusted = image(frame)
        hit = hd_probe.prepare_q6(cam, current_box)(q, trusted)
        need(hit["ok"], hit["reason"])
        solid_evidence.outside(current_box, cam, (q, trusted))
        answer.append(dict(shift_px=largest, supported=hit["supported"]))
    return answer


def refine(boxes, cam, training, validation, *, confirmed, fixed):
    """Each entry is a separate exposure of one of three qualified poses.

    Training and validation are a split of the additional resection term.
    Original fits use all eight exposures. No generalization claim follows.
    """
    from zlib import crc32

    cam = hd_probe.camera(cam, require_hd=True)
    setup, p = Layout.from_boxes(boxes, cam, confirmed=confirmed, fixed=fixed)
    need(len(training) == len(validation) == 3, "missing_views")
    for frame in (*training, *validation):
        image(frame)
    for eye in ("raw_left", "raw_right"):
        need(
            len({crc32(np.ascontiguousarray(f[eye])) for f in (*training, *validation)}) == 6,
            "repeated_exposure",
        )
    terms = [Feature.observe(b, cam, f) for b, f in zip(boxes, training, strict=True)]
    tests = [Feature.observe(b, cam, f) for b, f in zip(boxes, validation, strict=True)]
    x, audit = solve(setup, terms, cam, p)
    _, _, _, cost = system(setup, tests, cam)
    audit.update(holdout_before=cost(p), holdout_after=cost(x))
    need(cost(x) < cost(p), "unconfirmed_step")
    proof = check_views(boxes, setup, cam, x, validation)
    return dict(
        dims=x[:3].tolist(),
        volume_cm3=float(np.prod(x[:3]) * 0.001),
        support=proof,
        compatible=True,
        diagnostic_only=True,
        accuracy_verified=False,
        fixed=True,
        audit=audit,
        yaw_changes_deg=np.rad2deg(x[6:]).tolist(),
        measured_corners_mm=setup.vertices(x).tolist(),
    )
