"""Rigid box in one scene. Its centre may translate in the ground plane.

This is a separate measurement contract: three positions, three orientation
angles and only one L/W/H. No camera motion, flipping or changing cartons.
All new estimates remain diagnostic. No previous centre or truth required.
"""

from dataclasses import dataclass
from itertools import combinations
import numpy as np
import cv2
from ...joint import lines
from ...panels import need
from ... import measure
from .. import continuity, upright, rigid, faceprint as fp, hd_probe as hd, turnset
from ..faceprint import ties

# Two orthonormal contrasts span zero-mean three-stop translations.
C = np.array([[1.0, 1.0], [-1.0, 1.0], [0.0, -2.0]]) / np.sqrt([2.0, 6.0])


@dataclass(frozen=True)
class Ground:
    layout: rigid.Layout
    plane: np.ndarray
    offset: float

    @classmethod
    def start(cls, boxes, cam):
        need(len(boxes) == 3, "three_views")
        bases, lens = map(
            np.stack, zip(*(lines.basis(np.asarray(b["corners"])) for b in boxes), strict=True)
        )
        n = bases[:, 0]
        verts = np.asarray([b["xyz"] for b in boxes])
        up = rigid.unit(n.mean(0))
        need(np.linalg.norm(np.ptp(n, axis=0)) < np.sin(np.radians(2.0)), "different_vertical")
        height = lens[:, 0] * 0.5 - (verts * n).sum(1)
        need(np.ptp(height) <= max(6.0, np.median(height) * 0.03), "different_floor")
        right = rigid.unit(np.array([1.0, 0.0, 0.0]) - up * up[0])
        T = np.stack([right, np.cross(up, right)])
        x = rigid.unit(bases[:, 1] - (bases[:, 1] @ up)[:, None] * up)
        y = np.cross(up, x)
        y *= np.sign(np.sum(y * bases[:, 2], axis=1, keepdims=True))
        la = rigid.Layout(up, x, y, lens[:, 1] >= lens[:, 2])

        strength = abs((ties.axes(ties.normaliser(la), np.zeros(9)) * rigid.unit(verts)).sum(-1))
        dims = np.asarray([b["dims"] for b in boxes])
        seed = np.r_[
            dims[strength[1].argmax(), 0], dims[strength[0].argmax(), 1], np.median(dims[:, 2])
        ]
        need(seed[0] > seed[1] * (1.0 + fp.multiview.MAX_SPREAD), "ambiguous_axis")
        yaw = np.degrees(np.arctan2(*strength))
        need(min(np.diff(np.sort(yaw))) >= fp.multiview.MIN_SEPARATION, "repeat_bearing")
        delta = C.T @ verts @ T.T
        # Distinct carriers need not have the same angle or centre. Limit
        # movement to one footprint, enough for a hand rotation at this station.
        need(np.linalg.norm(np.ptp(verts, axis=0)) < np.linalg.norm(seed[:2]), "too_far_apart")
        return (
            cls(la, T, float(np.median(height))),
            np.r_[seed, verts.mean(0), np.zeros(3), delta.ravel()],
        )

    def shifts(self, p):
        return C @ p[9:].reshape(2, 2) @ self.plane

    def vertices(self, p):
        return self.layout.vertices(p[:9]) + self.shifts(p)[:, None, :]

    def local(self, p):
        first = np.tile(p[:9], (3, 1))
        first[:, 3:6] += self.shifts(p)
        return first

    def residuals(self, obs, cam):
        raw, w, c, _ = rigid.system(self, obs, cam)
        # Ground distance is estimated by several views, with a shared
        # calibration floor. It contributes once, independently of sample count.
        sigma = max(0.85, self.offset * 0.004)

        def all_terms(p):
            contact = (p[3:6] @ self.layout.vertical + self.offset - 0.5 * p[2]) / sigma
            return np.r_[raw(p), contact]

        return all_terms, np.r_[w, 1.0], np.r_[c, 0.4], None


@dataclass(frozen=True)
class Network:
    floor: Ground
    planes: list
    pairs: list

    def trace(self):
        return [
            (
                self.planes[t.source].axis,
                self.planes[t.source].eye,
                self.planes[t.source].view,
                self.planes[t.dest].view,
                len(t.p),
            )
            for t in self.pairs
        ]

    def errors(self, p):
        L = self.floor
        angles = ties.axes(ties.normaliser(L.layout), p[:9])
        local = L.local(p)
        matrix = np.stack(
            [ties.frame(z, local[z.view], angles, L.layout.vertical) for z in self.planes]
        )
        inv = np.linalg.inv(matrix)
        return np.concatenate([pair.errors(matrix, inv) for pair in self.pairs])


def collect(floor, p, cam, eyes):
    la = floor.layout
    unit = ties.axes(ties.normaliser(la), p[:9])
    local = floor.local(p)
    planes = []
    physical = []
    patches = []
    for j in range(3):
        for z in ties.heads(local[j], cam, unit):
            if z.view != j:
                continue
            M = ties.frame(z, local[j], unit, la.vertical)
            # Same metric pixel pitch for every observation of a given face.
            dims, r = ties.chart(p[:9], z.axis, cam)
            map_ = M @ r
            pix = cv2.warpPerspective(
                eyes[j][z.eye], map_, dims, flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
            )
            planes.append(z)
            physical.append(map_)
            patches.append((pix, z.slope))
    results = []
    for a, b in combinations(range(len(planes)), 2):
        p1, p2 = planes[a], planes[b]
        if p1.view == p2.view or (p1.axis, p1.eye, p1.side) != (p2.axis, p2.eye, p2.side):
            continue
        xy = ties.correspond(*ties.aligned(patches[a], patches[b]))
        if xy is None:
            continue
        pair = [
            ties.homogeneous(ties.xy_from(ties.homogeneous(x), physical[i]))
            for x, i in zip(xy, [a, b], strict=True)
        ]
        results.append(ties.Transfer(a, b, *pair))
    return Network(floor, planes, results)


def joint(shots, c, boxes, tr):
    floor, p = Ground.start(boxes, c)
    visits = [rigid.Feature.observe(b, c, f[3]) for b, f in zip(boxes, shots, strict=True)]
    terms = floor.residuals(visits, c)
    eyes = fp.average([a[:4] for a in shots])
    for _ in range(2):
        network = collect(floor, p, c, eyes)
        tr.setdefault("associations", []).append(network.trace())
        p = fp.fit(p, network, terms)
    need(np.max(abs(p[6:9])) < np.deg2rad(fp.multiview.MIN_SEPARATION * 0.5), "turn_outside_basin")
    check = collect(floor, p, c, fp.average([s[4:8] for s in shots]))
    tr["print_check"] = fp.confirm(check, p)
    output = []
    tr["shift_px"] = []
    tr["windows"] = []
    tr["tangent_mm"] = (floor.shifts(p) @ floor.plane.T).tolist()
    for b, v, s in zip(boxes, floor.vertices(p), shots, strict=True):
        value = dict(hd.geometry(dict(corners=v, dims=p[:3]), c), method="walls")
        prev = np.asarray(b["corners"])
        need(np.array_equal(lines.facing(prev, c), lines.facing(v, c)), "changed_face")
        move = np.linalg.norm(lines.projection(v, c) - lines.projection(prev, c), axis=-1).max()
        tr["shift_px"].append(float(move))
        need(move <= fp.LIMIT, "projection_disagrees")
        tr["windows"].append(upright.verify(value, c, s))
        output.append(value)
    return output


def estimate(shots, cam, *, confirmed, same_support):
    """Return diagnostic shapes per pose. Never infer identity from similar boxes."""
    need(confirmed is True and same_support is True, "witness_required")
    cam = hd.camera(cam, require_hd=True)
    turnset.bind(shots, [{} for _ in shots], cam)
    tr = {}
    out = dict(
        accepted=False,
        diagnostic_only=True,
        identity_verified=False,
        accuracy_verified=False,
        repeat_only=True,
        legacy_ok=False,
        detail=tr,
        shared_center=False,
    )
    try:
        seeds = [upright.acquire(v, cam) for v in shots]
        out["seeds"] = seeds
        boxes = [it["model"] for it in seeds]
        need(all(boxes), "missing_view")
        values = joint(shots, cam, boxes, tr)
        old = all(s["window"]["legacy_ok"] for s in seeds) and all(
            row["legacy_ok"] for row in tr["windows"]
        )
        out.update(accepted=True, views=values, reason="ok", legacy_ok=old)
    except measure.NUMERIC as ex:
        out["reason"] = str(ex)[:96] or "rejected"
    # The fixed-pivot negative control is retained to expose disagreements.
    # It cannot be treated as a positive identity statement for moving views.
    out["continuity"] = continuity.inspect(
        out, cam, eyes=fp.average([v[4:8] for v in shots]) if out["accepted"] else None
    )
    return out
