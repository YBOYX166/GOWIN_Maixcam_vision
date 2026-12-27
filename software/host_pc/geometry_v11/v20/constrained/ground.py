"""Exact shared-ground resection, with arbitrary in-plane translations.

p = (L, W, H, camera height, u_1, v_1, yaw_1, ..., u_N, v_N, yaw_N).
The ground, material dimensions and normal are shared, the centres are not.
"""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import least_squares

from ...joint import lines
from ...panels import need
from ... import measure
from .. import rigid, translation, faceprint, hd_probe as hd
from ..faceprint import ties


@dataclass(frozen=True, repr=False)
class Ground:
    layout: rigid.Layout
    tangent: np.ndarray
    above: float
    start: np.ndarray

    @classmethod
    def make(cls, visits):
        need(len(visits) in (2, 3), "requires_two_or_three")
        need(all(k.initial is not None for k in visits), "no_geometric_anchor")
        need(all(k.constraints or k.contour is not None for k in visits), "empty_observations")
        need(sum(bool(k.constraints) for k in visits) >= 2, "independent_depth_required")
        seeds = [k.initial for k in visits]
        axes, sizes = map(np.stack, zip(
            *(lines.basis(np.asarray(b["corners"])) for b in seeds), strict=True))
        centers = np.asarray([b["xyz"] for b in seeds])
        normals = axes[:, 0]
        up = rigid.unit(normals.mean(0))
        need(np.linalg.norm(np.ptp(normals, axis=0)) < np.sin(np.radians(2.)), "different_vertical")
        heights = sizes[:, 0]*.5 - (centers*normals).sum(1)
        above = float(np.median(heights))
        need(above > 0. and np.ptp(heights) <= max(6., above*.03), "different_floor")
        horizontal = rigid.unit(np.eye(3)[0] - up*up[0])
        tangent = np.stack((horizontal, np.cross(up, horizontal)))
        x = rigid.unit(axes[:, 1] - (axes[:, 1] @ up)[:, None]*up)
        y = np.cross(up, x)
        y *= np.sign((y * axes[:, 2]).sum(1, keepdims=True))
        layout = rigid.Layout(up, x, y, sizes[:, 1] >= sizes[:, 2])
        orientation = ties.axes(ties.normaliser(layout), np.zeros(6+len(visits)))
        scores = np.abs((orientation * rigid.unit(centers)).sum(-1))
        azimuth = np.degrees(np.arctan2(*scores))
        need(np.diff(np.sort(azimuth)).min() >= faceprint.multiview.MIN_SEPARATION,
             "repeat_bearing")
        dims = np.asarray([s["dims"] for s in seeds])
        # Only the initial state uses these spans, never a size residual.
        start = np.r_[dims[scores[1].argmax(), 0], dims[scores[0].argmax(), 1],
                      np.median(dims[:, 2]), above]
        need(start[0] > start[1]*(1.+faceprint.multiview.MAX_SPREAD), "ambiguous_axis")
        need(np.linalg.norm(np.ptp(centers, axis=0)) < np.linalg.norm(start[:2]), "too_far_apart")
        poses = np.column_stack((centers @ tangent.T, np.zeros(len(visits))))
        return cls(layout, tangent, above, np.r_[start, poses.ravel()])

    def centers(self, p):
        poses = p[4:].reshape(-1, 3)
        return poses[:, :2] @ self.tangent + self.layout.vertical * (.5*p[2]-p[3])

    def vertices(self, p):
        need(np.isfinite(p).all() and p[:4].min() > 0. and p[0] >= p[1], "axis_inversion")
        la = self.layout
        a = np.cos(p[6::3, None])
        b = np.sin(p[6::3, None])
        u = (la.x*a+la.y*b)*np.where(la.along, p[0], p[1])[:, None]
        v = (la.y*a-la.x*b)*np.where(la.along, p[1], p[0])[:, None]
        h = np.broadcast_to(p[2]*la.vertical, u.shape)
        pts = self.centers(p)[:, None] + rigid.BITS @ np.stack([h, u, v], axis=1)
        need((pts[..., 2] > 0.).all(), "behind_sensor")
        return pts

    def print_state(self, p):
        # Change coordinates only. The existing measured print-transfer
        # residuals parameterise translation by two zero-mean contrasts.
        centers = self.centers(p)
        need(len(centers) == 3, "three_print_views_required")
        shifts = translation.C.T @ centers @ self.tangent.T
        return np.r_[p[:3], centers.mean(0), p[6::3], shifts.ravel()]

    def print_net(self, p, cam, eyes):
        state = self.print_state(p)
        plane = translation.Ground(self.layout, self.tangent, self.above)
        need(np.allclose(plane.vertices(state), self.vertices(p), atol=1.e-6, rtol=0.),
             "translation_conversion")
        return translation.collect(plane, state, cam, eyes)


def fit(layout, visits, cam, start, network=None):
    fb = cam["fx"]*cam["baseline_mm"]
    floor_sigma = max(.85, .004*layout.above)
    if network is not None:
        faceprint.informative(network)
        mass = np.concatenate([np.full(4*len(t.p), np.sqrt(min(1., 20./len(t.p))))
                               for t in network.pairs])

    def residual(p):
        vertices = layout.vertices(p)
        parts = [np.array([(p[3]-layout.above)/floor_sigma])]
        parts.extend(o.discrepancy(v, fb) for o, v in zip(visits, vertices, strict=True))
        if network is not None:
            e = network.errors(layout.print_state(p))
            parts.append(mass * e * np.sqrt(2./(1.+np.hypot(1., e/.35))))
        return np.concatenate(parts)

    result = least_squares(residual, start, x_scale="jac", max_nfev=32, ftol=1.e-7)
    need(result.success and np.isfinite(result.x).all(), "non_convergent")
    mag = np.linalg.norm(result.jac, axis=0)
    need(min(mag) > 1.e-9, "missing_observable_axis")
    cond = np.linalg.cond(result.jac/mag)
    need(cond < 1.e4, "ill_conditioned")
    # Diagnostic sensitivity only. No probabilistic accuracy claim.
    covariance = np.linalg.inv(result.jac.T @ result.jac)
    trace = dict(evaluations=result.nfev, conditional_axis_mm=np.sqrt(np.diag(covariance)[:3]),
                 condition=cond, cost=result.cost)
    return result.x, trace


def describe(layout, p, visits, cam):
    out = []
    shifts = []
    flips = []
    for visit, vertices in zip(visits, layout.vertices(p), strict=True):
        old = np.asarray(visit.initial["corners"])
        out.append(dict(hd.geometry(dict(corners=vertices, dims=p[:3]), cam), method="walls"))
        shifts.append(float(np.linalg.norm(lines.projection(old, cam) -
                                          lines.projection(vertices, cam), axis=-1).max()))
        flips.append(not np.array_equal(lines.facing(old, cam), lines.facing(vertices, cam)))
    yaw = float(abs(p[6::3]).max())
    issue = ("changed_face" if any(flips) else
             "projection_disagrees" if max(shifts) > faceprint.LIMIT else
             "turn_outside_basin" if yaw >= np.deg2rad(faceprint.multiview.MIN_SEPARATION/2)
             else "ok")
    return dict(candidates=out, stability=issue, displacement_px=shifts,
                yaw_adjustment_deg=np.degrees(p[6::3]))


def solve(visits, cam, *, prints):
    """Two-view controls deliberately never borrow the missing view."""
    result = {}
    try:
        layout = Ground.make(visits)
        p, trace = fit(layout, visits, cam, layout.start)
        result["shape"] = dict(reason="ok", trace=[trace], **describe(layout, p, visits, cam))
    except measure.NUMERIC as ex:
        result["shape"] = dict(reason=str(ex)[:96], candidates=[])
        if prints:
            result["linked"] = dict(reason="missing_shape", candidates=[])
        return result
    if not prints:
        return result
    # The second half is held apart only for printed correspondences.
    # The initial silhouette and Q6 use eight exposures, the LIVE check none.
    train, check = ([getattr(v, k) for v in visits] for k in ("train", "check"))
    steps, contacts = [], []
    try:
        for _ in range(2):
            net = layout.print_net(p, cam, train)
            contacts.append(net.trace())
            p, trace = fit(layout, visits, cam, p, net)
            steps.append(trace)
        result["linked"] = dict(reason="ok", associations=contacts, trace=steps,
                                **describe(layout, p, visits, cam))
    except measure.NUMERIC as ex:
        result["linked"] = dict(reason=str(ex)[:96], associations=contacts, candidates=[])
        return result
    try:
        check_net = layout.print_net(p, cam, check)
        result["linked"]["print_check"] = faceprint.confirm(check_net, layout.print_state(p))
        result["linked"]["transfer"] = "ok"
    except measure.NUMERIC as ex:
        result["linked"]["transfer"] = str(ex)[:96]
    return result
