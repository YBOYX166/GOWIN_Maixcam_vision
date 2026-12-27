"""Exact common-side bundle with multi-eye photometric constraints.

The observation at a given time supplies a six-dimensional rigid motion.
The three side lengths are one common vector in millimetres. No feature
position, known dimension, inter-pose translation, or angle is injected.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from ... import measure
from ...joint import lines
from ...optics.projective import Pose
from ...panels import need
from . import photometry as photo
from . import tangent
from .faces import Local

# Geometric control, multiview appearance only, and the same including
# absolute stereo appearance. The single-view arm is a separate ablation.
ARMS = ("rigid", "cross", "joint", "anchored")


@dataclass(frozen=True, repr=False)
class Problem(Local):
    visits: tuple
    order: tuple
    links: tuple
    nets: tuple
    factors: tuple

    @classmethod
    def build(cls, visits, group):
        ids, order, links = group
        views = tuple(visits[i] for i in ids)
        need(2 <= len(views) <= 12 and len(set(ids)) == len(ids), "one_visit_reused")
        need(len({id(v) for v in views}) == len(views) and
             all(v.pose.cam == views[0].pose.cam for v in views), "repeated_visit_or_rig")
        origins = [k for v in views for k in v.exposures]
        need(len(origins) == len(set(origins)), "overlapping_raw_exposure")
        local = tuple((ids.index(k.i), ids.index(k.j), m) for k in links for m in k.patches)
        need({(a,b) for a,b,_ in local} == {(i,j) for i in range(len(ids))
                                              for j in range(i+1,len(ids))}, "missing_direct_print")
        sizes = np.array([v.pose.side[o] for v, o in zip(views, order, strict=True)])
        need(np.ptp(np.log(sizes), axis=0).max() < np.log(1.18), "rigid_disagreement")
        # A repeat on the same optical rays cannot provide a new view.
        # Compare vectors in the oriented object chart of each direct link.
        changed = False
        for edge in links:
            a, b = visits[edge.i].pose, visits[edge.j].pose
            translation = np.array([a.cam["baseline_mm"]*.5,0.,0.])
            norm_a = np.linalg.norm(a.center-translation)
            norm_b = np.linalg.norm(b.center-translation)
            axis_a = a.axes @ ((a.center-translation)/norm_a)
            signs = 1.-2.*((np.array([1,2,4]) & edge.mapping[0])!=0)
            axis_b = (b.axes @ ((b.center-translation)/norm_b) * signs)[list(edge.order)]
            changed |= (axis_a @ axis_b < np.cos(np.radians(8.)) or
                        max(norm_a,norm_b) > 1.15*min(norm_a,norm_b))
        need(changed, "repeated_optical_pose")
        networks = (photo.build(views, local, blur=1.45), photo.build(views, local),
                    photo.build(views, local, held=True))
        return cls(views, order, local, networks, tuple(tangent.factor(v) for v in views))

    def active(self, method):
        need(method in ARMS, "unknown_estimator")
        if method == "rigid":
            return
        for net in self.nets[1:]:
            for i in range(len(self.visits)):
                edges = [(net.sensors[e.a], net.sensors[e.b]) for e in net.channels]
                eyes = {a.eye for a,b in edges if a.frame != b.frame and i in (a.frame,b.frame)}
                need(eyes == {0,1}, "insufficient_texture_coverage")
                if method in ("joint", "anchored"):
                    need(any(a.frame == b.frame == i for a,b in edges), "insufficient_epipolar_tiles")

    def seed(self):
        sizes = np.array([v.pose.side[o] for v,o in zip(self.visits,self.order,strict=True)])
        spans = np.median(sizes, axis=0)
        poses = []
        for visit, order in zip(self.visits, self.order, strict=True):
            p = visit.pose
            side = spans[np.argsort(order)]
            seen = lines.facing(p.points(),p.cam).astype(float)
            # Preserve the visible planes' intercepts, not a hidden corner.
            center = p.center + (.5*(side-p.side)*(seen[0]-seen[1])) @ p.axes
            poses.append(Pose(center,p.axes,side,p.cam))
        return tuple(poses)


def step(poses, order, delta):
    sizes = poses[0].side[order[0]] + delta[-3:]
    need(sizes.min() > 1., "collapsed_box")
    result = []
    for p, rule, dx in zip(poses, order, delta[:-3].reshape(-1,6), strict=True):
        turn = cv2.Rodrigues(dx[3:])[0]
        unit = p.displacement()
        factor = 1./(1. + dx[2]*unit / p.cam["baseline_mm"])
        need(.75 < factor < 1.34 and np.linalg.norm(dx[3:]) < .15, "outside_local_geometry")
        center = (p.center + np.r_[dx[:2], 0.]*unit)*factor
        result.append(Pose(center, p.axes @ turn.T, sizes[np.argsort(rule)], p.cam))
    return tuple(result)


def _block(i, n):
    return np.r_[6*i:6*i+6, 6*n:6*n+3]


def derivative(problem, poses, method, level):
    n = len(poses)
    h = np.zeros((6*n+3,)*2)
    b = np.zeros(len(h))
    cost = 0.
    lift = []
    for i,(p,v,o) in enumerate(zip(poses,problem.visits,problem.order,strict=True)):
        ids = _block(i, n)
        lift.append(photo.lifting(p, o))
        if method == "anchored":
            a, g, c = tangent.linearize(v, problem.factors[i], p, o)
            h[np.ix_(ids,ids)] += a
            b[ids] += g
            cost += c
            continue
        e, jac, w, soft = v.packet.linearize(p, (1.,1.,1.))
        jac = jac @ lift[-1]
        radius = np.hypot(1., e/soft)
        g = jac.T * (w*w/radius)
        h[np.ix_(ids, ids)] += g @ jac
        b[ids] += g @ e
        cost += np.sum((w*soft)**2 * (radius-1.))
    if method != "rigid":
        terms = problem.nets[level].energy(poses, lift, stereo=method in ("joint","anchored"))
        for i, j, e, a, other, precision, loss in terms:
            ids = _block(i, n)
            if i == j:
                jac = a-other
            else:
                ids = np.r_[ids[:6],6*j:6*j+6,ids[-3:]]
                jac = np.column_stack((a[:,:6], -other[:,:6], a[:,6:]-other[:,6:]))
            g = jac.T * precision
            h[np.ix_(ids, ids)] += g @ jac
            b[ids] += g @ e
            cost += loss
    return float(cost), h, b


def optimize(problem, method):
    problem.active(method)
    poses = problem.seed()
    before = after = loops = 0
    for level in ((1,) if method=="rigid" else (0,1)):
        current = derivative(problem, poses, method, level)
        if level == 1:
            before = current[0]
        damping = .0001
        for _ in range(6 if level==0 else 12):
            loops += 1
            cost, h, b = current
            delta = np.linalg.solve(h+np.diag(np.maximum(1.e-6, h.diagonal())*damping), -b)
            if np.max(np.abs(delta)) < 1.e-5:
                break
            for ratio in (1., .5, .25, .125):
                try:
                    trial = step(poses, problem.order, delta*ratio)
                    evaluation = derivative(problem, trial, method, level)
                except measure.NUMERIC:
                    continue
                if evaluation[0] < cost:
                    poses, current = trial, evaluation
                    damping = max(.000001, damping*.5)
                    break
            else:
                break
            if cost-current[0] < 1.e-7*max(1., cost):
                break
        after = current[0]
    detail = dict(iterations=loops, fine_start=before, fine_end=after)
    return poses, detail


def held(problem, poses):
    """Independent optical challenge from complementary exposure halves.

    No acceptance by a single high-contrast plane overwhelming a visit
    that fails: the test is evaluated separately for each observation.
    """
    def account(locations):
        tally = np.zeros((len(poses), 2))
        for i,j,_,_,_,_,cost in problem.nets[-1].energy(locations):
            for k in {i,j}:
                tally[k,int(i==j)] += cost
        return tally

    first = account(tuple(v.pose for v in problem.visits))
    final = account(poses)
    return np.divide(final, first, out=np.ones_like(final), where=first>0.)


def estimate(problem, method):
    poses, report = optimize(problem, method)
    ratio = held(problem, poses)
    out = []
    for i, p in enumerate(poses):
        try:
            need(method == "rigid" or ratio[i, 0] <= 1.05, "new_print_conflict")
            need(method not in ("joint","anchored") or ratio[i, 1] <= 1.1, "new_epipolar_conflict")
            out.append(measure.geometry(p.side[[1,2,0]], p.points(), p.cam))
        except measure.NUMERIC as exc:
            out.append(dict(reason=str(exc)[:72]))
    return tuple(out), dict(report, held_ratio=ratio.tolist())
