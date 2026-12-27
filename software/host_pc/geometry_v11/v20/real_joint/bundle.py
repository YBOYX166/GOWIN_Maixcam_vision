"""A common physical cuboid observed from independently elevated cameras."""
from dataclasses import dataclass

import numpy as np

from ... import measure
from ...panels import need
from ..registration import leverage
from ..registration.faces import Local
from .contact import Contact


def conditioned(h):
    norm = np.diag(h)
    need(np.all(norm > 1.e-12), "unobservable")
    corr = h / np.sqrt(np.outer(norm, norm))
    eig = np.linalg.eigvalsh(corr)
    need(eig[0] > 1.e-8 * eig[-1], "singular_information")


def information(view, p, state):
    """Schur complement in three common *log* spans, after pose removal."""
    h = view.normal(p, state)[1:, 1:]
    conditioned(h)
    residual = h[4:, 4:] - h[4:, :4] @ np.linalg.solve(h[:4, :4], h[:4, 4:])
    spans = p.side[view.order]
    return .5 * (residual + residual.T) * np.outer(spans, spans)


def transfer(local, common, information_list):
    """Move only in directions resolved more strongly by another visit.

    A repeated pose with the same precision is not additional angular
    diversity. This is a deterministic sensitivity test, not a posterior.
    """
    result = []
    for i, (span, own) in enumerate(zip(local, information_list, strict=True)):
        extra = sum(leverage.excess(own, p) for j, p in enumerate(information_list) if j != i)
        gain = np.linalg.solve(own + extra, extra)
        result.append(span * np.exp(gain @ np.log(common / span)))
    return np.stack(result)


@dataclass(frozen=True, repr=False)
class Fit(Local):
    state: np.ndarray
    spans: np.ndarray
    poses: tuple
    cost: float


@dataclass(frozen=True, repr=False)
class Model(Local):
    problem: object
    views: tuple

    @classmethod
    def build(cls, problem):
        views = tuple(Contact.build(v, o) for v, o in zip(problem.visits, problem.order, strict=True))
        need(len(views) >= 3, "no_direct_cycle")
        return cls(problem, views)

    def start(self):
        poses = self.problem.seed()
        state = np.stack([v.seed(p) for v, p in zip(self.views, poses, strict=True)])
        spans = np.stack([p.side[v.order] for v, p in zip(self.views, poses, strict=True)])
        need(np.ptp(spans, axis=0).max() < 1.e-6, "not_one_object_chart")
        return state, spans

    def normal(self, state, spans, network):
        n = len(self.views)
        eq = np.zeros((4*n + 4,) * 2)
        poses = tuple(v.pose(s, m) for v, s, m in zip(self.views, state, spans, strict=True))
        for i, (v, p) in enumerate(zip(self.views, poses, strict=True)):
            where = np.r_[0, 4*i+1:4*i+5, 4*n+1:4*n+4]
            eq[np.ix_(where, where)] += v.normal(p, state[i])
        if network is not None:
            # Sensor.read expects nine columns. Pad the contact differential
            # with two zeros, never two free directions.
            lifts = [np.pad(v.basis(p), ((0, 0), (0, 2)))
                     for v, p in zip(self.views, poses, strict=True)]
            for i, j, e, a, b, weight, loss in network.energy(poses, lifts):
                if i == j:
                    indices = np.r_[4*i+1:4*i+5, 4*n+1:4*n+4]
                    jac = a[:, :7] - b[:, :7]
                else:
                    indices = np.r_[4*i+1:4*i+5, 4*j+1:4*j+5, 4*n+1:4*n+4]
                    jac = np.column_stack((a[:, :4], -b[:, :4], a[:, 4:7] - b[:, 4:7]))
                grad = (weight * e) @ jac
                eq[0, 0] += 2. * loss
                eq[0, indices] += grad
                eq[indices, 0] += grad
                eq[np.ix_(indices, indices)] += (jac.T * weight) @ jac
        return Fit(state, spans, poses, .5 * eq[0, 0]), eq

    def solve(self, state, spans, *, texture, fixed=False):
        # The complementary trial fixes precomputed view-specific extents
        # but still jointly resects all poses against the same image terms.
        if not fixed:
            need(np.max(np.ptp(spans, axis=0)) < 1.e-6, "broken_rigidity")
        n = 4 * len(self.views)
        limit = 1 + n + (0 if fixed else 3)
        for net in (self.problem.nets[:2] if texture else (None,)):
            fit, eq = self.normal(state, spans, net)
            for _ in range(12):
                h, b = eq[1:limit, 1:limit], eq[1:limit, 0]
                conditioned(h)
                dx = np.linalg.solve(h + np.diag(1.e-5 * h.diagonal()), -b)
                if np.max(abs(dx)) < 1.e-6:
                    break
                before = fit.cost
                for rate in (1., .5, .25, .125, .0625):
                    s = state + rate * dx[:n].reshape(-1, 4)
                    m = spans if fixed else spans + rate * dx[n:]
                    try:
                        trial, test = self.normal(s, m, net)
                    except measure.NUMERIC:
                        continue
                    if trial.cost < before:
                        state, spans, fit, eq = s, m, trial, test
                        break
                else:
                    break
                if before - fit.cost < 1.e-7 * max(1., before):
                    break
        conditioned(eq[1:limit, 1:limit])
        return fit

    def complementary(self, joint):
        strengths = [information(v, p, s)
                     for v, p, s in zip(self.views, joint.poses, joint.state, strict=True)]
        original = np.stack([v.visit.pose.side[v.order] for v in self.views])
        projected = transfer(original, joint.spans[0], strengths)
        reference = np.stack([v.seed(v.visit.pose) for v in self.views])
        return self.solve(reference, projected, texture=True, fixed=True)
