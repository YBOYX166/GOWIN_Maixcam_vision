"""Distinguish a possible on-floor slide from an unresolved pivot veto.

This is a retake guide only. No dimensions, identity or clearance for
publication can be inferred from its output. Both image halves, LIVE
checks and the original witness retain their existing roles.
"""
from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np

from .. import continuity
from ..continuity import borders, phase
from ..continuity.borders import need


def _unit(a):
    q = np.linalg.norm(a)
    need(np.isfinite(q) and q > 1.e-5, "unstable_basis")
    return a/q


@dataclass(frozen=True)
class _State:
    poses: tuple
    basis: np.ndarray

    @staticmethod
    def start(views):
        need(len(views) == 3, "three_views_required")
        normal = _unit(np.mean([v.pose.axes[2] for v in views], axis=0))
        right = _unit(np.array([1., 0., 0.])-normal[0]*normal)
        tangents = np.stack((right, np.cross(normal, right)))
        sizes = np.median([v.pose.lengths for v in views], axis=0)
        altitude = np.median([v.pose.center @ normal for v in views])
        poses = []
        for obs in views:
            p = obs.pose
            ax = _unit(p.axes[0]-(normal @ p.axes[0])*normal)
            ay = np.cross(normal, ax)
            if ay @ p.axes[1] < 0.:
                ay = -ay
            center = p.center + (altitude-p.center @ normal)*normal
            poses.append(borders.Pose(center, np.stack((ax, ay, normal)), sizes))
        return _State(tuple(poses), tangents)

    @property
    def center(self):
        return np.mean([p.center for p in self.poses], axis=0)

    def update(self, step):
        # 3 shared log lengths, altitude/H, two tilts, then each
        # translation in the support plane (in H) and turn about the normal.
        origin = self.center
        tilt = cv2.Rodrigues(step[4:6] @ self.basis)[0]
        poses = []
        for p, delta in zip(self.poses, step[6:].reshape(3, 3), strict=True):
            up = p.axes[2]
            rotate = cv2.Rodrigues(up*delta[2])[0]
            shift = p.lengths[2]*(delta[:2] @ self.basis + up*step[3])
            center = origin+tilt @ (p.center-origin+shift)
            poses.append(borders.Pose(center, p.axes @ rotate.T @ tilt.T,
                                      p.lengths*np.exp(step[:3])))
        return _State(tuple(poses), self.basis @ tilt.T)

    def derivative(self, k):
        # Local map to the nine variables in borders.system. The shift
        # contribution of common tilt matters when pivots differ.
        p = self.poses[k]
        A = np.zeros((9, 15))
        A[6:, :3] = np.eye(3)
        A[:3, 3] = p.axes[2]
        A[:3, 4:6] = np.cross(self.basis, p.center-self.center).T/p.lengths[2]
        A[3:6, 4:6] = self.basis.T
        A[:3, 6+3*k:8+3*k] = self.basis.T
        A[3:6, 8+3*k] = p.axes[2]
        return A

    def system(self, views, cam):
        rows, errors = [], []
        for k, p in enumerate(self.poses):
            r, j, eps = borders.system(p, cam, views[k].observations)
            errors.append(r/eps)
            rows.append(j @ self.derivative(k)/eps[:, None])
        return np.concatenate(errors), np.vstack(rows)


def _fit(views, cam):
    state = _State.start(views)
    budget = []
    for v in views:
        r, _, eps = borders.system(v.pose, cam, v.observations)
        budget.append(1.+abs(r)/eps)
    budget = 1.25*np.concatenate(budget)
    for _ in range(12):
        e, A = state.system(views, cam)
        step, _, rank, _ = np.linalg.lstsq(A, -e, rcond=1.e-8)
        need(rank == 15 and np.isfinite(step).all(), "unstable_fit")
        if np.max(abs(step)) < 1.e-7:
            break
        need(np.max(abs(step)) < .25, "local_fit_lost")
        state = state.update(step)
    else:
        raise borders.Unobservable("iteration_limit")
    for p in state.poses:
        p.visible(cam)
    need(np.all(abs(e) <= budget), "shared_floor_or_shape_unresolved")
    # Bound only the lateral component in the camera's frame. Variation
    # along optical depth is much less observable for a short baseline.
    inverse = np.linalg.pinv(A, rcond=1.e-8)
    best = 0.
    for i, j in combinations(range(3), 2):
        along_x = (state.derivative(i)-state.derivative(j))[0]*state.poses[i].lengths[2]
        sensitivity = along_x @ inverse
        need(np.allclose(sensitivity @ A, along_x, atol=1.e-6, rtol=1.e-8), "weak_translation")
        guard = abs(sensitivity) @ (budget+abs(e))
        delta = state.poses[i].center[0]-state.poses[j].center[0]
        best = max(best, abs(delta)-guard)
    return float(best)


def diagnose(seeds, cam, eyes):
    """Requires independent *unmerged* views. Never rescues a measurement."""
    result = dict(action="no_hint", accepted=False, identity_verified=False,
                  metric_authorized=False, diagnostic_only=True)
    try:
        original = continuity.check(seeds, cam, eyes)
        result["reason"] = original["reason"]
        if original["reason"] != "pivot_or_shape_disagreement":
            return result
        views = [borders.estimate(s, cam, pair) for s, pair in zip(seeds, eyes, strict=True)]
        contacts, connected = phase.links(dict(enumerate(views)), cam, eyes)
        need(connected and not any(k[-1] in ("repeat", "unlinked") for k in contacts),
             "printed_identity_unresolved")
        lower = _fit(views, cam)
        need(lower > 0., "lateral_position_unresolved")
        result.update(action="check_floor_mark", reason="possible_lateral_shift",
                      first_order_margin_mm=float(lower))
    except (ValueError, KeyError, TypeError, IndexError, AttributeError,
            np.linalg.LinAlgError, FloatingPointError, OverflowError, cv2.error) as exc:
        result["reason"] = str(exc)[:80] if isinstance(exc, borders.Unobservable) else "invalid_inputs"
    return result


PIVOT = "pivot_or_shape_disagreement"


def before_release(plan, visits):
    """Only the current independent observations, before the images are retired."""
    sealed = plan.unpack()
    if sealed["continuity"]["reason"] != PIVOT or not all(v.ordinary for v in visits):
        return None
    return diagnose([v.initial for v in visits], sealed["cam"], [v.check for v in visits])


def guidance(diagnostic, review):
    """A different veto must never be described as merely a misplaced box."""
    if (diagnostic and diagnostic["action"] == "check_floor_mark"
            and review.get("accepted") is False and review.get("reason") == PIVOT
            and review.get("legacy_ok") is True and review.get("detail", {}).get("vetoes") == [PIVOT]):
        return dict(action="check_floor_mark", diagnostic_only=True,
                    text="箱底中心可能横移。核对同一只箱子和地面标记，保持支架不动，重新采三次。")
    return None
