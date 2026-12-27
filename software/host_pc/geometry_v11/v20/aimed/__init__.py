"""Feedback-assisted placement for declared same-parcel three-stop measurements.

This gate only decides when to ask for a measurement or accept an optical
pose into the series. It never modifies dimensions, camera data or Q6.
"""

from dataclasses import dataclass
import math

import numpy as np

from ...optics.projective import Pose
from ...panels import need
from ...quality import pose_advice as q
from .. import multiview as mv, tour, vantage

# First allow the full hand error. Narrow the aiming interval only if
# the receiver will check the turn against the actual next observation.
FINE_DEG = 2
EPS = 1.0e-7


def check_view(corners, cam, shape):
    visible, _, span, _, _ = q.sweep(corners, cam, [shape])
    need(visible[q.LIMIT], "aim_outside")
    need(span[q.LIMIT] >= q.MIN_SPAN, "aim_two_walls")
    cover = vantage.report(corners, cam)
    need(cover["sufficient"], "aim_support")
    return cover


def _axis(corners, cam):
    pose = Pose.read(corners, cam)
    up = pose.axes[0]
    need(up[1] < -0.45, "aim_upright")
    major = 1 if pose.side[1] >= pose.side[2] else 2
    return up, pose.axes[major], pose.side[major] / pose.side[3 - major]


def delta(before, after, cam):
    """Signed turn of the long axis, independent of corner numbering.

    Resolve the axis modulo 180 degrees. An almost square base can also
    exchange its two axes, so only permit an unambiguous short turn.
    A sequence of stops is not proof that the operator kept the same box.
    """
    up, a, old = _axis(before, cam)
    other, b, new = _axis(after, cam)
    need(np.dot(up, other) > 0.0, "aim_upright")
    y = float(up @ np.cross(a, b))
    x = float(a @ b)
    need(math.hypot(x, y) > 0.5, "ambiguous_axis")
    period = 90.0 if min(old, new) <= 1.0 + mv.MAX_SPREAD else 180.0
    return (math.degrees(math.atan2(y, x)) + period * 0.5) % period - period * 0.5


@dataclass(frozen=True)
class Target:
    turn: int
    tolerance: int
    low: float
    high: float
    face_px: int
    gap: int
    final_px: int | None

    def receipt(self):
        return dict(
            away="right" if self.turn > 0 else "left",
            angle_deg=abs(self.turn),
            bearing_window_deg=[math.floor(self.low), math.ceil(self.high)],
            stop_deg=[self.low, self.high],
            tolerance_deg=self.tolerance,
            min_face_px=self.face_px,
            separation_deg=self.gap,
            future_opening=self.final_px is not None,
            third_min_face_px=self.final_px,
            support_checked=True,
            simulated=True,
            feedback_required=True,
            accuracy_verified=False,
        )

    def check(self, before, after, shape, cam):
        turn = delta(before, after, cam)
        need(abs(turn - self.turn) <= self.tolerance + EPS, "aim_turn")
        need(self.low - EPS <= mv.bearing(shape) <= self.high + EPS, "aim_bearing")


def choose(arc):
    """The first instruction must have a valid next move from every landing.

    Keep nominal 20..60 degree commands and the same 0.5 degree sampling.
    On near-square bases restrict ambiguous turns conservatively.
    """
    for tolerance in (q.TOLERANCE, FINE_DEG):
        radius = int(tolerance / q.STEP)
        width, gap, routes = arc.routes(radius=radius)
        bound = width.copy()
        if arc.nearly:
            # Within an actual +/-65 degree hand turn a +/-90 degree alias
            # cannot be excluded for a commanded turn of 25 degrees or more.
            bound[np.abs(tour.COMMANDS) + tolerance >= 25] = 0.0
            if arc.count == 1:
                # Predictions must apply the same short-turn constraint
                # at the second stop. A square has only a 45-degree range.
                active = np.flatnonzero(bound)
                if len(active):
                    landing = tour.ZERO + tour.DELTA[active, None] + np.arange(-radius, radius + 1)
                    ids, inv = np.unique(landing.ravel(), return_inverse=True)
                    next_width = arc.options(ids, radius=radius)[0]
                    next_width[:, np.abs(tour.COMMANDS) + tolerance >= 25] = 0.0
                    routes[active] = next_width.max(1)[inv].reshape(landing.shape)
        if arc.count == 1:
            bound = np.minimum(bound, routes.min(1))
        possible = np.flatnonzero(bound)
        if not len(possible):
            continue
        j = max(possible, key=lambda k: (bound[k], width[k], gap[k], -abs(tour.COMMANDS[k])))
        path = arc.yaw[tour.ZERO + tour.DELTA[j] + np.arange(-radius, radius + 1)]
        # Use unrounded endpoints for admission, not the outward-rounded UI.
        return Target(
            int(tour.COMMANDS[j]),
            tolerance,
            float(path.min()),
            float(path.max()),
            int(width[j]),
            int(gap[j]),
            int(routes[j].min()) if arc.count == 1 else None,
        )
    return None


def plan(corners, cam, previous):
    return choose(tour.Arc(corners, cam, previous))
