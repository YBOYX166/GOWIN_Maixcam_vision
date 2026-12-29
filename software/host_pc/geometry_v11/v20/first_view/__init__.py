"""Find a starting orientation *before* the three-stop measurement.

The anchor never joins the series. Every stop is remeasured from scratch,
including the first. Purely geometric advice does not establish identity.
"""
import numpy as np

from ...panels import need
from ...quality import pose_advice as q
from .. import aimed, multiview as mv, tour


# Only a setup move may be shorter than a formal 20..60 degree turn.
SETUP = np.r_[np.arange(-60, -4), np.arange(5, 61)]
FINE = int(aimed.FINE_DEG/q.STEP)
L = q.LIMIT
Z = tour.ZERO
EPS = aimed.EPS


def _sweep(arc):
    """Map departure/orientation pairs, keeping at most a 521x261 grid.

    Offsets are half-degree indices. Beyond the existing two-turn table,
    a half-turn is exactly the same geometry with both base bits inverted.
    Preserve the labels when comparing the depth of a specific corner.
    """
    steps = np.arange(-Z-L, Z+L+1)
    shifts = np.where(steps < -Z, 1, np.where(steps > Z, -1, 0))
    rows = Z+steps+shifts*int(180/q.STEP)
    flip = np.where(shifts == 0, 0, 6)
    z = arc.z[rows[:, None], np.arange(8)[None, :] ^ flip[:, None]]
    invalid = np.cumsum(np.r_[0, np.diff(arc.bad)[rows]])
    yaw = arc.yaw[rows]
    if arc.nearly:
        yaw = np.minimum(yaw, 90.-yaw)
    seen = arc.witness & (arc.width >= q.MIN_SPAN + EPS)
    sources = np.flatnonzero(seen)
    start = sources[:, None]+L
    step = np.arange(-L, L+1)[None, :]
    end = start+step
    ok = (invalid[np.maximum(start, end)+1] == invalid[np.minimum(start, end)])
    ok &= seen[rows[end]]
    ok &= np.abs(yaw[end]-yaw[start]) >= mv.MIN_SEPARATION + EPS
    # Both visible ground endpoints must agree on the operator instruction.
    for side in (0, 1):
        for ids, sense in ((arc.hi, 1), (arc.lo, -1)):
            k = ids[sources, side, None]
            ok &= (z[end, k]-z[start, k])*(sense*step) > 1.e-8
    return sources, yaw, end, ok


def _commands(mask, radius, commands):
    windows = np.lib.stride_tricks.sliding_window_view(mask, 1+2*radius, axis=-1)
    return windows.all(axis=-1)[..., L+commands-radius]


def _openings(arc):
    """For each viable start, certify a second and a third independent view.

    For any second angle B, a robust third turn C must stay wholly above
    or wholly below A's excluded bearing band. The sampled bearing changes
    by at most 0.5 deg per cell. Two extrema per B therefore suffice.
    This avoids a 3-D turn table and does not choose the actual commands.
    """
    sources, yaw, end, ok = _sweep(arc)
    take = tour.DELTA
    if arc.nearly:
        take = take[np.abs(tour.COMMANDS)+aimed.FINE_DEG < 25]
    allowed = _commands(ok, FINE, take)
    windows = np.lib.stride_tricks.sliding_window_view(yaw, 1+2*FINE)
    centers = sources[:,None]+L+take
    min_yaw = windows.min(1)[centers-FINE]
    max_yaw = windows.max(1)[centers-FINE]
    upper = np.full(2*Z+1, -np.inf)
    lower = np.full(2*Z+1, np.inf)
    upper[sources] = np.where(allowed, min_yaw, -np.inf).max(1)
    lower[sources] = np.where(allowed, max_yaw, np.inf).min(1)
    first = np.abs(sources-Z) <= L
    a = sources[first]
    b = end[first]-L
    reference = yaw[a+L, None]
    third = (upper[b]-reference >= mv.MIN_SEPARATION+EPS) | (
        reference-lower[b] >= mv.MIN_SEPARATION+EPS)
    can = np.zeros(2*L+1, bool)
    can[a-Z+L] = _commands(ok[first] & third, FINE, take).any(1)
    return can & arc.direct


def suggest(corners, cam, shape):
    """Advisory only. No session, first-stop token, dimensions or geometry returned."""
    arc = tour.Arc(corners, cam, [shape])
    free = _openings(arc)
    for tolerance in (q.TOLERANCE, aimed.FINE_DEG):
        commands = SETUP if not arc.nearly else SETUP[np.abs(SETUP)+tolerance < 25]
        radius = int(tolerance/q.STEP)
        offsets = np.rint(commands/q.STEP).astype(int)
        choice = np.flatnonzero(_commands(free, radius, offsets))
        if not len(choice):
            continue
        land = Z+offsets[choice,None]+np.arange(-radius, radius+1)
        aperture = arc.width[land].min(1)
        i = max(range(len(choice)), key=lambda i: (
            aperture[i], -abs(commands[choice[i]]), commands[choice[i]]))
        turn = int(commands[choice[i]])
        path = arc.yaw[land[i]]
        need(np.ptp(path) > EPS and np.ptp(path) <= 2*tolerance+EPS, "invalid_setup_band")
        return dict(away="right" if turn > 0 else "left", angle_deg=abs(turn),
                    stop_deg=[float(path.min()), float(path.max())],
                    min_face_px=int(aperture[i]), tolerance_deg=tolerance,
                    first_unrecorded=True, future_turns=2, simulated=True,
                    support_checked=True, feedback_required=True,
                    accuracy_verified=False)
    return None
