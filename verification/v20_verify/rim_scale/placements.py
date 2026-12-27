"""Absolute turn planning before *any* image or label exists.

A field operator starts head-on, then aims three times from the SAME zero.
This differs from a workstation command relative to an already measured box.
Only numerical camera geometry, no devices, samples, files or network.
"""
from itertools import combinations
from math import ceil

from preflight import camera, lines, np, plan
from geometry_v11.quality import pose_advice as q, replicate
from geometry_v11.v20 import tour, multiview as mv


ERR = 2
OLD = (15, 40, 65)
# An additional degree beyond the form's mandatory gap. The two positioning
# errors may have opposite signs and the final reading may be rounded.
GAP = ceil(mv.MIN_SEPARATION + 2*ERR + 1)


def head_on(cam, size, ground, height=435., pitch=None):
    size = np.asarray(size, float)
    if (size.shape != (3,) or min(*size, ground, height) <= 0. or size[1] > size[0]
            or not np.isfinite([*size, ground, height]).all()
            or pitch is not None and not -90. < pitch < 90.):
        raise ValueError("invalid_setup")
    vertical = height-size[2]*.5
    p = np.arctan2(vertical, ground) if pitch is None else np.radians(pitch)
    c, s = np.cos(p), np.sin(p)
    rot = np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])
    center = rot @ [cam['baseline_mm']*.5, vertical, ground]
    axes = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]) @ rot.T
    pts = center+((lines.COEFFICIENTS-.5)*size[[2, 0, 1]]) @ axes
    v = center-[cam['baseline_mm']*.5, 0., 0.]
    d = np.linalg.norm(v)
    sample = replicate.Measurement(tuple(size), tuple(abs(axes[[1, 2, 0]] @ v)/d), d)
    # The head-on reference defines the turn, it is never counted as an observation.
    return tour.Arc(pts, cam, [sample])


def profile(arc):
    """Worst aperture across BOTH choices of direction, with zero for an unsafe stop."""
    angles = np.arange(0, 90, q.STEP)
    j = np.arange(len(angles))
    widths = []
    for direction in (-1, 1):
        idx = tour.ZERO+direction*j
        # Every intervening angle needs image bounds and disparity, not two
        # resolved walls, which are impossible at the head-on reference.
        safe = arc.bad[np.maximum(idx, tour.ZERO)+1] == arc.bad[np.minimum(idx, tour.ZERO)]
        widths.append(np.where(safe & arc.witness[idx], arc.width[idx], 0.))
    both = np.minimum(*widths)
    out = np.zeros(90)
    for a in range(1+ERR, 90-ERR):
        out[a] = both[(angles >= a-ERR) & (angles <= a+ERR)].min()
    return out


def best(widths, *, nearly=False):
    """One schedule, no per-scene averaging or compensation for a failed stop."""
    if widths.shape != (90,) or not np.isfinite(widths).all():
        raise ValueError("invalid_profile")
    def ok(x, y):
        return y-x >= GAP and (not nearly or abs(x+y-90) >= GAP)
    def grade(angles):
        x, y, z = angles
        return (min(widths[x], widths[y], widths[z]), min(y-x, z-y), z-x, -abs(x+z-2*y))
    pool = (a for a in combinations(np.flatnonzero(widths >= q.MIN_SPAN).tolist(), 3)
            if all(ok(i, j) for i, j in combinations(a, 2)))
    return max(pool, key=grade, default=None)


def sweep(cam, size, ground, height=435., *, tilt=True):
    """Conjunction over named setups, not a claim of continuous coverage."""
    profiles = []
    for k in (.95, 1., 1.05):
        for pitch in ((None, 11.) if tilt else (None,)):
            arc = head_on(cam, size, k*ground, height, pitch)
            profiles.append(profile(arc))
    return np.minimum.reduce(profiles)


def print_demo():
    rows = [(1000, (300, 150, 180)), (2000, (420, 200, 320)),
            (2000, (420, 210, 320)), (2000, (420, 220, 320))]
    cam = camera("vga")
    together = np.minimum.reduce([sweep(cam, size, d) for d, size in rows])
    choice = best(together)
    print("VGA common schedule / minimum supported span in each stop (px)",
          choice, np.round(together[list(choice)], 2) if choice else "none")
    if not choice:
        return
    print("mode r W / worst spans ±2° (0 means unsupported) / accepted stops / "
          "ideal W 95% radius / W sensitivity to 2mm slip (%)")
    for mode in ("vga", "hd"):
        cam = camera(mode)
        for d, size in rows + [(2000, (420, 180, 320)), (3000, (420, 210, 320))]:
            arc = head_on(cam, size, d)
            widths = profile(arc)
            for schedule in (OLD, choice):
                a = plan(cam, size, d, angles=schedule)["fixed"]
                w = widths[list(schedule)]
                print(mode, d, size[1], schedule, np.round(w, 1), int((w >= q.MIN_SPAN).sum()),
                      round(float(a["radius_pct"][1]), 3), round(float(a["pivot_pct"][1]), 3))
    print("Nominal ideal projections only. No photos, actual matches or pass rates.")


if __name__ == "__main__":
    print_demo()
