"""Private *synthetic* schedule. Imported by creation only, never by the reader."""
from math import atan2, cos, sin

import numpy as np

SIGN = (((np.arange(8)[:, None] & np.array([1, 2, 4])) > 0).astype(float)-.5)


def rotation(pitch, roll):
    tilt = np.array([[1., 0., 0.], [0., cos(pitch), -sin(pitch)], [0., sin(pitch), cos(pitch)]])
    spin = np.array([[cos(roll), -sin(roll), 0.], [sin(roll), cos(roll), 0.], [0., 0., 1.]])
    return spin@tilt


def axes(heading):
    """Upright, long, short in ground axes. Positive heading recedes to the right."""
    return np.array([[0., -1., 0.], [cos(heading), 0., sin(heading)],
                     [-sin(heading), 0., cos(heading)]])


def create(seed, tier, eyes):
    if not isinstance(seed, int) or seed < 0 or tier not in (1000, 2000, 3000):
        raise ValueError("bad synthetic recipe")
    rng = np.random.default_rng(seed)
    length, width, height = rng.uniform([385., 178., 244.], [452., 218., 312.])
    alternative = width*rng.uniform(1.20, 1.33)
    raised = rng.uniform(375., 450.)
    vertical = raised-height*.5
    lateral = rng.uniform(-.035, .035)*tier
    actual = tier*rng.uniform(.986, 1.014)
    ahead = np.sqrt(actual**2-vertical**2-lateral**2)
    midpoint = .5*(np.asarray(eyes[0].c)+np.asarray(eyes[1].c))
    tilt = atan2(vertical, ahead)+np.radians(rng.uniform(-1.2, 1.2))
    R = rotation(tilt, np.radians(rng.uniform(-1., 1.)))
    headings = rng.choice([-1, 1])*(np.array([15., 40., 65.])+rng.uniform(-3., 3., 3))
    slips = rng.uniform(-1., 1., (3, 2))
    substitute = int(rng.integers(1, 3))
    common = dict(midpoint=midpoint.tolist(), rotation=R.tolist(), elevation=float(raised),
                  back=float(ahead+rng.uniform(1000., 1600.)), art=int(rng.integers(2**62)),
                  gain=[1., float(rng.uniform(.94, 1.06))],
                  blur=rng.uniform(.55, .92, 2).tolist(), noise=rng.uniform(1.4, 2.6, 2).tolist())
    groups, slots = [], []
    for group, tag in enumerate(rng.permutation(["A", "B", "C"]).tolist()):
        groups.append(dict(group=group, material=tag, same_object=(tag != "C")))
        for j in range(4):
            replacement = tag == "C" and j == substitute
            body = None
            if j < 3:
                depth = alternative if replacement else width
                extent = np.array([height, length, depth])
                basis = axes(np.radians(headings[j]))
                c = np.array([lateral+slips[j, 0], vertical, ahead+slips[j, 1]])
                center = midpoint+R@c
                corners = center + ((SIGN*extent)@basis)@R.T
                body = dict(
                    xyz=center.tolist(), corners=corners.tolist(),
                    dims=extent[[1, 2, 0]].tolist(), volume_cm3=float(np.prod(extent)*.001),
                    rig_range_mm=float(np.linalg.norm(center-midpoint)),
                    range_mm=float(np.linalg.norm(center)),
                    center_local=c.tolist(), axes_local=basis.tolist(), yaw_deg=float(headings[j]),
                    identity=2*group+int(replacement), repeated=(tag == "B"))
            slots.append(dict(index=len(slots), object=body, noise_key=int(rng.integers(2**62))))
    return dict(kind="synthetic_material_A_B_C", seed=seed, tier=tier, common=common,
                groups=groups, slots=slots)
