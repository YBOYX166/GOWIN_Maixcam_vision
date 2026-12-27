"""Blind-to-label repeated-view estimators, all comparisons before scoring."""
import numpy as np

# Physical dimensions in the order of long base edge, short base edge, height.
I = np.eye(3)
RATIO = I - np.roll(I, 1, axis=0)
AREA = I + np.roll(I, 1, axis=0)
VOLUME = np.ones((1, 3))
METHODS = ("median", "contrast", "areas", "directional", "spatial",
           "diagonal", "profile", "profile_median", "dominant")


def center(proposals, directions):
    """L1 centre along a set of unit directions, invert all with equal influence."""
    directions = directions/np.linalg.norm(directions, axis=1, keepdims=True)
    values = np.median(proposals @ directions.T, axis=0)
    return np.linalg.lstsq(directions, values, rcond=None)[0]


def spatial(values):
    """Spatial median in log millimetres including the 120-degree degeneracy."""
    a, b, c = values
    for u, v, w in ((a, b, c), (b, c, a), (c, a, b)):
        va, vb = v-u, w-u
        if 2*(va@vb) <= -np.linalg.norm(va)*np.linalg.norm(vb):
            return u.copy()
    x = values.mean(axis=0)
    for _ in range(128):
        w = 1./np.maximum(1.e-12, np.linalg.norm(values-x, axis=1))
        nxt = np.average(values, axis=0, weights=w)
        if np.linalg.norm(nxt-x) < 1.e-8:
            break
        x = nxt
    return x


def support(points, camera):
    """Use perspective displacement at both terminators of each span.

    The component parallel to the camera ray has poor angular resolution.
    Take the shorter of the longest edge visible from each optical centre.
    Disallow the back-facing hidden edges.
    """
    from geometry_v11.joint import lines
    from geometry_v11.optics.projective import Pose
    pose = Pose.read(points, camera)
    order = [1,2,0] if pose.side[1]>=pose.side[2] else [2,1,0]
    xyz = pose.points()
    scores = []
    for offset in (0., camera["baseline_mm"]):
        delta = xyz - [offset, 0., 0.]
        uv = delta[:, :2] / delta[:, 2, None] * [camera["fx"], camera["fy"]]
        axis = pose.axes @ (-delta[0])
        visible = (((lines.COEFFICIENTS == 0.) & (axis < 0.)) |
                   ((lines.COEFFICIENTS == 1.) & (axis > pose.side)))
        sizes = []
        for k in order:
            start = np.arange(8)[(lines.COEFFICIENTS[:, k] == 0.) &
                                 np.any(visible[:, np.arange(3) != k], axis=1)]
            ends = uv[start + (1 << k)] - uv[start]
            sizes.append(np.linalg.norm(ends, axis=1).max(initial=0.))
        scores.append(sizes)
    return np.minimum(*scores)


def estimate(dims, rays):
    z = np.log(dims)
    lo, hi = z.min(0), z.max(0)
    diagonal = np.log(np.linalg.norm(dims, axis=1))
    shape = np.median(z - diagonal[:, None], axis=0)
    m = np.median(z, axis=0)
    # The longest visible projections vote on the corresponding edge only.
    sorted_i = z.argsort(axis=0)
    k = np.take_along_axis(rays, sorted_i, axis=0)
    median_index = np.argmax(k.cumsum(axis=0) >= k.sum(axis=0)*.5, axis=0)
    positions = (k.cumsum(axis=0)-.5*k)/k.sum(0)
    orders = np.sort(z, axis=0)
    weighted = [np.interp(.5, positions[:, i], orders[:, i]) for i in range(3)]
    values = dict(median=m, contrast=center(z, np.vstack((I, RATIO))),
                  areas=center(z, np.vstack((I, AREA))),
                  directional=center(z, np.vstack((I, AREA, RATIO, VOLUME))),
                  spatial=spatial(z),
                  diagonal=shape + np.median(diagonal) - np.log(np.linalg.norm(np.exp(shape))),
                  profile=np.array(weighted),
                  profile_median=orders[median_index, np.arange(3)],
                  dominant=z[rays.argmax(axis=0), np.arange(3)])
    results = {key: np.exp(np.clip(v, lo, hi)).tolist() for key, v in values.items()}
    results["median"] = np.median(dims, 0).tolist()
    for x in results.values():
        if not (x[0]>=x[1] and min(x)>0. and np.isfinite(x).all()):
            raise ValueError("axis_ambiguity")
    return results
