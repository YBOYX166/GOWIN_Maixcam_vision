"""A shared *direction*, measured in the same Q6 image. No ground height."""
from itertools import permutations

import numpy as np

from ...panels import need
from . import hinge, corners


def orientation(large):
    # Require two different room-scale surfaces with compatible normals.
    # Neither plane's metric distance enters the object estimator.
    axes = [a.normal for a, b in permutations(large, 2)
            if abs(a.normal[1]) > .8 and abs(a.normal@b.normal) < .12]
    need(axes, "no_direction")
    up = np.stack(axes)
    up *= -np.sign(up[:, 1, None])
    need(np.linalg.norm(np.ptp(up, axis=0)) < .05, "inconsistent_direction")
    n = np.mean(up, axis=0)
    n /= np.linalg.norm(n)
    across = np.array([1., 0., 0.])-n*n[0]
    across /= np.linalg.norm(across)
    return np.stack([across, np.cross(n, across), n])


def seed(view, ids, basis):
    # In the tangent chart d/t is piecewise linear in x/t. At a common
    # crease the slopes are coupled by orthogonality. Solve scale from Q6.
    sample = ids[::max(1, len(ids)//480)]
    x, t = (view.rays[sample]@basis[:2].T).T
    d = view.code[sample]
    need(t.min() > .10, "unsupported_ray")
    crease = np.percentile(x/t, np.linspace(4., 96., 29))
    theta, m = np.meshgrid(np.linspace(.04, np.pi*.5-.04, 25), crease)
    theta, m = theta.ravel(), m.ravel()
    c, s = np.cos(theta), np.sin(theta)
    a, b = c*m+s, c-s*m
    ok = np.minimum(a, b) > .035
    c, s, theta, a, b = (arr[ok] for arr in (c, s, theta, a, b))
    left = (c[:, None]*x+s[:, None]*t)/a[:, None]
    right = (c[:, None]*t-s[:, None]*x)/b[:, None]
    val = np.minimum(left, right)
    q = np.median(d/np.maximum(val, .05), axis=1)
    r = abs(val*q[:, None]-d)
    cost = np.minimum(np.hypot(r, .08)-.08, .40).mean(1)
    k = np.argmin(cost)
    return theta[k], np.array([q[k]/a[k], q[k]/b[k]])


def rotated(theta, base):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]) @ base


def solve(view, ids, base):
    theta, inverse = seed(view, ids, base)
    rays, d = view.rays[ids], view.code[ids]
    for _ in range(12):
        pair = rotated(theta, base)
        z = rays@pair[:2].T
        pred = z*inverse
        side = pred[:, 0] < pred[:, 1]
        y = pred.min(1)
        err = y-d
        w = 1./(1.+(err/.16)**2)
        jac = np.column_stack([np.where(side, z[:, 1]*inverse[0], -z[:, 0]*inverse[1]),
                               y*side, y*(~side)])
        A = (jac.T*w)@jac
        need(np.linalg.cond(A) < 1.e7, "weak_angle")
        delta = -np.linalg.solve(A, (jac.T*w)@err)
        if np.max(abs(delta)) < 1.e-6:
            break
        delta /= max(1., np.max(abs(delta))/.08)
        theta += delta[0]
        inverse *= np.exp(delta[1:])
    pair = rotated(theta, base)
    p = pair[:2]*inverse[:, None]
    depth = rays@p.T
    keep = abs(depth.min(1)-d) < .39
    plane = depth.argmin(1)
    pieces = [hinge.piece(view, ids[keep & (plane == i)], p[i]) for i in (0, 1)]
    noise = max(k.noise for k in pieces)
    need(noise < .17, "weak_plane_evidence")
    return corners.fit(view, pieces, (pair, view.fb/inverse, noise))
