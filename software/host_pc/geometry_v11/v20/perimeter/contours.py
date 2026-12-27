"""Two independent edge traces with one common physical edge identity."""
from dataclasses import dataclass

import cv2
import numpy as np

from ...joint import lines


@dataclass(frozen=True)
class Border:
    endpoints: tuple
    # One homogeneous observed line per eye. No disparity triangulation.
    equations: np.ndarray
    outer: bool
    strength: float


def _trace(eyes, segment, outer, radius):
    direction = segment[:, 1]-segment[:, 0]
    length = np.linalg.norm(direction, axis=1)
    if length.min() < 12.:
        return None
    normals = direction[:, [1, 0]]*[-1., 1.]/length[:, None]
    count = int(np.clip(np.round(length.min()/3.), 17, 57))
    t = np.linspace(.08, .92, count)-.5
    centers = segment.mean(1)[:, None]+direction[:, None]*t[None, :, None]
    offsets = np.arange(-radius-4., radius+4.1, .5)
    uv = centers[:, :, None]+normals[:, None, None]*offsets[None, None, :, None]
    profiles = np.stack([cv2.remap(img, grid.astype(np.float32), None, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
                         for img, grid in zip(eyes, uv, strict=True)])
    edge = profiles[:, :, 4:]-profiles[:, :, :-4]
    x = offsets[2:-2]
    noise = np.median(abs(edge), axis=2, keepdims=True)
    # Capped local contrast. One stroke of strong print cannot dominate a
    # weak silhouette whose signed step persists across the edge length.
    strength = np.clip((abs(edge)-.6*noise)/(14.+1.8*noise), 0., 1.)
    tested = np.arange(-radius, radius+.1, .5)
    slopes = np.arange(-radius, radius+.1, 1.)
    q = tested[:, None, None]+slopes[None, :, None]*t
    feasible = abs(tested[:, None])+.5*abs(slopes) <= radius+.25
    j = np.clip(np.rint((q-x[0])*2.).astype(int), 0, len(x)-1)
    k = np.arange(count)
    hit = strength[:, k, j]
    signed = np.sign(edge[:, k, j])*hit
    value = .56*hit.mean(-1)+.44*abs(signed.mean(-1))
    pair = .6*value.mean(0)+.4*value.min(0)
    prior = np.exp(-.35*((tested[:, None]/radius)**2+(slopes[None, :]/radius)**2))
    votes = pair*prior*feasible
    a, b = np.unravel_index(votes.argmax(), votes.shape)
    peak = votes[a, b]
    if peak < (.22 if outer else .28):
        return None
    secondary = votes[abs(tested-tested[a]) >= 2.5]
    if secondary.size and secondary.max() > .97*peak:
        return None
    residual = x[None, :]-q[a, b, :, None]
    absorb = np.maximum(0., 1.-(residual/2.5)**2)
    polarity = np.sign(signed[:, a, b].mean())
    # Mixed polarity (e.g. printed graphics) is allowed. Adjacent folds
    # carrying a reversed step receive less weight.
    uniform = abs(signed[:, a, b].mean()) >= .55*hit[:, a, b].mean()
    weights = (np.minimum(abs(edge), 72.)**2)*absorb
    if uniform:
        weights *= np.sign(edge) == polarity
    y = (weights@x)/np.maximum(1.e-9, weights.sum(2))
    support = (strength*absorb).max(-1)
    valid = (support > .22).all(0) & (weights.max(-1) > 16.).all(0)
    if np.count_nonzero(valid) < max(7, .28*count):
        return None
    X = np.column_stack((np.ones(count), t))
    params, equations, confidence = [], [], []
    for i in range(2):
        w0 = valid*support[i]
        w = w0
        for _ in range(4):
            beta = np.linalg.solve((X.T*w)@X, (X.T*w)@y[i])
            err = np.abs(X@beta-y[i])
            w = w0/np.maximum(1., err/.30)
        inliers = valid & (err <= .70)
        if inliers.sum() < max(6, .26*count) or np.ptp(t[inliers]) < .48:
            return None
        ends = segment[i]+(beta[0]+beta[1]*np.array([-.5, .5]))[:, None]*normals[i]
        d = ends[1]-ends[0]
        n = d[[1, 0]]*[-1., 1.]/np.linalg.norm(d)
        equations.append(np.r_[n, -n@ends[0]])
        params.append(beta)
        confidence.append(inliers.mean()*np.mean(support[i, inliers]))
    diff = np.abs(params[0]-params[1])
    if diff[0]+.5*diff[1] > 2.:
        return None
    return np.asarray(equations), float(min(confidence))


def locate(scene, pose, radius):
    points = pose.points()
    uv = lines.projection(points, scene.cam)
    result = []
    for a, b, outer in lines.visible(points, scene.cam):
        item = _trace(scene.eyes, uv[:, [a, b]], bool(outer), radius)
        if item:
            result.append(Border((a, b), item[0], bool(outer), item[1]))
    return result


def stroke_system(borders, uv, jac):
    # Two constraints per line with independent normals, near each end.
    ends = np.array([edge.endpoints for edge in borders])
    line = np.stack([edge.equations for edge in borders], axis=1)
    strength = np.array([np.clip(edge.strength/.55, .35, 1.)*
                         (1. if edge.outer else .65) for edge in borders])
    error = np.einsum("eckj,ecj->eck", uv[:, ends], line[:, :, :2])+line[:, :, 2, None]
    diff = np.einsum("eckja,ecj->ecka", jac[:, ends], line[:, :, :2])
    return error.ravel(), diff.reshape(-1, 9), np.broadcast_to(strength[None, :, None], error.shape).ravel()
