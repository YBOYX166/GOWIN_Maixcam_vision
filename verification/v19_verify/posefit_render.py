"""Stereo direct photometry with finite convex faces and profiled albedo.

The same physical patch ID is used for the two eye projections. Its sensor
pixels stay fixed as the candidate changes. Pose information comes only
from the change in fractions of the visible surfaces within those pixels.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.special import ndtr

from geometry_v11.joint import lines
from geometry_v11.panels import need
from posefit_rays import Terms, consistency

WIDTH = 11
GRID = np.stack(np.meshgrid(*[np.arange(WIDTH)-WIDTH//2]*2), axis=-1).reshape(-1, 2)
SQRT_TWO_PI = math.sqrt(2.*math.pi)


def probes(state):
    """Corners first, then the longest exposed spans. No reused sensor samples."""
    pairs = lines.visible(state.pts, state.pose.cam)
    indices = sorted({v for a, b, _ in pairs for v in (a, b)})
    candidates = [(state.uv[:, v], v) for v in indices]
    for a, b, _ in pairs:
        length = np.linalg.norm(state.uv[:, a]-state.uv[:, b], axis=1).min()
        n = min(int(length/WIDTH), 8)
        if n < 2:
            continue
        t = np.arange(1, n)/n
        pts = (1.-t[:, None])*state.pts[a]+t[:, None]*state.pts[b]
        q = lines.projection(pts, state.pose.cam)
        candidates.extend((xy, 8+8*a+b) for xy in q.transpose(1, 0, 2))
    picked, tags = [], []
    for uv, tag in candidates:
        c = np.rint(uv).astype(int)
        if (c.min() <= WIDTH//2 or np.any(c+WIDTH//2 >= [639, 479])):
            continue
        if picked and np.min(np.max(abs(np.asarray(picked)-c), axis=-1)) < WIDTH:
            continue
        picked.append(c)
        tags.append(tag)
    need(len(tags) >= 4, "no_finite_patch_support")
    return np.stack(picked, axis=1)[:, :, None, :]+GRID, np.array(tags)


def coverage(state, faces, pixels, sigma, linearize=True):
    """Gaussian halfspace integrals and analytic finite-edge Jacobian.

    Products approximate the PSF around nonorthogonal corners. Adjacent
    facets have complementary halfspaces along their common edge. A small
    overlap at triple points is renormalized, preserving total radiance.
    """
    consistency(state.pose, faces)
    ids = np.stack(list(faces.values()))
    p = state.uv[:, ids]
    a = p.reshape(2, -1, 2)
    b = np.roll(p, -1, axis=2).reshape(2, -1, 2)
    edge = b-a
    length = np.linalg.norm(edge, axis=-1)
    need(length.min() > 1.e-3, "grazing_face")
    n = edge[..., [1, 0]]*[-1., 1.]/length[..., None]
    center = np.repeat(p.mean(2), 4, 1)
    n *= np.sign(np.sum((center-a)*n, -1, keepdims=True))
    points = pixels.reshape(2, -1, 2)
    d = points@n.swapaxes(-2, -1)-np.sum(a*n, -1)[:, None]
    z = (d/sigma).reshape(2, points.shape[1], len(ids), 4)
    cdf = ndtr(z)
    prob = np.prod(cdf, -1)
    total = prob.sum(-1, keepdims=True)
    norm = np.maximum(1., total)
    scaled = prob/norm
    mask = np.concatenate([scaled, np.maximum(0., 1.-total)], -1)
    mask = mask.reshape(-1, pixels.shape[2], len(ids)+1)
    if not linearize:
        return mask, None

    # The projection fraction along the edge differentiates its direction.
    v = edge/length[..., None]**2
    fraction = points@v.swapaxes(-2, -1)-np.sum(a*v, -1)[:, None]
    ga = state.du[:, ids]
    gb = np.roll(ga, -1, axis=2)
    normals = n.reshape(2, len(ids), 4, 2)
    da = -np.einsum("efij,efijd->efid", normals, ga)
    ds = -np.einsum("efij,efijd->efid", normals, gb-ga)
    weight = np.exp(-.5*z*z)/(sigma*SQRT_TWO_PI)*prob[..., None]/np.maximum(cdf, 1.e-30)
    grad = np.einsum("exfi,efid->exfd", weight, da)
    grad += np.einsum("exfi,efid->exfd", weight*fraction.reshape(z.shape), ds)
    grad -= scaled[..., None]*np.where(total[..., None] > 1., grad.sum(2, keepdims=True), 0.)
    grad /= norm[..., None]
    grad = np.concatenate([grad, -grad.sum(2, keepdims=True)], 2)
    return mask, grad.reshape(*mask.shape, 9)


def profile(mask, deriv, grey, sigma, grouping):
    """Eliminate nuisance surface intensities before computing observability.

    One physical strip contributes at most its pixel likelihood divided by
    its width. The scalar robust weight prevents a texture-filled patch from
    asking the geometry to synthesize a printed pattern or a cast shadow.
    """
    # Nuisance ridge in code units, centred on the patch median. It keeps an
    # invisible surface finite but never adds a direct shape prior.
    middle = np.median(grey, axis=1, keepdims=True)
    y = grey-middle
    inv = 1./sigma[:, None]**2
    ridge = np.eye(mask.shape[-1])*1.e-4
    w = np.ones_like(y)
    for _ in range(3):
        mt = mask.swapaxes(1, 2)*w[:, None, :]
        lhs = mt@mask+ridge
        beta = np.linalg.solve(lhs, mt@y[..., None])[..., 0]
        beta = np.clip(beta+middle, 0., 255.)-middle
        residual = (mask@beta[..., None])[..., 0]-y
        rad = np.sqrt(1.+inv*(residual/2.)**2)
        w = 1./rad
    loss = 4.*(rad-1.)
    block_scale = np.sqrt(1.+2.*loss.mean(1))
    block = (block_scale-1.)*y.shape[1]/WIDTH
    if deriv is None:
        return Terms(block, None, None, grouping)
    # Schur complement of the per-patch albedo fit.
    j = np.einsum("mpfd,mf->mpd", deriv, beta)
    proj = np.linalg.solve(lhs, mt@j)
    reduced = j-mask@proj
    wt = w*inv/block_scale[:, None]/WIDTH
    jw = reduced.swapaxes(1, 2)*wt[:, None]
    h = jw@reduced
    g = (jw@residual[..., None])[..., 0]
    return Terms(block, h, g, grouping)


@dataclass
class Image:
    pixels: np.ndarray
    groups: np.ndarray
    faces: dict
    part: np.ndarray
    noise: np.ndarray

    @classmethod
    def read(cls, frames, initial, faces):
        xy, group = probes(initial)
        samples = []
        for p, key in zip(xy, ("left", "right"), strict=True):
            x, y = p[..., 0], p[..., 1]
            data = np.array([f[key][y, x] for f in frames], float)
            samples.append(data.reshape(2, 4, len(group), -1).mean(1))
        a, b = np.concatenate(samples, axis=1)
        grey = .5*(a+b)
        # Keep a sensor floor and limit the leverage of a high contrast
        # discontinuity whose PSF and exact subpixel phase are unknown.
        random = .5*1.4826*np.median(abs(a-b), axis=1)
        contrast = np.ptp(np.percentile(grey, [10., 90.], axis=1), axis=0)
        noise = np.maximum(1., np.hypot(random, contrast/WIDTH))
        return cls(xy, np.tile(group, 2), faces, np.stack([grey, a, b]), noise)

    def evaluate(self, state, *, part=0, blur=1., linearize=True):
        mask, deriv = coverage(state, self.faces, self.pixels, blur, linearize)
        return profile(mask, deriv, self.part[part], self.noise, self.groups)
