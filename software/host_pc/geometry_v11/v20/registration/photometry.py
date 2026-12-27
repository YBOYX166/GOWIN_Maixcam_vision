"""Direct multi-camera residuals in physical panel coordinates.

A point on a printed panel is sampled at a fixed *metric fraction* in
every camera and visit. No rectified patch or homography is treated as
a separate source of depth. The Jacobian differentiates the projection,
the native bilinear sampler and the tile brightness normalization.
"""
from dataclasses import dataclass
import cv2
import numpy as np

from ...joint import lines
from ...optics import projective
from ...panels import need
from .faces import Local, panels

# Fixed interior, not the box silhouette. Each local group has 4x4
# samples. Saturated, flat and decorrelated groups get no vote.
CELLS = 6
SAMPLES = 4


def _weights():
    y, x, t, s = np.mgrid[:CELLS, :CELLS, :SAMPLES, :SAMPLES].reshape(4, -1)
    u = .10 + .80*(x+(s+.5)/SAMPLES)/CELLS
    v = .10 + .80*(y+(t+.5)/SAMPLES)/CELLS
    return np.column_stack(((1.-u)*(1.-v), u*(1.-v), u*v, (1.-u)*v))


STENCIL = _weights()
PER = SAMPLES**2


def lifting(pose, order):
    """d(local 9-DOF step) / d(center x,y, disparity, rotation, three common mm)."""
    lift = np.eye(9)
    # A pure disparity step normally scales every vertex around the camera.
    # Cancel this apparent expansion so each side remains a physical length.
    lift[6:, 2] = pose.side / pose.cam["baseline_mm"]
    lift[6:, 6:] = np.eye(3)[:, order] / pose.displacement()
    return lift


def bilinear(image, points):
    """Continuous (no 1/32-px resampling quantizer) and its two partials."""
    h, w = image.shape
    need(np.all((points >= 0.) & (points < [w-1, h-1])), "print_outside_roi")
    x, y = points.T
    i, j = x.astype(int), y.astype(int)
    p, q = x-i, y-j
    a = image[j, i].astype(float)
    b, c = image[j, i+1]-a, image[j+1, i]-a
    d = image[j+1, i+1]-a-b-c
    value = a + b*p + c*q + d*p*q
    return value, np.column_stack((b+d*q, c+d*p))


def tiles(value, gradient=None):
    """Z-score per tile, analytically eliminating shared bias and positive gain."""
    data = value.reshape(-1, PER)
    centered = data-data.mean(axis=1, keepdims=True)
    # A smooth floor prevents a nearly uniform panel from being amplified.
    spread = np.sqrt(np.mean(centered**2, axis=1, keepdims=True)+2.**2)
    z = centered/spread
    if gradient is None:
        return z, spread[:, 0], None
    d = gradient.reshape(len(data), PER, -1)
    dz = (d-d.mean(1, keepdims=True)-z[..., None]*(z[..., None]*d).mean(1, keepdims=True))
    return z, spread[:, 0], (dz/spread[..., None]).reshape(len(value), -1)


@dataclass(frozen=True, repr=False)
class Sensor(Local):
    frame: int
    eye: int
    index: tuple
    origin: np.ndarray
    image: np.ndarray

    def read(self, pose, lift=None, cache=None):
        cache = {} if cache is None else cache
        ids = np.array(self.index)
        if lift is None:
            xyz = STENCIL @ pose.points()[ids]
            xy = lines.projection(xyz, pose.cam)[self.eye]
            return tiles(bilinear(self.image, xy-self.origin)[0])
        # Several panels share a pose. Both eyes and all blur scales of
        # the same panel use one 3-D projection in this iteration only.
        key = (self.frame, self.index)
        if key not in cache:
            if self.frame not in cache:
                cache[self.frame] = pose.differential()
            p, jac, _ = cache[self.frame]
            xyz = STENCIL @ p[ids]
            derivative = STENCIL @ (jac[ids] @ lift).reshape(4, -1)
            cache[key] = projective.optical(pose.cam, xyz, derivative.reshape(-1, 3, 9))
        uv, g = cache[key]
        value, slope = bilinear(self.image, uv[self.eye]-self.origin)
        return tiles(value, np.einsum("ij,ijk->ik", slope, g[self.eye]))


@dataclass(frozen=True, repr=False)
class Channel(Local):
    a: int
    b: int
    use: np.ndarray
    sigma: float
    gain: float
    stereo: bool


@dataclass(frozen=True, repr=False)
class Network(Local):
    sensors: tuple
    channels: tuple

    def energy(self, poses, lift=None, *, stereo=True, cross=True):
        """Individual robust losses and optional derivatives for normal equations."""
        values, cache = {}, {}
        for edge in self.channels:
            if not (stereo if edge.stereo else cross):
                continue
            for k in (edge.a, edge.b):
                if k not in values:
                    s = self.sensors[k]
                    values[k] = s.read(poses[s.frame], None if lift is None else lift[s.frame], cache)
            x, _, ja = values[edge.a]
            y, _, jb = values[edge.b]
            e = (x-y).ravel()
            radius = np.hypot(1., e/edge.sigma)
            weight = edge.use*edge.gain
            precision = weight/(radius*edge.sigma**2)
            score = weight @ (radius-1.)
            yield (self.sensors[edge.a].frame, self.sensors[edge.b].frame,
                   e, ja, jb, precision, float(score))


def build(visits, links, *, held=False, blur=.65):
    """For comparable optical bandwidth, smooth the larger projection more."""
    poses = tuple(v.pose for v in visits)
    proposals = []
    for i, p in enumerate(poses):
        visible = tuple(panels(p.points(),p.cam))
        for indices, _, _ in visible:
            proposals.append(((i, 0, indices), (i, 1, indices)))
    for first, second, match in links:
        for eye in (0, 1):
            proposals.append(((first, eye, match.first), (second, eye, match.second)))

    images, active, lookup, initial, supports = {}, [], {}, [], []

    def sensor(spec, sigma):
        i, eye, ids = spec
        key = (spec, sigma)
        if key not in lookup:
            v = visits[i]
            name = (i, eye, sigma)
            if name not in images:
                source = (v.held if held else v.fit)[eye]
                images[name] = cv2.GaussianBlur(source, (0, 0), sigma)
            sample = Sensor(i, eye, ids, v.origin, images[name])
            initial.append(sample.read(poses[i]))
            lookup[key] = len(active)
            active.append(sample)
        return lookup[key]

    for left, right in proposals:
        stereo = left[0] == right[0]
        length = []
        for i, eye, ids in (left, right):
            uv = lines.projection(poses[i].points()[list(ids)], poses[i].cam)[eye]
            length.append(np.sqrt(abs(cv2.contourArea(np.float32(uv)))))
        # Optical blur of approximately one source pixel. Comparing very
        # unequal projections at native Nyquist gives aliasing a false vote.
        sigma = [min(4., round(8*np.sqrt(max(blur**2, (1.+blur**2)*(w/min(length))**2-1.)))/8.)
                 for w in length]
        a, b = sensor(left, sigma[0]), sensor(right, sigma[1])
        x, sx, _ = initial[a]
        y, sy, _ = initial[b]
        score = np.mean(x*y, axis=1)
        use = (np.minimum(sx,sy) >= 4.) & (score >= (.4 if stereo else .25))
        if use.sum() < 4:
            continue
        # Cap one tile's weight by its physical area and the number of
        # alternate poses. Extra samples never multiply the baseline.
        pixels = (.8*min(length)/CELLS)**2
        independent = min(6., pixels/16.)
        gain = independent / (PER * (1 if stereo else (len(visits)-1)*2))
        supports.append(Channel(a, b, np.repeat(use, PER), .17 if stereo else .30, gain, stereo))
    return Network(tuple(active), tuple(supports))
