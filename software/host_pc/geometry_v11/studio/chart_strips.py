"""Current-frame radius-five edge probes for survey refits and post checks.

Identical observations to field_lab.panel.scan with identity chart rotation.
Batch the optical sampling only. Preserve individual ranks and fits in their
original order, including the first failed edge. No state crosses exposures.
"""
import cv2
import numpy as np

from .. import field_edges
from ..panels import need


def _edge(line, coords, delta, quality, expected, low, high, axis, side):
    """Keep panel.scan's order, peak rule, individual bands and IRLS systems."""
    prior = coords-expected
    inner = np.maximum(-side*prior, 0.)
    rank = quality/(1.+(prior/5.)**2+(inner/4.)**2)
    peaks = field_edges.peak_list(rank, coords, (abs(prior) <= 5.) & (quality > .18), 2., 4)
    need(peaks, "weak_optical_border")
    x, strength = peaks[0]
    need(len(peaks) < 2 or peaks[1][1] < .90*strength, "ambiguous_border")
    band = abs(coords-x) < 2.5
    weights = np.minimum(abs(delta[:, band]), 40.)**2
    mass = weights.sum(1)
    support = mass > 42.
    need(support.mean() >= .42 and np.ptp(line[support]) > .5*(high-low), "unpaired_border")
    location = weights[support]@coords[band]/mass[support]
    points = line[support]-.5*(high+low)
    weights = np.minimum(1., np.sqrt(mass[support])/30.)
    direction = np.column_stack([np.ones_like(points), points])
    w = weights.copy()
    for _ in range(3):
        weighted = direction.T*w
        params = np.linalg.solve(weighted@direction, weighted@location)
        w = weights/np.hypot(1., (location-direction@params)/.7)
    return (float(params[0]), float(params[1])*(1. if axis else -1.),
            float(w.sum()*np.var(points)), float(strength))


def scans(data, cam, patch, lo, hi, *, posts=False):
    """Batch independent radius-five strips. The two eyes share vertical rays.

    Only parallel fronts in the local chart are batched. Do not merge the
    spans from the later rim scan: they depend on the newly fitted posts.
    """
    count = 2 if posts else 4
    steps = np.arange(-8., 8.01, .5)
    strips = np.empty((count, 55, len(steps), 2))
    rows = []
    for axis in range(count//2):
        other = 1-axis
        low, high = lo[other], hi[other]
        line = np.linspace(low, high, 63)[4:-4]
        for side, expected in ((-1, lo[axis]), (1, hi[axis])):
            k = len(rows)
            t = expected+steps
            strips[k, :, :, axis] = t
            strips[k, :, :, other] = line[:, None]
            rows.append((line, t[3:-3], expected, low, high, axis, side))
    world = patch.center+patch.scale*strips@(patch.basis@np.eye(2)).T
    x, y, z = world.reshape(-1, len(steps), 3).transpose(2, 0, 1)
    # Match p.project's double-precision subtraction, division, product
    # and offset before the original float32 remap coordinates.
    v = (y/z*cam["fy"]+cam["cy"]).astype("f")
    gradients = []
    for eye, image in enumerate(data[:2]):
        u = ((x-cam["baseline_mm"]*eye)/z*cam["fx"]+(cam["cx"]-eye*cam["d_cx"])).astype("f")
        gray = cv2.remap(image, u, v, cv2.INTER_LINEAR).astype("f")
        valid = (u >= 1.) & (u < image.shape[1]-2.) & (v >= 1.) & (v < image.shape[0]-2.)
        gradients.append((gray[:, 6:]-gray[:, :-6])*valid[:, 6:]*valid[:, :-6])
    a, b = gradients
    delta = (np.sign(a)*np.minimum(abs(a), abs(b))*(a*b > 0.)).reshape(count, 55, -1)
    quality = np.maximum.reduce([np.clip(delta*s/24., 0., 1.).mean(1) for s in (-1., 1.)])
    return [_edge(line, coords, delta[i], quality[i], *rest)
            for i, (line, coords, *rest) in enumerate(rows)]
