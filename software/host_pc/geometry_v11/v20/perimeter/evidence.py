"""Spatially balanced FPGA measurements and optional printed directions."""
from dataclasses import dataclass

import cv2
import numpy as np

from ...joint import lines
from ...panels import need


@dataclass(frozen=True)
class Patch:
    index: np.ndarray
    ray: np.ndarray
    code: np.ndarray
    weight: np.ndarray


def _faces(pose):
    xyz = pose.points()
    facing = lines.facing(xyz, pose.cam)
    for side, axis in zip(*np.nonzero(facing), strict=True):
        start = int(lines.BITS[axis]*side)
        a, b = lines.BITS[lines.BITS != lines.BITS[axis]]
        yield start, int(axis), start+np.array([0, a, a+b, b])


def _region(points):
    origin = np.floor(points.min(0)).astype(int)-1
    w, h = np.ceil(points.max(0)).astype(int)-origin+2
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, np.rint((points-origin)*16.).astype("i"), 1, shift=4)
    return origin, cv2.distanceTransform(mask, cv2.DIST_L2, 3)


def sample(scene, pose):
    xyz = pose.points()
    uv = lines.projection(xyz, pose.cam)[0]
    origins = np.zeros(3, int)
    data, codes, weights = [], [], []
    for k, axis, face in _faces(pose):
        origins[axis] = k
        start, distance = _region(uv[face])
        if distance.max() < 3.:
            continue
        x, y = (scene.uv-start).T
        inside = np.flatnonzero((x >= 0) & (y >= 0) & (x < distance.shape[1]) & (y < distance.shape[0]))
        guard = min(8., max(3., distance.max()*.55))
        inside = inside[distance[y[inside], x[inside]] >= guard]
        if len(inside) < 10:
            continue
        rays = scene.rays[inside]
        n = pose.axes[axis]
        normal_dist = xyz[k]@n
        if abs(normal_dist) < 1.:
            continue
        expected = scene.fb*(rays@n)/normal_dist
        code = scene.code[inside]
        # A full interior substantially displaced from the putative surface
        # may not pull the fit across a foreground gap.
        if np.median(abs(expected-code)) > 1.25:
            continue
        tiles, inv, counts = np.unique(scene.uv[inside]//12, axis=0,
                                       return_inverse=True, return_counts=True)
        if len(tiles) < 3:
            continue
        factor = min(1., len(tiles)/12.)*6./len(tiles)
        weights.append(factor/counts[inv.ravel()])
        data.append(np.column_stack((rays, np.full(len(inside), axis))))
        codes.append(code)
    need(len(data) >= 2, "insufficient_native_surfaces")
    return Patch(origins, np.concatenate(data), np.concatenate(codes), np.concatenate(weights))


@dataclass(frozen=True)
class Directions:
    axis: np.ndarray
    normal: np.ndarray
    camera: np.ndarray
    weight: np.ndarray

    def system(self, pose, d_axes):
        # A line on the box face is parallel to a side in object coordinates.
        # Its unknown origin drops out of the point-at-infinity equation.
        dirs = pose.axes[self.axis]
        uv = np.einsum("ijk,ik->ij", self.camera, dirs)
        scale = np.maximum(1.e-6, np.linalg.norm(uv, axis=1))
        course = uv/scale[:, None]
        err = (course*self.normal).sum(1)
        e = (self.normal-err[:, None]*course)/scale[:, None]
        jac = np.zeros((len(err), 9))
        jac[:, 3:6] = np.einsum("ij,ijk,ikm->im", e, self.camera, d_axes[self.axis])
        return err, jac, self.weight


def printing(scene, pose):
    """Parallel interior strokes constrain direction, never thickness or depth.

    Reject unpaired and weakly textured orientation groups. A face need
    not carry any text. Both eyes independently vote on the same direction.
    """
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    uv = lines.projection(pose.points(), pose.cam)
    cam = pose.cam
    tracks = []
    for _, fixed, face in _faces(pose):
        for eye in (0, 1):
            (x, y), distance = _region(uv[eye, face])
            if distance.max() < 12.:
                continue
            h, w = distance.shape
            crop = np.rint(scene.eyes[eye][y:y+h, x:x+w]).astype("u1")
            out = detector.detect(crop)[0]
            if out is None:
                continue
            segments = out.reshape(-1, 2, 2)
            index = segments.astype(int)
            support = distance[index[:, :, 1], index[:, :, 0]].min(1)
            delta = segments[:, 1]-segments[:, 0]
            lengths = np.linalg.norm(delta, axis=1)
            for j in np.flatnonzero((support > 5.) & (lengths > 12.)):
                a, b = segments[j].mean(0)+[x, y]
                matrix = np.array([[cam["fx"], 0., cam["cx"]-eye*cam["d_cx"]-a],
                                   [0., cam["fy"], cam["cy"]-b]])
                normal = delta[j, [1, 0]]*[-1., 1.]/lengths[j]
                dirs = pose.axes@matrix.T
                mag = np.linalg.norm(dirs, axis=1)
                err = abs(dirs@normal)/np.maximum(mag, 1.e-9)
                ok = np.flatnonzero((err < .105) & (mag > .32*cam["fx"]) & (np.arange(3) != fixed))
                if len(ok) == 1:
                    tracks.append((int(ok[0]), eye, float(lengths[j]), normal, matrix))
    accepted, weights = [], []
    for axis in range(3):
        groups = [sorted((t for t in tracks if t[0] == axis and t[1] == eye),
                         key=lambda t: -t[2])[:12] for eye in (0, 1)]
        if min(map(len, groups)) < 2:
            continue
        for group in groups:
            accepted.extend(group)
            sizes = np.array([min(100., t[2]) for t in group])
            weights.extend(1.5*sizes/sizes.sum())
    if not accepted:
        return None
    return Directions(np.array([t[0] for t in accepted]), np.stack([t[3] for t in accepted]),
                      np.stack([t[4] for t in accepted]), np.array(weights))
