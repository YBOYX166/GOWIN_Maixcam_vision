"""A local 3D remeasurement for an already detected *stationary* parcel.

A burst initializes visibility and search windows. The returned estimate is
fitted to NEW binocular edges and NEW left Q6 samples every time. No previous
output, time averaging, size lookup or monocular depth enters the fit.
"""
import cv2
import numpy as np
from udp_contest_v9 import reliable
from .. import panels, measure
from ..panels import need
from . import lines


class Shape:
    """Parametrize subpixel motions and rotations, using a single metric scale."""
    def __init__(self, corners, cam):
        self.axis, self.length = lines.basis(corners)
        self.center = corners.mean(0)
        self.scale = self.center[2]/cam["fx"]
        self.angle = self.scale/np.linalg.norm(self.length)
        self.d = cam["fx"]*cam["baseline_mm"]/self.center[2]

    def vertices(self, x):
        rotation = cv2.Rodrigues(x[3:6]*self.angle)[0]
        axes = (self.axis@rotation.T)*(self.length+self.scale*x[6:])[:, None]
        center = self.center+np.array([x[0], x[1], 0.])*self.scale
        return (center+(lines.COEFFICIENTS-.5)@axes)*(1.+x[2]/self.d)


def look(img, x, y):
    return cv2.remap(img, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class Stroke:
    """Cross-sections of approved line segments. Both eyes must agree anew."""
    def __init__(self, eyes, start, cam):
        seg = lines.extract(eyes, start, cam, 3.25)
        self.segments = seg
        i, j = seg.edges.T
        view = lines.projection(start, cam)
        tangent = view[:, j]-view[:, i]
        self.normal = (tangent[:, :, [1, 0]]*[-1., 1.] /
                       np.maximum(1., np.linalg.norm(tangent, axis=2, keepdims=True)))
        self.t = np.arange(-3.5, 3.51, .5)
        locus = seg.target[:, :, None, :]+self.t[:, None]*self.normal[:, :, None, :]
        self.maps = [(p[..., 0].astype("f"), p[..., 1].astype("f")) for p in locus]
        self.pos = (self.t[:-4]+self.t[4:])*.5
        signal = self.read(eyes)
        direction = np.sign(signal[:, :, 3:-3].mean((0, 2)))
        self.sign = direction[None, :, None]
        self.contrast = np.maximum(0., signal*self.sign).max(-1).min(0)
        pairs, self.which, self.counts = np.unique(seg.edges, axis=0, return_inverse=True, return_counts=True)
        self.which = self.which.ravel()
        self.line_count = len(pairs)
        need(self.line_count >= 4, "insufficient_edges")
        self.predicted = seg.distance(view)
        self.weights = .5/seg.spread**2

    def read(self, eyes):
        values = np.array([look(v, *m) for v, m in zip(eyes, self.maps, strict=True)], float)
        return values[:, :, 4:]-values[:, :, :-4]

    def measure(self, eyes):
        signal = self.read(eyes)*self.sign
        energy = np.maximum(0., signal)**2
        shift = (energy@self.pos)/np.maximum(1.e-6, energy.sum(-1))
        paired = signal.min(0).max(1)
        match = ((paired > np.maximum(4., .28*self.contrast)) &
                 (abs(shift[0]-shift[1]) <= 1.25) & (abs(shift).max(0) <= 1.9))
        votes = np.bincount(self.which[match], minlength=self.line_count)
        present = (votes >= np.maximum(4, self.counts*.48))
        need(match.mean() > .63 and present.sum() >= max(4, self.line_count-1),
             "lost_binocular_edges")
        # Positive shift points to the same side as Lines.distance.
        residual = self.predicted+shift
        weights = self.weights*match*np.minimum(1., np.maximum(0., paired)/14.)
        return residual.ravel(), np.tile(weights, 2), int(present.sum())


class Patches:
    """Uniform, embedded probes. No depth interpolation or filling across a face."""
    def __init__(self, chart, start, q, stable, family, *, sampler=None):
        cam = chart.cam
        self.fb = cam["fx"]*cam["baseline_mm"]
        self.cx_delta = cam["d_cx"]
        normal, _ = lines.basis(start)
        views = lines.facing(start, cam)
        self.indices = np.where(views[1], lines.BITS, 0)
        left = panels.project(start, cam)
        probes = []
        self.supported = []
        for k, bit in enumerate(lines.BITS):
            if not views[:, k].any():
                continue
            a, b = lines.BITS[lines.BITS != bit]
            index = self.indices[k]
            quad = left[index+np.array([0, a, a+b, b])]
            dist = start[index]@normal[k]
            if abs(dist) < .5:
                continue
            patch = np.zeros(q.shape, "u1")
            cv2.fillConvexPoly(patch, np.rint(quad*32.).astype("i"), 1, shift=5)
            margin = cv2.distanceTransform(patch, cv2.DIST_L2, 3)
            if margin.max() < 3.:
                continue
            y, x = np.nonzero((margin >= min(7., max(2., .45*margin.max()))) & stable)
            if len(x) < 12:
                continue
            pred = self.fb*(panels.rays(np.c_[x, y], cam)@normal[k])/dist
            accept = abs(pred+self.cx_delta-q[y, x]/64.) < .8
            if accept.sum() < max(12., .39*len(x)):
                continue
            # Distribute the probes along the whole face even on a close object.
            take = np.flatnonzero(accept)
            if sampler is None:
                ids = take[np.rint(np.linspace(0, len(take)-1, min(600, len(take)))).astype(int)]
            else:
                # An alternative anchor distribution cannot enlarge the
                # candidate mask or silently lower the witness count.
                need(family == "facets", "open_preview_only")
                # Keep original coordinates private when validating an
                # experimental distribution, even if its workspace mutates.
                ids = np.asarray(sampler(x.copy(), y.copy(), take.copy()))
                need(ids.shape == (min(600, len(take)),) and ids.dtype.kind in "iu"
                     and (ids >= 0).all() and (ids < len(x)).all()
                     and (ids[1:] > ids[:-1]).all() and accept[ids].all(),
                     "invalid_probe_address")
            probes.append(np.c_[x[ids], y[ids], np.full(len(ids), k)])
            self.supported.append(k)
        if family == "top":
            need(0 in self.supported and len(self.supported) >= 2, "no_roof_range")
        else:
            need(1 in self.supported and 2 in self.supported, "missing_wall_range")
        self.x, self.y, self.ids = np.vstack(probes).T.astype(int)
        self.rays = panels.rays(np.c_[self.x, self.y], cam)
        self.by_face = [np.flatnonzero(self.ids == tag) for tag in self.supported]
        # Test support throughout each footprint. A smaller object at the
        # same range can agree at the bottom and still leave the top empty.
        self.regions = [[chunk for axis in (self.x, self.y)
                         for chunk in np.array_split(face[np.argsort(axis[face])], 4)]
                        for face in self.by_face]
        self.seed = self.predict(start)
        self.reference = q[self.y, self.x].astype(float)/64.

    def predict(self, corners):
        normals, _ = lines.basis(corners)
        dist = np.einsum("ij,ij->i", normals, corners[self.indices])
        need(np.all(abs(dist[self.supported]) > .25), "unobservable_surface")
        factors = self.fb/np.where(abs(dist) > .25, dist, 1.)
        return np.einsum("ij,ij->i", self.rays, (normals*factors[:, None])[self.ids])+self.cx_delta

    def measure(self, q, c):
        code, mask = q[self.y, self.x], c[self.y, self.x]
        strong = reliable(code, mask) & ((mask & 192) == 192)
        residual = self.seed-code.astype(float)/64.
        ok = strong & (abs(residual) < .78)
        weights = np.zeros_like(residual)
        counts = []
        for face, bands in zip(self.by_face, self.regions, strict=True):
            ids = face[ok[face]]
            if (len(ids) < max(8, .19*len(face), .52*strong[face].sum()) or
                    any(ok[group].sum() < max(1., .15*len(group)) for group in bands)):
                counts.append(0)
                continue
            e = residual[ids]
            med = np.median(e)
            sigma = max(.10, np.median(abs(e-med))*1.4826)
            # Glancing surfaces have systematic window bias. Verify the change
            # independently, but use uncorrected current observations in the fit.
            drift = np.median(abs(code[ids]/64.-self.reference[ids]))
            if abs(med) >= .5 or sigma >= .50 or drift > .24:
                counts.append(0)
                continue
            weights[ids] = min(.25, 30./len(ids))/(sigma*sigma+med*med)
            counts.append(len(ids))
        need(np.count_nonzero(counts) >= 2, "lost_second_surface")
        return residual, weights, counts


class Signature:
    """Sparse appearance veto in both eyes, scoped to the parcel, never persisted."""
    def __init__(self, eyes, start, cam):
        views = lines.projection(start, cam)
        self.bank = []
        for eye, xy in zip(eyes, views, strict=True):
            patch = np.zeros(eye.shape, "u1")
            hull = cv2.convexHull(xy.astype("f"))
            cv2.fillConvexPoly(patch, np.rint(hull*16).astype("i"), 1, shift=4)
            y, x = np.nonzero(patch)
            need(len(x) > 150., "footprint_too_small")
            idx = np.rint(np.linspace(0, len(x)-1, min(1400, len(x)))).astype(int)
            pos = y[idx], x[idx]
            self.bank.append((pos, eye[pos].astype("f")))

    def check(self, eyes):
        movement = 0.
        for current, (pos, ref) in zip(eyes, self.bank, strict=True):
            delta = current[pos].astype("f")-ref
            offset = float(np.median(delta))
            error = abs(delta-offset)
            need(abs(offset) <= 32. and np.mean(error > 22.) <= .065, "different_surface")
            movement = max(movement, float(np.mean(np.minimum(error, 25.))))
        need(movement < 6., "changed_surface")
        return movement


class Refit:
    def __init__(self, chart, eyes, q, stable, box, *, sampler=None):
        self.cam = dict(chart.cam)
        self.family = box["method"]
        need(self.family in ("top", "walls", "facets"), "unsupported_method")
        self.start = np.asarray(box["corners"], float)
        measure.geometry(box["dims"], self.start, chart.cam, box["xyz"])
        self.model = Shape(self.start, chart.cam)
        self.signature = Signature(eyes, self.start, self.cam)
        self.edges = Stroke(eyes, self.start, self.cam)
        self.patch = Patches(chart, self.start, q, stable, self.family, sampler=sampler)

        def value(x):
            current = self.model.vertices(x)
            dist = self.edges.segments.distance(lines.projection(current, self.cam))
            return np.concatenate([dist.ravel(), self.patch.predict(current)])
        # Only one linearization. Never use this solution as the next origin.
        eps = np.eye(9)*.01
        self.jac = np.stack([(value(dx)-value(-dx))/.02 for dx in eps], axis=1)
        self.reg = np.diag(1./np.array([1., 1., .12, 1.1, 1.1, 1.1, 1.8, 1.8, 1.8])**2)
        self.soft = np.r_[np.full(self.edges.predicted.size, .64),
                          np.full(len(self.patch.ids), .18)]
        self.nominal = lines.projection(self.start, self.cam)

    def update(self, eyes, q, c):
        """Failure raises ValueError. No geometry survives a failed challenge."""
        motion = self.signature.check(eyes)
        boundary, left_weight, lines_ok = self.edges.measure(eyes)
        surface, right_weight, counts = self.patch.measure(q, c)
        weights = np.concatenate([left_weight, right_weight])
        residual = np.concatenate([boundary, surface])
        delta = np.zeros(9)
        for _ in range(3):
            err = residual+self.jac@delta
            robust = weights/np.sqrt(1.+(err/self.soft)**2)
            jtw = self.jac.T*robust
            delta = np.linalg.solve(jtw@self.jac+self.reg, -jtw@residual)
        need(abs(delta[2]) < .31 and np.max(abs(delta[6:])) < 3., "outside_local_range")
        corners = self.model.vertices(delta)
        projected = lines.projection(corners, self.cam)
        shift = np.max(np.linalg.norm(projected-self.nominal, axis=2))
        need(shift < 2.8, "moving_box")
        fit = self.jac@delta+residual
        assert len(fit) == len(weights)
        split = boundary.size
        native = np.median(abs(fit[split:][right_weight > 0]))
        edge = np.median(abs(fit[:split][left_weight > 0]))
        need(native < .30 and edge < .82, "poor_current_fit")
        dims = lines.basis(corners)[1]
        box = measure.geometry(dims[[1, 2, 0]], corners, self.cam)
        return dict(box, method=self.family, fresh=True,
                    evidence=dict(measured=counts, lines=lines_ok, native_px=float(native),
                                  contour_px=float(edge), shift_px=float(shift),
                                  appearance=float(motion)))
