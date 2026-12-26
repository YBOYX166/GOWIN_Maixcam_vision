"""Native Q6 likelihood, with separate per-plane common measurement errors."""
from dataclasses import dataclass

import cv2
import numpy as np

from geometry_v11.panels import need
from posefit_rays import Terms

KERNEL = np.ones((11, 11), dtype="u1")
CODE = 1./64.


def mad(values):
    return 1.4826*np.median(abs(values-np.median(values)))


def sil(uv):
    contour = cv2.convexHull(np.rint(32.*uv).astype(np.int32))
    image = np.zeros((480, 640), dtype=np.uint8)
    cv2.fillConvexPoly(image, contour, 1, shift=5)
    return image


def interior(uv, region):
    """Never give a nominal edge or its 11x11 window to two different planes."""
    raw = np.stack([sil(eye) for eye in uv[:, region]])
    return np.stack([cv2.erode(a, KERNEL, borderValue=0) for a in raw]).astype(bool)


def context(uv):
    """Exterior near the projected body. A wall behind the parcel is not floor."""
    out = []
    for eye in uv:
        solid = sil(eye)
        delta = cv2.distanceTransform(1-solid, cv2.DIST_C, 3)
        # Start a full correlation footprint outside the silhouette. The
        # outer radius grows with the measured hull, never a distance tier.
        radius = max(2*len(KERNEL), .5*np.linalg.norm(np.ptp(eye, axis=0)))
        out.append((delta >= len(KERNEL)) & (delta <= radius))
    return np.stack(out)


def same_support(good, x, y, q):
    right = x[None, :]-q
    lo, hi = np.floor(right).astype(int), np.ceil(right).astype(int)
    return (good[0, y, x] & ((lo >= 0) & (hi < 640) & good[1, y, lo.clip(0, 639)] &
                            good[1, y, hi.clip(0, 639)]).all(0))


def reduce_cells(x, y, residual):
    """Pick one actual Q6 ray closest to its tile's robust median residual."""
    code = (y//11)*640+(x//11)
    if not len(code):
        return np.empty(0, dtype=int)
    order = np.lexsort((residual, code))
    _, start, count = np.unique(code[order], return_index=True, return_counts=True)
    ids = order[start+count//2][count >= 3]
    # Never increase a plane's apparent certainty with a huge foreground.
    if len(ids) > 144:
        ids = ids[np.floor((np.arange(144)+.5)*len(ids)/144).astype(int)]
    return ids


def precision(rays, samples, guess):
    """Estimate stripe noise without treating a wrong plane slope as white noise."""
    delta = samples[0]-guess
    if len(rays) >= 8 and np.linalg.matrix_rank(rays) == 3:
        w = np.ones(len(rays))
        for _ in range(3):
            c = np.linalg.lstsq(w[:, None]*rays, w*delta, rcond=None)[0]
            residual = delta-rays@c
            w = 1./np.sqrt(np.hypot(1., residual/max(CODE, mad(residual))))
    else:
        residual = delta
    within = max(CODE, mad(residual))
    temporal = mad(.5*(samples[1]-samples[2]))
    # Neighboring cells share matching and calibration biases. Profile
    # a common mode with at least one native code of uncertainty.
    shared = max(CODE, np.sqrt(max(0., within**2-temporal**2)))
    return float(np.hypot(within, temporal)), float(shared)


def profile(error, jac, sigma, tau, region):
    """Schur elimination of a sensor offset shared across a plane.

    The offset is never applied to the input. A high confidence plane
    constrains its slope even when its absolute offset is uncertain.
    """
    shift = np.average(error, weights=sigma**-2)
    for _ in range(4):
        rad = np.hypot(1., (error-shift)/(2.*sigma))
        w = 1./(rad*sigma**2)
        total = w.sum()+1./tau**2
        shift = float(w@error/total)
    e = error-shift
    loss = 4.*(np.hypot(1., e/(2.*sigma))-1.).sum()+.5*(shift/tau)**2
    t = w@jac
    h = (jac.T*w)@jac-np.outer(t, t)/total
    g = jac.T@(w*e)
    return float(loss), h, g, region


@dataclass
class Native:
    faces: dict
    x: np.ndarray
    y: np.ndarray
    rays: np.ndarray
    codes: np.ndarray
    labels: np.ndarray
    sigma: np.ndarray
    tau: np.ndarray
    groups: list
    check: dict

    @classmethod
    def read(cls, ev, chart, initial, faces):
        cam = chart.cam
        store = []
        proof = {}
        masks = {k:interior(initial.uv, region) for k, region in faces.items()}
        masks[3] = context(initial.uv)
        reliable = ev.observed[1] & ev.pairs[1] & ev.pairs[2]
        for k, good in masks.items():
            y, x = np.nonzero(reliable & good[0])
            q = ev.med[:, y, x].astype(float)/64.
            keep = same_support(good, x, y, q)
            x, y, q = x[keep], y[keep], q[:, keep]-cam["d_cx"]
            if not len(x):
                continue
            rays = np.column_stack([(x-cam["cx"])/cam["fx"], (y-cam["cy"])/cam["fy"], np.ones(len(x))])
            fb = cam["fx"]*cam["baseline_mm"]
            if k == 3:
                guess = -fb*(rays@chart.n)/chart.h
                # The support normal is only a nomination. Refine it from
                # actual native rays, robustly discarding other surfaces.
                ok = (guess > 0.) & (np.max(abs(q-guess), axis=0) <= .5)
                x, y, rays, q, guess = x[ok], y[ok], rays[ok], q[:, ok], guess[ok]
            else:
                n = initial.pose.axes[k]
                offset = initial.pts[faces[k][0]]@n
                need(abs(offset) > 1.e-6, "edge_on_plane")
                guess = fb*(rays@n)/offset
            ids = reduce_cells(x, y, q[0]-guess)
            if len(ids) < 3:
                continue
            x, y, rays, q, guess = x[ids], y[ids], rays[ids], q[:, ids], guess[ids]
            sigma, tau = precision(rays, q, guess)
            proof[str(k)] = dict(cells=len(x), scatter=sigma, common=tau)
            store.append((x, y, rays, q.T, np.full(len(ids), k), np.full(len(ids), sigma),
                          np.full(len(ids), tau)))
        need("3" in proof, "no_measured_floor_context")
        need(len(store) >= 3, "few_native_surfaces")
        x, y, rays, codes, labels, sigma, tau = [np.concatenate(v) for v in zip(*store, strict=True)]
        groups = [(int(k), np.where(labels == k)[0]) for k in np.unique(labels)]
        return cls(faces, x, y, rays, codes.T, labels, sigma, tau, groups, proof)

    def evaluate(self, state, *, part=0, split=None):
        predicted, grad = state.planes(self.faces, self.rays, self.labels)
        delta = predicted-self.codes[part]
        rows = []
        for k, ids in self.groups:
            if split is not None:
                # Native comparisons split each physical plane spatially.
                ids = ids[split::2]
                if not len(ids):
                    continue
            rows.append(profile(delta[ids], grad[ids], self.sigma[ids], self.tau[ids[0]], 100+k))
        return Terms(*(np.asarray(a) for a in zip(*rows, strict=True)))

    def retained(self, state):
        """Recheck the very same measured rays in both eyes after fitting."""
        q = self.codes+state.pose.cam["d_cx"]
        counts = {}
        for k, ids in self.groups:
            good = context(state.uv) if k == 3 else interior(state.uv, self.faces[k])
            ok = same_support(good, self.x[ids], self.y[ids], q[:, ids])
            counts[str(k)] = int(ok.sum())
            need(ok.sum() >= 3 and ok.mean() >= .5, "lost_native_face_support")
        return counts
