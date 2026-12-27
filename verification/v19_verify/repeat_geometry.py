"""Fuse postures using measured spans, unsigned axis cosines and ranges only."""
import numpy as np


def weighted(visits):
    """Projected leverage with correlated errors. The common side cancels."""
    sizes = np.array([m.spans for m in visits])
    rays = np.array([m.facing for m in visits])
    z = np.array([m.distance for m in visits])
    weight = np.sqrt(np.maximum(0., 1.-rays*rays))/z[:, None]
    denom = weight.sum(axis=0)
    if np.any(denom <= 0.):
        raise ValueError("unsupported_span")
    return (weight*sizes).sum(axis=0)/denom


def information(visits, baseline):
    """Weak perspective information for a cuboid with uncertain orientation.

    Fit the uncertainty of the six entries of the projected three-axis frame.
    Each direction contributes two image components. Eliminate the three small
    rotations and common fractional range change, using stereo as a scale
    observation. Assume equal pixel noise in all strokes and common disparity.
    """
    blocks, free = [], []
    for v in visits:
        n = np.asarray(v.facing)
        P = np.eye(3)-np.outer(n, n)
        terms = []
        for i,a in enumerate(np.eye(3)):
            j = np.zeros((3,7))
            j[:,i] = a
            j[:,3:6] = np.cross(np.eye(3), a).T
            j[:,6] = -a
            terms.append(P@j*(v.spans[i]/v.distance))
        prior = np.zeros((1,7))
        prior[0,-1] = baseline/v.distance
        A = np.vstack([*terms, prior])
        E, U = A[:,:3], A[:,3:]
        R = E-U@np.linalg.lstsq(U, E, rcond=None)[0]
        blocks.append(R)
        free.append(R@np.log(v.spans))
    answer, _, rank, _ = np.linalg.lstsq(np.vstack(blocks), np.hstack(free), rcond=None)
    if rank != 3:
        raise ValueError("rank_deficient")
    return np.exp(answer)
