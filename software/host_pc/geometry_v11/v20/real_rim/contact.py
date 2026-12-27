"""A floor-contact estimator for one native stereo observation."""
from dataclasses import replace

import cv2
import numpy as np

from ...joint import lines
from ...optics import projective
from ...panels import need
from .. import hd_probe
from ..perimeter import contours, solve


def recenter(eyes, segment, stroke):
    """Correct a measured edge's phase without searching toward the proposal.

    Integrate signed light transitions about each *observed* line. A dark
    printed strip crossing an edge contributes an up and a down transition.
    Keep the old line when either eye cannot resolve one isolated transition.
    """
    coeff = stroke.equations
    distance = np.sum(segment * coeff[:, None, :2], axis=2) + coeff[:, None, 2]
    start = segment - coeff[:, None, :2] * distance[:, :, None]
    vec = start[:, 1] - start[:, 0]
    count = int(np.clip(np.linalg.norm(vec, axis=1).min()/2., 14, 64))
    t = np.linspace(-.38, .38, count)
    uv = start.mean(1)[:, None] + vec[:, None]*t[None, :, None]
    x = np.arange(-2.75, 2.76, .25)
    sample = uv[:, :, None] + coeff[:, None, None, :2]*x[None, None, :, None]
    signal = np.stack([
        cv2.remap(img, grid.astype(np.float32), None, cv2.INTER_LINEAR,
                  borderMode=cv2.BORDER_REPLICATE)
        for img, grid in zip(eyes, sample, strict=True)
    ]).astype(np.float64)
    grad = np.diff(signal, axis=2)
    center = .5*(x[1:] + x[:-1])
    jump = grad.sum(2)
    purity = abs(jump)/np.maximum(1., abs(grad).sum(2))
    # Monotonicity, dynamic range and agreement on the sign in both eyes.
    safe = ((purity >= .8) & (abs(jump) >= 14.)).all(0) & (jump[0]*jump[1] > 0.)
    signed = np.maximum(0., grad*np.sign(jump[:, :, None]))
    shift = (signed@center)/np.maximum(1., signed.sum(2))
    safe &= (abs(shift) <= 1.).all(0)
    if safe.sum() < max(7, .5*count) or np.ptp(t[safe]) < .48:
        return stroke
    X = np.column_stack((np.ones(count), t))
    equations = []
    motion = []
    for k in range(2):
        weight = safe.astype(float)
        for _ in range(4):
            coeffs = np.linalg.solve((X.T*weight)@X, (X.T*weight)@shift[k])
            residual = np.abs(X@coeffs - shift[k])
            weight = safe/np.maximum(1., residual/.20)
        ends = coeffs[0]+np.array([-.5, .5])*coeffs[1]
        if np.median(residual[safe]) > .30 or np.max(abs(ends)) > .8:
            return stroke
        motion.append(ends)
        new = start[k]+ends[:, None]*coeff[k, :2]
        line = np.cross(np.r_[new[0], 1.], np.r_[new[1], 1.])
        equations.append(line/np.linalg.norm(line[:2]))
    if np.max(abs(motion[0]-motion[1])) > .5:
        return stroke
    return replace(stroke, equations=np.array(equations))


def tangent(pose):
    """Map two in-plane shifts, yaw and three lengths to the 9-D tangent.

    All six inputs represent displacements in apparent px. The centre moves
    by half the change of height even if the projected base stays fixed.
    """
    z = pose.center[2]
    n = pose.axes[0]
    d = np.zeros((3, 6))
    d[:, :2] = pose.axes[1:].T
    d[:, 3] = .5*n
    R = np.zeros((9, 6))
    R[:2] = d[:2] - pose.center[:2, None]/z*d[2]
    R[2] = -pose.cam["baseline_mm"]/z*d[2]
    R[3:6, 2] = n*pose.displacement()/max(pose.side[1:])
    R[6:, 3:] = np.eye(3)
    R[6:] -= pose.side[:, None]/z*d[2]
    return R


def advance(pose, step):
    s = pose.displacement()
    n, u, v = pose.axes
    center = pose.center + s*(u*step[0] + v*step[1] + .5*n*step[3])
    side = pose.side + s*step[3:]
    need(min(side) > 1. and center[2] > 60., "collapsed_box")
    angle = s*step[2]/max(pose.side[1:])
    turn = cv2.Rodrigues(n*angle)[0]
    return projective.Pose(center, pose.axes@turn.T, side, pose.cam)


def constrained(system, pose):
    for _ in range(8):
        err, jac, w = system.form(pose)
        jac = jac @ tangent(pose)
        H = (jac.T*w) @ jac
        # Fail if the measured geometry itself has an unobserved direction.
        need(np.linalg.cond(H) < 1.e7, "unobservable_contact")
        limit = np.array([5., 5., .04*max(pose.side[1:])/pose.displacement(), 8., 8., 8.])
        step = -np.linalg.solve(H+np.diag(limit**-2), jac.T@(w*err))
        step /= max(1., np.max(abs(step/limit)))
        if np.linalg.norm(step/limit) < .0005:
            break
        pose = advance(pose, step)
    return pose


def _measured(view, pose, radius):
    observations = contours.locate(view, pose, radius)
    uv = lines.projection(pose.points(), view.cam)
    # Correct only the final fine-scale silhouettes. A seam on a printed
    # surface can carry texture on both sides, invalidating the step model.
    if radius <= 5:
        observations = [recenter(view.eyes, uv[:, list(item.endpoints)], item)
                        if item.outer else item for item in observations]
    return solve._system(view, pose, observations, "folds")


def anchored_to_floor(view, seed):
    """Same edge and Q6 acceptance criteria as perimeter.solve.refine."""
    facing = lines.facing(seed.points(), view.cam)
    pose = seed
    for radius in (9, 5, 3):
        system = _measured(view, pose, radius)
        prev, pose = pose, constrained(system, pose)
        points = pose.points()
        hd_probe.geometry(dict(corners=points), view.cam)
        need(np.array_equal(lines.facing(points, view.cam), facing), "visibility_changed")
        uv = lines.projection(points, view.cam)
        motion = np.linalg.norm(uv-lines.projection(prev.points(), view.cam), axis=2)
        need(motion.max() < 2.5*radius, "local_basin_lost")
    final = _measured(view, pose, 3)
    error, _, _ = contours.stroke_system(final.borders, uv, np.zeros((*uv.shape, 9)))
    need(np.median(abs(error)) < .65, "outlines_disagree")
    e = projective.native(pose, final.native, *pose.differential())[0]
    need(np.median(abs(e)) < .34, "native_disagrees")
    need(motion.max() < 2., "unstable_edge")
    need(np.max(abs(points[::2]@view.ground.n+view.ground.h)) < 1.e-5, "lost_floor")
    return pose
