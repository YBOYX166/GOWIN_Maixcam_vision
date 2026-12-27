"""Single-burst perimeter inversion. No reference image, names or other poses."""
from dataclasses import dataclass

import numpy as np

from ... import measure
from ...joint import lines
from ...optics import projective
from ...panels import need
from .. import wire, hd_probe

from . import contours, evidence
from .scene import Scene


@dataclass(frozen=True)
class System:
    borders: list
    native: evidence.Patch
    floor: object
    text: object

    def form(self, pose):
        xyz, jac, d_axes = pose.differential()
        uv, duv = projective.optical(pose.cam, xyz, jac)
        rows = []

        def append(r, g, w, sigma, tail):
            weight = w/sigma**2/np.maximum(1., abs(r)/tail)
            rows.append((r, g, weight))

        e, j, w = contours.stroke_system(self.borders, uv, duv)
        append(e, j, w, .30, .60)
        q, g = projective.native(pose, self.native, xyz, jac, d_axes)
        append(q, g, self.native.weight, .09, .12)
        if self.floor is not None:
            direction = max(.002, self.floor.residual*.025)
            uncertainty = max(.65, self.floor.h*.003)
            f, fg = projective.ground(self.floor, pose, xyz, jac, d_axes,
                                      direction=direction, uncertainty=uncertainty)
            append(f, fg, 1., 1., 2.)
        if self.text is not None:
            t, tj, tw = self.text.system(pose, d_axes)
            append(t, tj, tw, .009, .014)
        return tuple(np.concatenate(a) for a in zip(*rows, strict=True))

    def fit(self, pose):
        # First two and last three coordinates are in pixels. The third
        # updates metric scale in disparity pixels. Rotations are radians.
        limit = np.asarray([5., 5., .40, .04, .04, .04, 8., 8., 8.])
        for _ in range(8):
            error, j, w = self.form(pose)
            normal = (j.T*w)@j
            gradient = j.T@(w*error)
            step = -np.linalg.solve(normal+np.diag(limit**-2), gradient)
            step /= max(1., np.max(abs(step/limit)))
            if np.linalg.norm(step/limit) < .0005:
                break
            pose = pose.step(step)
        return pose


def _system(scene, pose, observed, mode):
    strokes = [s for s in observed if mode != "outline" or s.outer]
    axes = {a^b for a, b in (s.endpoints for s in strokes)}
    need(sum(s.outer for s in strokes) >= 4 and len(axes) == 3, "partial_perimeter")
    native = evidence.sample(scene, pose)
    text = evidence.printing(scene, pose) if mode == "printed" else None
    return System(strokes, native, None if mode == "free" else scene.ground, text)


def refine(scene, seed, mode):
    need(mode in ("outline", "folds", "printed", "free"), "unknown_local_solver")
    start = seed.points()
    view = lines.facing(start, scene.cam)
    pose = seed
    previous = None
    for radius in (9, 5, 3):
        observations = contours.locate(scene, pose, radius)
        system = _system(scene, pose, observations, mode)
        candidate = system.fit(pose)
        xyz = candidate.points()
        hd_probe.geometry(dict(corners=xyz), scene.cam)
        need(np.array_equal(lines.facing(xyz, scene.cam), view), "visibility_changed")
        motion = lines.projection(xyz, scene.cam)-lines.projection(pose.points(), scene.cam)
        need(np.max(np.linalg.norm(motion, axis=2)) < 2.5*radius, "local_basin_lost")
        previous, pose = pose, candidate
    uv = lines.projection(pose.points(), scene.cam)
    final = _system(scene, pose, contours.locate(scene, pose, 3), mode)
    error, _, _ = contours.stroke_system(final.borders, uv, np.zeros((*uv.shape, 9)))
    median = float(np.median(abs(error)))
    need(median < .65, "outlines_disagree")
    e = projective.native(pose, final.native, *pose.differential())[0]
    need(np.median(abs(e)) < .34, "native_disagrees")
    motion = np.linalg.norm(uv-lines.projection(previous.points(), scene.cam), axis=2)
    need(motion.max() < 2., "unstable_edge")
    return pose, dict(strokes=len(final.borders), outer=sum(b.outer for b in final.borders),
                      text=0 if final.text is None else len(final.text.axis),
                      ground=final.floor is not None,
                      edge_mad_px=median, native_mad_px=float(np.median(abs(e))))


def checked(pose, held, method):
    need(len(held) == 3, "missing_new_exposures")
    model = dict(hd_probe.geometry(dict(corners=pose.points()), pose.cam), method=method)
    test = hd_probe.prepare_q6(pose.cam, model)
    for frame in held:
        q = frame["disp_q"]
        decision = test(q, wire.reliable(q, frame["conf"] & wire.CONF_LIVE))
        need(decision["ok"], decision["reason"])
    return model


ARMS = ("outline", "folds", "printed", "free", "acquire")


def propose(frames, cam, anchor):
    """Accept one immutable native 8-pair burst and three independent Q6 tests."""
    need(len(frames) == 11, "need_8_plus_3")
    scene = Scene(frames[:8], cam)
    result = {}
    for mode in ARMS:
        try:
            if mode == "acquire":
                seed, method = scene.seed(), "perimeter"
            else:
                need(anchor is not None, "no_initial_observation")
                validated = hd_probe.geometry(anchor, cam)
                seed = projective.Pose.read(validated["corners"], cam)
                method = anchor["method"]
            fitted, detail = refine(scene, seed, "folds" if mode == "acquire" else mode)
            model = checked(fitted, frames[8:], method)
            result[mode] = dict(model=model, reason="ok", **detail)
        except measure.NUMERIC as exc:
            result[mode] = dict(model=None, reason=str(exc)[:75] or "rejected")
    return result
