"""Independent paired outlines and native Q6 from exactly eight VGA exposures."""
import re

import numpy as np

from ... import burst, measure, panels
from ...joint import current, lines
from ...optics import native, support
from ...panels import need
from ...quality import solid_evidence, visibility
from ...v19 import acquire
from .. import hd_probe, wire
from ..perimeter import evidence, scene, solve
from .contact import anchored_to_floor


ARMS = ("direct", "contact")


def sites(observed, dcx):
    """One observed ray per occupied 2x2 cell, retaining the exact address."""
    med, stable = observed
    need(med.shape == stable.shape == hd_probe.VGA, "vga_only")
    y, x = np.indices((240, 320), dtype=np.int32)
    address = np.full(x.shape, -1, np.int32)
    for k in range(4):
        # Rotate priority to avoid preferentially sampling a particular phase.
        idx = (x+2*y+k) % 4
        u, v = x*2+(idx % 2), y*2+idx//2
        q = med[v, u]
        use = (stable[v, u] & (address < 0) & (q > 0) & (q < 96*64) &
               (q/64. - dcx > 2.) & (u-q/64. >= 5.))
        address[use] = (640*v[use] + u[use])
    loc = address[address >= 0]
    v, u = np.divmod(loc, 640)
    return np.column_stack((u, v)), med[v, u]/64. - dcx


class VGA:
    """Reuse only the shape-independent search, never the HD admission path."""
    step = 2
    shape = (240, 320)
    seed = scene.Scene.seed
    foreground = scene.Scene.foreground

    def __init__(self, frames, cam):
        need(len(frames) == 8 and all(f.dtype == wire.DTYPE and f.flags.c_contiguous
             and not f.flags.writeable and f.shape == hd_probe.VGA for f in frames),
             "native_vga_required")
        need(set(cam) == set(measure.PARAMS), "native_camera_required")
        self.cam = hd_probe.camera(dict(cam, width=640, height=480))
        self.fb = self.cam["fx"]*self.cam["baseline_mm"]
        motion = burst.check([(f["raw_left"].copy(), f["raw_right"].copy()) for f in frames])
        need(motion <= 1., "moved_surface")
        ev = self.ev = native.Evidence(frames)
        chart, noise = support.fit(ev, cam, motion)
        self.chart = chart
        self.ground = scene.Support(chart.n, chart.h, -chart.n*self.fb/chart.h,
                                    noise["sigma_px"]/1.4826)
        # Float intensity avoids unsigned derivative wraparound in line tracing.
        self.eyes = tuple(img.astype(np.float32) for img in ev.eyes)
        self.uv, self.code = sites(ev.observed, self.cam["d_cx"])
        self.rays = panels.rays(self.uv, self.cam)

    def verify(self, frames, pose):
        """Check the new solid against all untouched VGA exposures."""
        points = pose.points()
        need(np.linalg.norm(pose.axes[0]-self.chart.n) < np.deg2rad(3.), "changed_vertical")
        ids = set(evidence.sample(self, pose).ray[:, 3])
        family = "walls" if {1, 2}.issubset(ids) else "top"
        need(family == "walls" or (0 in ids and len(ids) > 1), "unsupported_shape")
        box = dict(hd_probe.geometry(dict(corners=points), self.cam), method=family)
        ev, cam = self.ev, self.chart.cam
        engine = current.Refit(self.chart, ev.eyes, *ev.observed, box)
        visibility.check(frames, cam, box)
        solid_evidence.check(box, cam, ev.eyes, ev.observed, refit=engine)
        acquire.half_check({}, ev, engine, review=True)
        patch = engine.patch
        need(np.median(abs(patch.predict(points)-patch.reference)) <= .28, "new_depth_conflict")
        return box


def refused(exc):
    token = str(exc)
    return {"reason": token if re.fullmatch(r"[a-z][a-z0-9_]{1,64}", token) else "numerical"}


def propose(frames, cam):
    """No box or pose priors, names, calibration files or extra exposures."""
    try:
        view = VGA(frames, cam)
        seed = view.seed()
    except measure.NUMERIC as exc:
        return {k: refused(exc) for k in ARMS}
    output = {}
    for arm in ARMS:
        try:
            if arm == "direct":
                pose = solve.refine(view, seed, "folds")[0]
            else:
                pose = anchored_to_floor(view, seed)
            output[arm] = view.verify(frames, pose)
        except measure.NUMERIC as exc:
            output[arm] = refused(exc)
    return output


def correspond(base, model, cam):
    """Resolve the eight equivalent in-plane vertex labelings *after* fitting."""
    points = np.asarray(model["corners"])
    uv = lines.projection(points, cam)
    reference = lines.projection(np.asarray(base["corners"]), cam)
    code = np.arange(8)
    swap = (code & 1) | ((code & 2) << 1) | ((code & 4) >> 1)
    def mismatch(idx):
        return np.max(np.linalg.norm(reference-uv[:, idx], axis=2))
    best = min((seq ^ flip for seq in (code, swap) for flip in (0, 2, 4, 6)), key=mismatch)
    _, sizes = lines.basis(points[best])
    return measure.geometry(sizes[[1, 2, 0]], points[best], cam)
