"""Joint bottom centre, orientation and extents from fixed sensor samples.

No production precision solve, known extent, class, image ID or distance is
passed here. The cold model only names a topology and nominates observations.
"""
from dataclasses import dataclass
import time

import numpy as np

from geometry_v11 import measure
from geometry_v11.joint import current, lines
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need
from geometry_v11.quality import slabs, solid_evidence, visibility
from geometry_v11.v19 import acquire, discover_compact, refine

from posefit_depth import Native
from posefit_rays import State, base, move, visible
from posefit_render import Image

SPAN = np.log(1.08)


def signal(frames):
    need(len(frames) == 8, "burst_required")
    for frame in frames:
        for ch in ("raw_left", "raw_right"):
            dark, dim, *_ = measure.check_signal(frame[ch], frame[ch], False)
            need(not (dark or dim), "poor_signal")


def normal(h, g):
    """Check rank before damping. An unobserved axis must never gain a prior."""
    need(np.isfinite(h).all() and np.isfinite(g).all(), "invalid_normal")
    diag = np.diag(h)
    need(diag.min() > 0., "rank_deficient_pose")
    units = np.sqrt(diag)
    a = h/units[:, None]/units[None]
    a = .5*(a+a.T)
    eigen = np.linalg.eigvalsh(a)
    need(eigen.min() > 1.e-10*eigen.max(), "rank_deficient_pose")
    return a, units, float(eigen.max()/eigen.min())


def sensitivity(state, h):
    """Reported local sensitivity, never a claim of calibrated uncertainty."""
    a, u, cond = normal(h, np.zeros(9))
    cov = np.linalg.inv(a)/u[:, None]/u[None]
    p, j = state.pts, state.dx
    side = p[lines.BITS]-p[0]
    log_side_j = np.einsum("ki,kij->kj", side, j[lines.BITS]-j[0])/np.sum(side**2, 1)[:, None]
    middle = p.mean(0)-[.5*state.pose.cam["baseline_mm"], 0., 0.]
    log_range_j = (middle@j.mean(0))/(middle@middle)
    tasks = np.vstack([log_side_j, log_side_j.sum(0), log_range_j])
    def deviation(grad):
        return np.sqrt((grad*(grad@cov)).sum(-1).clip(0.))
    projected = deviation(state.du)
    return dict(normal_condition=cond, displacement_px=float(np.linalg.norm(projected, axis=-1).max()),
                spread_log=deviation(tasks), rotation_rad=np.sqrt(np.diag(cov)[3:6].clip(0.)))


@dataclass
class Fit:
    initial: State
    photo: Image
    depth: Native

    @classmethod
    def read(cls, state, frames):
        pose = pg.Pose.read(state.proposal["corners"], state.chart.cam)
        initial = State.at(pose)
        faces = visible(pose)
        photo = Image.read(frames, initial, faces)
        depth = Native.read(state.evidence, state.chart, initial, faces)
        return cls(initial, photo, depth)

    def objective(self, state, split=None, linearize=True):
        """Two halves also use disjoint optical patches and alternating tiles."""
        part = 0 if split is None else split+1
        optical = self.photo.evaluate(state, part=part, linearize=linearize)
        fixed = self.depth.evaluate(state, part=part, split=split)
        n = len(optical.cost)//2
        use = np.ones(2*n, bool) if split is None else np.tile(np.arange(n) % 2 == split, 2)
        cost = float(optical.cost[use].sum()+fixed.cost.sum())
        if not linearize:
            return cost
        _, a, b = optical.sum(use)
        _, c, d = fixed.sum()
        return cost, a+c, b+d

    def iterate(self, split=None):
        point = self.initial
        before, h, g = self.objective(point, split)
        cost = before
        iterations = 0
        for _ in range(12):
            a, units, _ = normal(h, g)
            dx = -np.linalg.solve(a+np.eye(9)*1.e-6, g/units)/units
            # Scaling is solely a line-search trust region. No term pulls
            # the solution back to the initial box or a supplied size.
            movement = np.linalg.norm(point.du@dx, axis=-1).max()
            dx /= max(1., movement/2., np.linalg.norm(dx[3:6])/.05)
            if movement < 1.e-4 and np.linalg.norm(dx[3:6]) < 1.e-6:
                break
            old = cost
            for step in (1., .5, .25, .125):
                try:
                    trial = State.at(move(point.pose, step*dx))
                    loss = self.objective(trial, split, False)
                except measure.NUMERIC:
                    continue
                if loss < cost:
                    point = trial
                    cost, h, g = self.objective(point, split)
                    iterations += 1
                    break
            if old-cost < max(1., old)*1.e-7:
                break
        report = sensitivity(point, h)
        report.update(before=before, after=cost, steps=iterations)
        return point, report

    def held(self, estimate):
        cross = []
        for fold in (0, 1):
            candidate, report = self.iterate(fold)
            need(report["steps"] > 0, "no_fold_descent")
            other = 1-fold
            start = self.objective(self.initial, other, False)
            end = self.objective(candidate, other, False)
            cross.append(dict(held_before=start, held_after=end, steps=report["steps"],
                         shift_px=float(np.linalg.norm(estimate.uv-candidate.uv, axis=-1).max()),
                         shape_disagreement=float(abs(np.log(candidate.pose.side/estimate.pose.side)).max())))
        return cross


def solve(state, frames, audit):
    """Apply exposure, observability, support and prior installation checks."""
    signal(frames)
    need(state.trace.get("floor_observed") and state.zones is None, "no_static_floor")
    chart, ev, proposal = state.chart, state.evidence, state.proposal
    begin = time.perf_counter()
    fit = Fit.read(state, frames)
    audit.update(native=fit.depth.check, patches=len(fit.photo.pixels[0]),
                 setup_ms=1000.*(time.perf_counter()-begin))
    begin = time.perf_counter()
    point, report = fit.iterate()
    audit.update(fit=report, fit_ms=1000.*(time.perf_counter()-begin))
    need(report["steps"] > 0 and report["after"] < report["before"], "no_descent")
    pose, initial = point.pose, fit.initial.pose
    model = measure.geometry(pose.side[[1, 2, 0]], point.pts, chart.cam)
    model.update(method=proposal["method"], decision="posefit_unreleased")
    audit["unreleased"] = model
    audit["foot_move_mm"] = float(np.linalg.norm(base(pose)-base(initial)))
    audit["tilt_from_floor_deg"] = float(np.rad2deg(np.arccos(np.clip(pose.axes[0]@chart.n, -1., 1.))))
    audit["anchor_min_mm"] = float(np.linalg.norm(point.pts-fit.initial.pts, axis=-1).min())
    need(report["displacement_px"] <= 4. and report["spread_log"][:3].max() <= SPAN,
         "weak_pose_observability")
    audit["retained"] = fit.depth.retained(point)
    begin = time.perf_counter()
    audit["folds"] = fit.held(point)
    audit["cross_ms"] = 1000.*(time.perf_counter()-begin)
    for held in audit["folds"]:
        need(held["held_after"] < held["held_before"], "held_loss")
        need(held["shift_px"] <= 4. and held["shape_disagreement"] <= SPAN, "split_conflict")
    # Independent physical installation gates, evaluated against the original
    # cold anchor, never against a selected precision variant.
    sys = slabs.preparation(chart, ev.eyes, *ev.observed, proposal, photometry=False)
    before = float(np.median(abs(sys.data.error(initial.points(), chart.cam))))
    start = refine._cost(sys, initial)
    item, proof = refine._admit(sys, pose, proposal, dict(before=before, objective=[start, start]))
    engine = current.Refit(chart, ev.eyes, *ev.observed, item)
    visibility.check(frames, chart.cam, item)
    solid_evidence.check(item, chart.cam, ev.eyes, ev.observed, refit=engine)
    trace = {}
    acquire.half_check(trace, ev, engine, review=True)
    if state.trace.get("source") == "measured_compact":
        discover_compact.recheck(item, chart, ev, frames)
    audit["release"] = proof
    return dict(item, decision="bottom_pose_and_extents")
