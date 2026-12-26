"""Research-only free orientation from measured rails and disparity slopes.

The accepted v19 proposal identifies which faces and lines to inspect. It
does not supply a camera altitude or a rigid vertical. For each observed
face we eliminate its unknown range before estimating an orthogonal frame.
Then solve for six supporting coordinates and cross-check both independent
four-frame intervals. The original admission and installation gates remain
authoritative. Inputs contain no scene labels or external measurements.

Numerical diagnostic: solve(ev, pose, trace=log), not a release function.
Evaluation: install(state, baseline, frames) or reviewed(state, frames).
"""
from dataclasses import dataclass, replace
from time import perf_counter

import cv2
import numpy as np

from geometry_v11 import measure
from geometry_v11.joint import current, lines
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need
from geometry_v11.quality import slabs, solid_evidence, visibility
from geometry_v11.v19 import acquire, metric_lines, metric_native, refine


def _linear(j, r, weight):
    matrix = (j.T*weight)@j
    need(np.isfinite(matrix).all() and np.linalg.cond(matrix)<1e8, "unresolved_directions")
    return np.linalg.solve(matrix, -j.T@(weight*r))


@dataclass(frozen=True)
class Observations:
    ends: np.ndarray
    axis: np.ndarray
    planes: np.ndarray
    origins: np.ndarray
    sigma: np.ndarray
    native: object
    fb: float

    @classmethod
    def create(cls, pose, strokes, data):
        cam = pose.cam
        # Observing one rail again in a second exposure adds no new line.
        present = {tuple(sorted(s.ends)) for s in strokes}
        need(len(present)>=5, "few_matched_edges")
        ends = np.array([s.ends for s in strokes], int)
        directions = ends[:,0]^ends[:,1]
        need(set(directions)=={1,2,4}, "missing_vanishing_family")
        family = (directions[:,None]==lines.BITS).argmax(1)
        walls = [j for j in (1,2) if data.counts[j]>=8]
        need(np.count_nonzero(np.asarray(data.counts)>=4)>=2 and walls, "few_supported_faces")
        def rails(face):
            base = int(data.index[face])
            far = base | (1 << (3-face))
            return (base,far) in present and (base+1,far+1) in present
        need(any(rails(k) for k in walls), "missing_height_rails")
        # Homogeneous image line -> interpretation plane K^T l. No
        # vanishing-point division, including for parallel image lines.
        principal = np.array([[cam["cx"],cam["cy"]],[cam["cx"]-cam["d_cx"],cam["cy"]]])
        line = np.array([s.normals for s in strokes])
        m = line[:,:,:2]*[cam["fx"],cam["fy"]]
        z = np.sum(line[:,:,:2]*principal,axis=2)+line[:,:,2]
        planes = np.dstack((m,z)).reshape(-1,3)
        origins = np.tile([0.,cam["baseline_mm"]],len(strokes))*planes[:,0]
        sigma = np.repeat([s.sigma for s in strokes],2)
        return cls(ends.repeat(2,0), family.repeat(2), planes, origins, sigma,
                   data, cam["fx"]*cam["baseline_mm"])

    def orientation(self, seed):
        """Estimate one rotation, eliminating every face's disparity gain."""
        axes = seed.axes.copy()
        length = seed.side[self.axis]/seed.points()[self.ends,2].mean(1)
        plane = self.planes*length[:,None]
        native = self.native
        groups = []
        for k,count in enumerate(native.counts):
            if count>=4:
                ids = native.ray[:,3]==k
                groups.append((k,native.ray[ids,:3],native.code[ids],native.inverse_sigma[ids]**2))
        for _ in range(8):
            # Each direction must lie in the interpretation plane in BOTH
            # views. The scale converts angular residuals to end drift in px.
            a = axes[self.axis]
            r = np.sum(a*plane,axis=1)
            jac = [np.cross(a,plane)]
            residuals = [r]
            weights = [1./(2.*self.sigma**2*np.hypot(1.,r/.70))]
            for k,ray,d,base in groups:
                v = ray@axes[k]
                need(np.min(abs(v))>1.e-3 and v.min()*v.max()>0., "grazing_face")
                gain = np.median(d/v)
                # d_i = gain * dot(ray_i, axis). The unknown signed
                # distance cancels. Project its column out of the Jacobian.
                for _ in range(3):
                    w = base/np.hypot(1.,(gain*v-d)/.15)
                    reduce = w*v/(w@(v*v))
                    gain = reduce@d
                g = gain*np.cross(axes[k],ray)
                jac.append(g-np.outer(v,reduce@g))
                residuals.append(gain*v-d)
                weights.append(w)
            turn = _linear(np.vstack(jac),np.hstack(residuals),np.hstack(weights))
            need(np.linalg.norm(turn)<.15, "incompatible_directions")
            axes = axes@cv2.Rodrigues(turn)[0].T
            if np.linalg.norm(turn)<1.e-7:
                break
        need(np.max(np.linalg.norm(axes-seed.axes,axis=1))<.15, "frame_changed")
        return axes

    def equations(self, pose):
        """Finite endpoint and native residuals in pixels, for all six offsets.

        The last three columns account for pose sensitivity about the centre.
        These are *not* fixed when estimating span uncertainty.
        """
        axes = pose.axes
        c = pose.center
        p = pose.points()[self.ends]
        need(p[:,:,2].min()>0., "behind_camera")
        err = (np.sum(self.planes[:,None,:]*p,axis=2)-self.origins[:,None])/p[:,:,2]
        slope = np.broadcast_to(self.planes[:,None,:],p.shape).copy()
        slope[:,:,2] -= err
        slope /= p[:,:,2,None]
        trans = slabs.SEL[self.ends]*np.tile(slope@axes.T,(1,1,2))
        rot = np.cross(p-c,slope)
        optical = np.concatenate((trans,rot),axis=2).reshape(-1,9)
        data = self.native
        k = data.ray[:,3].astype(int)
        ray = data.ray[:,:3]
        dist = np.sum(axes*pose.points()[data.index],1)[k]
        need(abs(dist).min()>1., "edge_on_face")
        pred = self.fb*np.sum(axes[k]*ray,1)/dist
        need((pred>0.).all(), "hidden_plane")
        depth = np.zeros((len(k),9))
        depth[np.arange(len(k)), k+3*(data.index[k]!=0)] = -pred/dist
        depth[:,6:] = np.cross(axes[k], self.fb*ray-pred[:,None]*c)/dist[:,None]
        # Treat the two endpoints of one measured line as correlated.
        yield optical,err.ravel(),.5/np.repeat(self.sigma,2)**2,.6
        yield depth,pred-data.code,data.inverse_sigma**2,.15

    def solve(self, seed):
        axes = self.orientation(seed)
        pose = pg.Pose(seed.center,axes,seed.side,seed.cam)
        for _ in range(8):
            j,r,w = [],[],[]
            for matrix,resid,mass,scale in self.equations(pose):
                j.append(matrix[:,:6])
                r.append(resid)
                w.append(mass/np.hypot(1.,resid/scale))
            low,high = _linear(np.vstack(j),np.hstack(r),np.hstack(w)).reshape(2,3)
            side = pose.side+high-low
            need(side.min()>1., "empty_model")
            pose = pg.Pose(pose.center+.5*(low+high)@axes,axes,side,seed.cam)
            if max(abs(low).max(),abs(high).max())<1.e-5:
                break
        need(np.array_equal(lines.facing(seed.points(),seed.cam),
                            lines.facing(pose.points(),pose.cam)), "visibility_changed")
        return pose

    def sensitivity(self, pose):
        h = np.zeros((9,9))
        for j,r,w,s in self.equations(pose):
            h += (j.T*(w/np.hypot(1.,r/s)))@j
        norm = np.sqrt(np.diag(h))
        need(norm.min()>0 and np.linalg.cond(h/np.outer(norm,norm))<1e7,
             "unobservable_metric_pose")
        span = np.c_[-np.eye(3),np.eye(3),np.zeros((3,3))]
        return np.sqrt(np.maximum(0.,np.diag(span@np.linalg.solve(h,span.T))))

    def cost(self, pose):
        return np.array([(w@(np.hypot(1.,r/s)-1.))*s*s
                         for _,r,w,s in self.equations(pose)])


def _challenge(first, second, pose, report):
    a,b = first.solve(pose),second.solve(pose)
    spread = np.linalg.norm(lines.projection(a.points(),pose.cam)-
                            lines.projection(b.points(),pose.cam),axis=-1)
    sigma = np.maximum(first.sensitivity(a),second.sensitivity(b))
    disagreement = abs(a.side-b.side)/np.maximum(.01,sigma)
    held = np.stack([second.cost(pose)-second.cost(a),first.cost(pose)-first.cost(b)])
    report.update(split_px=float(spread.max()),split_normalized=float(disagreement.max()),
                  resolution_mm=sigma.tolist(),held_gain=held.tolist())
    need(spread.max()<=1. and disagreement.max()<=2., "inconsistent_folds")
    need(np.max(sigma/pose.side)<.08, "weak_metric_leverage")
    need(held[:,0].min()>0., "no_held_optical_gain")
    need(held[:,1].min()>=0., "no_held_depth_gain")


def solve(ev, pose, *, trace=None):
    """Propose a single rigid solid, without using a floor normal or height."""
    report = {} if trace is None else trace
    cloud = metric_native.samples(ev,pose)
    halves = []
    runs = []
    for part in (1,2):
        frame = ev.items[part]
        eyes = (frame["left"],frame["right"])
        strokes = metric_lines.locate(eyes,pose)
        halves.append(Observations.create(pose,strokes,cloud.subset(part)))
        runs.append(strokes)
    report.update(strokes=[len(s) for s in runs],
                  cells=[list(map(int,h.native.counts)) for h in halves])
    _challenge(*halves,pose,report)
    # Combine only lines and faces independently detected in both intervals.
    shared = {s.ends for s in runs[0]} & {s.ends for s in runs[1]}
    selected = [s for subset in runs for s in subset if s.ends in shared]
    masks = np.minimum(halves[0].native.counts,halves[1].native.counts)>=4
    common = metric_native.Interior(cloud.index,[r for r in cloud.records if masks[r[1]]])
    combined = Observations.create(pose,selected,common.subset(None))
    result = combined.solve(pose)
    tilt = np.arccos(np.clip(result.axes[0]@pose.axes[0],-1.,1.))
    report.update(up_change_deg=float(np.rad2deg(tilt)),
                  change_mm=(result.side-pose.side).tolist())
    for h in halves:
        gain = h.cost(pose)-h.cost(result)
        need(gain[0]>0. and gain[1]>=0., "pooled_gain_conflict")
    return result


def install(state, baseline, frames):
    """Preserve the installed baseline for insufficient new evidence.

    Installation failures are vetoes, never retries on a different candidate.
    """
    need(state.evidence is baseline.evidence and state.chart is baseline.chart,
         "unrelated_alternative_baseline")
    diag = dict(applied=False,accuracy_verified=False)
    trace = dict(baseline.trace,metric_alternative=diag)
    ev,chart = state.evidence,state.chart
    previous = baseline.proposal
    try:
        need(state.trace.get("floor_observed") is True, "unobserved_floor")
        review = previous.get("review",{})
        need(review.get("applied"), "seed_not_refined")
        original = pg.Pose.read(previous["corners"],chart.cam)
        candidate = solve(ev,original,trace=diag)
        system = slabs.preparation(chart,ev.eyes,*ev.observed,state.proposal,photometry=False)
        model,checks = refine._admit(system,candidate,previous,review["checks"])
        proposed = dict(model,review=dict(applied=True,path="metric_alternative",checks=checks))
    except measure.NUMERIC as exc:
        diag["reason"] = str(exc)[:72]
        return replace(baseline,trace=trace)
    if state.zones is not None:
        state.zones.disjoint(proposed)
    engine = current.Refit(chart,ev.eyes,*ev.observed,proposed)
    visibility.check(frames,chart.cam,proposed)
    solid_evidence.check(proposed,chart.cam,ev.eyes,ev.observed,refit=engine)
    acquire.half_check(trace,ev,engine,review=True)
    if trace.get("source")=="measured_compact":
        from geometry_v11.v19 import discover_compact
        trace["review_held"] = discover_compact.recheck(proposed,chart,ev,frames)
    diag["applied"] = True
    trace["review"] = "metric_alternative"
    return replace(baseline,proposal=proposed,engine=engine,trace=trace)


def reviewed(state, frames):
    baseline = acquire.reviewed(replace(state,trace=dict(state.trace)),frames,"refine")
    start = perf_counter()
    enhanced = install(state,baseline,frames)
    enhanced.trace["metric_alternative_ms"] = (perf_counter()-start)*1000.
    return enhanced
