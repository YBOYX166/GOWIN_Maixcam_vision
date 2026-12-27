"""Measure each visit independently, fitting native range before judging extent.

No joint dimensions, surface class, true distance, text ID or post-capture
sample is used in this fit. Four native disparity exposures and the separate
four-exposure image average inform the two kinds of residual. Observations
share the camera and initial search mask. Caller verifies exposure identity.
"""
from dataclasses import dataclass

import numpy as np

from . import borders as b, diagonal, scale_limits as limits
from .borders import need
from ..wire import reliable
from ..faceprint import average
from ... import measure

EDGES = ((1, 5),(2, 6),(3, 7),(1, 3),(2, 3),(5, 7),(6, 7),(4, 5),(4, 6))


def chart(pose):
    """Map two angular shifts, log range, turn and log size/range to Pose units."""
    transform = np.eye(9)
    transform[:3, 2] = pose.center / pose.lengths[2]
    transform[6:, 2] = 1.
    return transform


def apply(pose, x):
    # An exact common scale change moves no left-eye pixel, even for finite
    # increments. The right image and native measurements can constrain it.
    step = x.copy()
    step[2] = 0.
    v = pose.modify(step)
    return b.Pose(np.exp(x[2])*v.center, v.axes, np.exp(x[2])*v.lengths)


def observations(pose, cam, eyes, mode):
    if mode == "clipped":
        return b.lines_at(pose,cam,eyes)
    need(mode == "normalized", "unknown_step_rule")
    cap = pose.visible(cam)
    uv = b.projection(pose.xyz(),cam)
    need((uv>=5.).all() and (uv<np.array([cam["width"],cam["height"]])-5.).all(),
         "incomplete_seed")
    rows=[]
    for i,j in EDGES[:9 if cap else 7]:
        segment = uv[:,[i,j]]
        if np.min(np.linalg.norm(segment[:,1]-segment[:,0],axis=1))<12.:
            continue
        pair = [diagonal.trace(img,q) for img,q in zip(eyes,segment,strict=True)]
        if all(v is not None for v in pair):
            for eye,(line,eps) in enumerate(pair):
                rows.extend((eye,k,*line,eps) for k in (i,j))
    need(len(rows)>=20,"weak_edge_support")
    eyes,k,a,d,c,s=np.asarray(rows).T
    return eyes.astype(int),k.astype(int),np.column_stack((a,d)),c,s


@dataclass(frozen=True)
class Samples:
    axis: int
    rays: np.ndarray
    disparity: np.ndarray
    eps: np.ndarray

    def eval(self,pose,cam):
        idx=np.full(len(self.rays),self.axis)
        pred,jac=limits.wall_system(pose,cam,self.rays,idx)
        return pred-self.disparity,jac,self.eps


def interior(pose,cam,frames):
    """A sampled ray must admit the full stereo support in its measured partner too."""
    for axis in (0,1):
        uv,local=limits.locations(pose,cam,axis)
        if len(uv)<4:
            continue
        x,y=uv.T
        q=np.stack([f["disp_q"][y,x] for f in frames])
        flags=np.stack([f["conf"][y,x] for f in frames])
        good=reliable(q,flags).all(0)
        d=q.astype(float)/64.
        med=np.median(d,axis=0)
        left,right=b.projection(pose.xyz()[pose.panel(axis)],cam)
        good &= diagonal.interior(uv,left) & (med>cam["d_cx"])
        for seq in d:
            partner=uv-np.column_stack((seq,np.zeros_like(seq)))
            good &= diagonal.interior(partner,right)
        if good.sum()<4 or min(np.ptp(local[good],axis=0))<.25:
            continue
        xy=(uv[good]-[cam["cx"],cam["cy"]])/[cam["fx"],cam["fy"]]
        eps=.5+np.max(abs(d[:,good]-med[good]),axis=0)
        yield Samples(axis, np.column_stack([xy,np.ones(len(xy))]), med[good]-cam["d_cx"],eps)


def stack(pose, cam, lines, faces):
    base=b.system(pose,cam,lines)
    pieces=[v.eval(pose,cam) for v in faces]
    r,J,e=[np.concatenate(chunk) for chunk in zip(base,*pieces,strict=True)]
    # Total influence per wall is bounded independently of its image area.
    weight=np.concatenate([np.ones(len(base[0]))]+[np.full(len(p[0]),4./len(p[0])) for p in pieces])
    return r,J,e,weight


def cost(residual, eps, weight):
    u=abs(residual)/eps
    return weight@np.where(u<=1.,u*u,2.*u-1.)


def solve(pose,cam,lines,faces):
    """Robust fixed-support least squares, backtracking in a projective chart."""
    for _ in range(20):
        r,j,e,w=stack(pose,cam,lines,faces)
        f=cost(r,e,w)
        mult=np.sqrt(w/np.maximum(1.,abs(r)/e))/e
        J=(j@chart(pose))*mult[:,None]
        norm=np.linalg.norm(J,axis=0)
        need(norm.min()>0 and np.isfinite(norm).all(),"unobservable_scale")
        step,_,rank,_=np.linalg.lstsq(J/norm,-r*mult,rcond=1.e-8)
        need(rank==9,"unobservable_scale")
        step/=norm
        if np.max(abs(step))<1.e-7:
            return pose
        step*=min(1.,.20/np.max(abs(step)))
        for k in range(12):
            proposal=apply(pose,step*2.**(-k))
            try:
                trial,_,s,tot=stack(proposal,cam,lines,faces)
            except b.Unobservable:
                continue
            if cost(trial,s,tot)<=f:
                pose=proposal
                break
        else:
            raise b.Unobservable("failed_descent")
    raise b.Unobservable("not_converged")


def estimate(seed,cam,eyes,first,*,mode,depth):
    initial=b.Pose.read(seed,cam)
    lines=observations(initial,cam,eyes,mode)
    faces=list(interior(initial,cam,first)) if depth else []
    if depth:
        need(len(first)==4 and len(faces)>0,"no_native_face")
    pose=solve(initial,cam,lines,faces)
    need(pose.visible(cam)==initial.visible(cam),"visibility_changed")
    if depth:
        # Rebuild a frozen sample set once under the measured footprint.
        faces=list(interior(pose,cam,first))
        need(len(faces)>0,"no_native_face")
        pose=solve(pose,cam,lines,faces)
        need(pose.visible(cam)==initial.visible(cam),"visibility_changed")
    uv=b.projection(pose.xyz(),cam)
    movement=np.linalg.norm(uv-b.projection(initial.xyz(),cam),axis=2).max()
    need(movement<=6.,"edge_basin_lost")
    need(pose.lengths[0]>pose.lengths[1]>0 and pose.lengths[2]>0,"ambiguous_order")
    r,j,e=b.system(pose,cam,lines)
    need(np.median(abs(r)/e)<=1. and np.max(abs(r)/e)<3.,"edge_fit_conflict")
    J=j/e[:,None]
    norm=np.linalg.norm(J,axis=0)
    need(norm.min()>0. and np.linalg.cond(J/norm)<2.e3,"unobservable_scale")
    for group in faces:
        err,_,budget=group.eval(pose,cam)
        need(np.median(abs(err)/budget)<=1.,"depth_conflict")
    guard=1.25*abs(b.RATIOS@np.linalg.pinv(J)[6:])@(1.+abs(r)/e)
    view=b.Ruler(pose,b.RATIOS@np.log(pose.lengths),guard,len(r)//4,float(np.median(abs(r))),lines)
    rows=stack(pose,cam,lines,faces)
    _,bound=limits.envelope(rows[1],rows[2],rows[0])
    return view,dict(support=[len(x.rays) for x in faces],movement_px=float(movement),
                     samples_bound=bound,edges=len(r)//4)


def cuboid(view,cam):
    p=view.pose
    return measure.geometry(p.lengths,p.xyz()[[0,4,1,5,2,6,3,7]],cam)


def inspect(frames,cam,seed):
    """Two-by-two development comparison, never choose an arm by its output."""
    need(len(frames)==8 and all(f.shape==(cam["height"],cam["width"])
         and f.dtype.names is not None and set(measure.PLANES)<=set(f.dtype.names)
         and f["left"].dtype==f["right"].dtype==f["conf"].dtype==np.uint8
         and f["disp_q"].dtype==np.uint16 for f in frames),"invalid_frames")
    need(not any(np.shares_memory(f,g) for i,f in enumerate(frames)
                 for g in frames[:i]), "aliased_images")
    eyes=average([frames[4:]])[0]
    results={}
    for mode in ("clipped","normalized"):
        for depth in (False,True):
            key=mode+("_native" if depth else "_stereo")
            try:
                need(seed is not None,"no_seed")
                view,stats=estimate(seed,cam,eyes,frames[:4],mode=mode,depth=depth)
                results[key]=(view,cuboid(view,cam),stats)
            except measure.NUMERIC as exc:
                results[key]=(None,None,dict(reason=str(exc)[:80] or "unknown"))
    return eyes,results

def consistency(rows, cam, eyes, tails):
    """Probe the unmodified physical consistency conditions on independent poses.

    This can never grant permission to display the joint fit. In particular,
    common object identity cannot be inferred from an interval intersection.
    """
    from . import dual,phase
    result=dict(accepted=False,metric_authorized=False,diagnostic_only=True,identity_verified=False)
    try:
        views=[v for v,_,_ in rows]
        need(len(views)==len(eyes)==len(tails)==3 and all(views),"insufficient_visits")
        checks=[limits.visit(v,cam,t) for v,t in zip(views,tails,strict=True)]
        bands=limits.width(views,checks,"with_live")
        result.update(bands=bands, coverage=[c["coverage"] for c in checks])
        need(bands["status"]=="bounded",bands["status"])
        need(all(len(c["coverage"])==2 for c in checks),"not_all_walls")
        need(all(all(c["median_in_budget"]) for c in checks),"depth_conflict")
        result["ratio"]=dual.challenge(views,cam)
        need(max(result["ratio"].values())<=1.25,"shape_disagreement")
        result["pivot"]=dual.challenge(views,cam,fixed=True)
        need(max(result["pivot"].values())<=1.25,"pivot_or_shape_disagreement")
        pairs,ok=phase.links(dict(enumerate(views)),cam,eyes)
        status=[k[-1] for k in pairs]
        need("repeat" not in status and "unlinked" not in status and ok,"unresolved_print")
        result["reason"]="compatible_only"
    except measure.NUMERIC as e:
        result["reason"]=str(e)[:80] or "unobservable"
    return result
