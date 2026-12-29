"""Can a single horizontal disparity offset explain independent right angles?

Diagnostic only. Inputs are native rays, measured disparities and projected
face membership. No dimension, estimated normal, reference distance, camera
height or correction is used to fit the planes. Common scale cancels.
"""
from itertools import combinations
from dataclasses import dataclass
import numpy as np

# One half code per bin, including a full pixel in either direction.
GRID=np.arange(-128,129,dtype=float)/128.
SPLITS=("all","first","last","even","odd")
KINDS=("any","sides","floor_side","lid_side")


def require(test,reason):
    if not test:
        raise ValueError(reason)


@dataclass(frozen=True)
class Surface:
    coefficient:np.ndarray
    support:int
    residual:float


def plane(uv,d,cam):
    """Independent robust affine disparity fit with a single spatial vote.

    Fold assignment never uses disparity. For each 7x7 area use an actual
    trusted ray closest to the occupied centroid, independent of the code.
    """
    uv=np.asarray(uv)
    d=np.asarray(d,float)
    require(uv.shape==(len(d),2) and len(d)>=24 and np.all(np.isfinite(d)&(d>0))
            and np.isfinite(uv).all(),"insufficient")
    tile=(uv[:,1]//7)*65536+uv[:,0]//7
    order=np.argsort(tile,kind="stable")
    starts=np.flatnonzero(np.r_[True,np.diff(tile[order])!=0])
    length=np.diff(np.r_[starts,len(tile)])
    means=np.add.reduceat(uv[order].astype(float),starts,axis=0)/length[:,None]
    distance=np.sum((uv[order]-np.repeat(means,length,axis=0))**2,axis=1)
    nearest=np.lexsort((distance,tile[order]))
    chosen=order[nearest[starts[length>=3]]]
    require(len(chosen)>=12,"few_tiles")
    q=d[chosen]
    p=uv[chosen]
    origin=np.mean(p,axis=0)
    offset=p-origin
    radii=np.sqrt(np.linalg.eigvalsh(offset.T@offset/len(p)))
    require(radii[0]>=3.5,"line_only")
    spread=offset.std(axis=0)
    a=np.column_stack((offset/spread,np.ones(len(q))))
    w=np.ones(len(q))
    for _ in range(8):
        # The normal matrix is 3x3. No pose, height or seed-plane normal.
        matrix=(a.T*w)@a
        require(np.linalg.cond(matrix)<1.e5,"rank")
        x=np.linalg.solve(matrix,(a.T*w)@q)
        error=a@x-q
        mad=max(1./64.,float(1.4826*np.median(abs(error-np.median(error)))))
        w=np.minimum(1.,(1.345*mad)/np.maximum(abs(error),1.e-8))
    use=abs(error)<.5
    require(use.sum()>=max(12,.60*len(q)),"dispersed")
    coords=p[use]
    require(np.min(np.linalg.eigvalsh(np.cov(coords.T)))>=3.5**2,"rank")
    grad=x[:2]/spread
    intercept=x[2]+grad@([cam["cx"],cam["cy"]]-origin)
    m=np.r_[grad*[cam["fx"],cam["fy"]],intercept]
    require(np.isfinite(m).all() and np.linalg.norm(m)>2.,"degenerate")
    return Surface(m,int(use.sum()),float(np.median(abs(error[use]))))


def curve(first,second):
    # With m = (fx*B/h)*normal + shift*e_z, orthogonality gives
    # dot(m1,m2) - shift*(m1z+m2z) + shift**2 = 0. Normalize after
    # subtraction, so a shallow face does not dominate a frontal face.
    a=np.asarray(first,float)
    b=np.asarray(second,float)
    require(a.shape==b.shape==(3,) and np.isfinite([a,b]).all(),"bad_direction")
    dotted=a@b-GRID*(a[2]+b[2])+GRID**2
    denom=np.sqrt((a@a-2*GRID*a[2]+GRID**2)*(b@b-2*GRID*b[2]+GRID**2))
    require(np.isfinite(denom).all() and min(denom)>1.e-7,"undefined_normal")
    return np.rad2deg(np.arcsin(np.clip(dotted/denom,-1.,1.)))


def equations(surfaces):
    """One curve per placement and family. Floor and lid are parallel."""
    rows={kind:[] for kind in KINDS}
    for i,j in combinations(sorted(surfaces),2):
        if {i,j}=={0,3}:
            continue
        require(0<=i<j<=3,"surface_id")
        kind="floor_side" if j==3 else ("lid_side" if i==0 else "sides")
        residual=abs(curve(surfaces[i].coefficient,surfaces[j].coefficient))
        rows[kind].append(residual)
        rows["any"].append(residual)
    return {k:np.mean(data,axis=0) for k,data in rows.items() if data}


def best(loss,tolerance):
    m=int(np.argmin(loss))
    # A broad minimum, two roots or a boundary optimum is inconclusive.
    near=np.flatnonzero(loss<=loss[m]+1.e-7)
    valid=(0<m<len(GRID)-1 and np.ptp(GRID[near])<=tolerance)
    return m,bool(valid)


def analyze(curves,tolerance):
    values=np.asarray(curves,float)
    n=len(values)
    if n<4:
        return dict(poses=n,accepted=False,reason="few_independent_poses")
    require(values.shape==(n,len(GRID)) and np.all(np.isfinite(values)) and np.all(values>=0),
            "invalid_curve")
    center=len(GRID)//2
    idx,inside=best(values.mean(axis=0),tolerance)
    baseline=values[:,center]
    estimates=[]
    test=[]
    for i,sample in enumerate(values):
        # Entire held-out placement absent, including all its angles and pixels.
        fit,valid=best(np.delete(values,i,axis=0).mean(axis=0),tolerance)
        inside=inside and valid
        estimates.append(float(GRID[fit]))
        test.append(sample[fit])
    delta=float(GRID[idx])
    shift=max(abs(np.asarray(estimates)-delta))
    gain=baseline-np.asarray(test)
    improving=int((gain>1.e-6).sum())
    reason=("edge_or_ambiguous" if not inside else "unstable" if shift>tolerance
            else "within_budget" if abs(delta)<=tolerance else
            "no_transfer" if improving*2<=n or np.mean(gain)<=0 else "supports_offset")
    return dict(poses=n,accepted=reason=="supports_offset",reason=reason,minimum_px=delta,
                leave_one_out_px=[min(estimates),max(estimates)],
                mean_angle_deg=round(float(baseline.mean()),6),
                held_out_angle_deg=round(float(np.mean(test)),6),improved=improving)


def summarize(groups,cam):
    # Allocate 1% relative axial error at 3m to this diagnostic. The
    # conservative downward shift below preserves Z/(1-.01/1.01).
    tolerance=float(cam["fx"]*cam["baseline_mm"]/(3000.*101.))
    require(0<tolerance<.5,"camera_units")
    evidence={}
    for split in SPLITS:
        for kind in KINDS:
            rows=[row[split][kind] for row in groups if kind in row[split]]
            evidence[split+"/"+kind]=analyze(rows,tolerance)
    mandatory=["all/any","first/any","last/any","even/any","odd/any",
               "all/sides","all/floor_side"]
    reasons=[k for k in mandatory if not evidence[k]["accepted"]]
    estimates=[value["minimum_px"] for k,value in evidence.items()
               if k in mandatory and "minimum_px" in value]
    if estimates and np.ptp(estimates)>tolerance:
        reasons.append("split_disagreement")
    # A lid estimate with enough evidence can veto but not certify a fit.
    lid=evidence["all/lid_side"]
    if "minimum_px" in lid and (not lid["accepted"] or
           abs(lid["minimum_px"]-evidence["all/any"]["minimum_px"])>tolerance):
        reasons.append("lid_contradiction")
    return dict(tolerance_px=round(tolerance,7),groups=evidence,blocked=reasons,
                suggested_audit_px=None if reasons else evidence["all/any"]["minimum_px"],
                calibration_change=False,authority=False)
