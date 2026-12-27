"""Optional fixed-camera fit using the empty view only for exterior radiance.

Fit the transition from material to visible background in both eyes, with
separate nuisance brightnesses for the object and any local shadow. No old
disparities, size presets, range buckets or previous poses enter the fit.
"""
from functools import lru_cache
import numpy as np
from scipy.special import ndtr
from geometry_v11 import measure
from geometry_v11.field_lab import background
from geometry_v11.joint import lines, current
from geometry_v11.optics import projective as pg
from geometry_v11.panels import need
from geometry_v11.quality import slabs, solid_evidence, visibility
from geometry_v11.v19 import acquire, refine


@lru_cache(maxsize=1)
def bank():
    import precision_benchmark
    return precision_benchmark.empty_bank()


T = np.arange(-8.,8.25,.5)
OFFSETS = np.arange(-4.,4.125,.25)


def profile(observed, back, noise):
    # I = w F + (1-w) (B + s). F is local parcel brightness, s the
    # shadow shift. Regularise the latter to discourage following ink
    # on a box against a freely chosen background.
    sig = max(1.5, float(noise))
    energy, contrast, shade = [], [], []
    for width in (.85, 1.5):
        w = ndtr((OFFSETS[:,None]-T[None])/width)
        basis = np.stack([w,1.-w],axis=-1)
        h = basis.transpose(0,2,1)@basis
        h[:,1,1] += .35
        y = observed[:,None,:]-(1.-w)*back[:,None,:]
        rhs = np.einsum("qsi,nqs->nqi",basis,y)
        x = np.einsum("qij,nqj->nqi",np.linalg.inv(h),rhs)
        err = np.maximum(0.,np.sum(y*y,axis=2)-np.sum(rhs*x,axis=2))
        energy.append(err)
        contrast.append(x[:,:,0]-x[:,:,1]-back[:,len(T)//2,None])
        shade.append(x[:,:,1])
    loss = np.minimum(*energy)
    i, j = np.arange(len(back)), np.argmin(loss,axis=1)
    z = np.argmin(np.stack(energy)[:,i,j],axis=0)
    level = np.stack(contrast)[z,i,j]
    shadow = np.stack(shade)[z,i,j]
    fit = np.sqrt(loss[i,j]/len(T))
    second = np.min(np.where(abs(np.arange(len(OFFSETS))-j[:,None])>=4,loss,np.inf),axis=1)
    good = ((j>0)&(j<len(OFFSETS)-1)&(abs(level)>max(6.,2.*sig))&
            (fit<np.hypot(2.*sig,.12*level))&(abs(shadow)<max(12.,sig*5.))&
            (second-loss[i,j]>4.*np.maximum(sig,fit)**2))
    low, mid, high = (loss[i,np.clip(j+t,0,len(OFFSETS)-1)] for t in (-1,0,1))
    dx = .125*(low-high)/np.maximum(low+high-2*mid,1.e-10)
    return OFFSETS[j]+np.clip(dx,-.125,.125), good, np.sign(level)

def edges(frames, match, pose):
    p, cam = pose.points(), pose.cam
    uv = lines.projection(p,cam)
    eyes = [[np.mean([f[k] for f in part],axis=0,dtype="f") for part in (frames[:4],frames[4:])]
            for k in ("left","right")]
    ids, xy, weights = [], [], []
    for a,b,outer in lines.visible(p,cam):
        if not outer:
            continue
        delta = uv[:,b]-uv[:,a]
        length = np.linalg.norm(delta,axis=1)
        count = min(36,int(min(length)/5))
        if count<4:
            continue
        normal = delta[:,::-1]*[-1.,1.]/length[:,None]
        inward = np.sum((uv.mean(1)-uv[:,a])*normal,axis=1)
        normal *= -np.sign(inward)[:,None]
        t = np.linspace(.12,.88,count)
        on = lines.projection(p[a]+(p[b]-p[a])*t[:,None],cam)
        xy_grid = on[:,:,None,:]+normal[:,None,None,:]*T[None,None,:,None]
        valid = np.all((xy_grid>1.)&(xy_grid<[638.,478.]),axis=(0,2,3))
        offsets = []
        for eye, ((back, _, _, noise), pair) in enumerate(zip(match.lights,eyes,strict=True)):
            grid = xy_grid[eye]
            valid &= np.min(lines.sample(match.valid.astype("f"),grid),axis=1)>.999
            bg = lines.sample(back.astype("f"),grid)
            obs = [profile(lines.sample(image,grid),bg,noise) for image in pair]
            (u,ok,sign),(v,test,again) = obs
            valid &= ok&test&(sign==again)&(abs(u-v)<.75)
            offsets.append((u+v)*.5)
        d = np.array(offsets)
        valid &= abs(d[0]-d[1])<1.
        if valid.sum()<3 or np.ptp(t[valid])<.3:
            continue
        estimate = np.median(d[:,valid],axis=1)
        valid &= np.max(abs(d-estimate[:,None]),axis=0)<1.5
        if valid.sum()<3 or np.ptp(t[valid])<.3:
            continue
        # Limit the contribution of many adjacent pixels on one stroke.
        m = int(valid.sum())
        ids.extend([(a,b)]*m)
        xy.append(on[:,valid]+d[:,valid,None]*normal[:,None])
        weights.extend([.45*np.sqrt(1.+m/8.)]*m)
    need(len(xy)>=2,"few_confirmed_background_edges")
    r = lines.Lines(np.array(ids),np.concatenate(xy,axis=1),np.array(weights),None,None,None)
    return r, len(xy)


def solve(frames,cam,maps,initial,baseline):
    info = {"optional_blank":True}
    try:
        import dev_roll as d
        need(baseline is not None and initial is not None and
             baseline.trace.get("floor_observed",False),"no_metric_anchor")
        ev,chart = baseline.evidence,baseline.chart
        current_key = d.digest(frames)
        blanks = [r for digest,r in bank().items() if digest!=current_key]
        match = background.best_reference(blanks,ev.eyes,chart,baseline.trace["floor"])
        info["alignment_px"] = max(r["p90_px"] for r in match.proof["eyes"])
        pose = pg.Pose.read(baseline.proposal["corners"],cam)
        support,n = edges(frames, match, pose)
        info.update(edges=n, stations=len(support.edges))
        system = slabs.preparation(chart,ev.eyes,*ev.observed,initial.proposal,photometry=False)
        new = slabs.System(chart,pose,system.data,[*system.groups,support],system.delta,
                           {},baseline.proposal["method"])
        proposed = new.solve()
        model = pg.Pose.read(proposed["corners"],cam)
        first = system.seed
        if not np.array_equal(lines.facing(pose.points(),cam),lines.facing(model.points(),cam)):
            raise ValueError("visibility_changed")
        base = float(np.median(abs(system.data.error(first.points(),cam))))
        # Compare to the same initial geometry with the old objective as
        # well as with the new radiance edges. No transfer of metric scale.
        cap = refine._cost(system,first)
        checks = dict(before=base,objective=[cap,cap])
        x,_ = refine._admit(system,model,proposed,checks)
        uv = lines.projection(model.points(),cam)
        old = lines.projection(pose.points(),cam)
        need(np.median(abs(support.distance(uv)))<np.median(abs(support.distance(old))),
             "no_silhouette_gain")
        if baseline.zones is not None:
            baseline.zones.disjoint(x)
        engine = current.Refit(chart,ev.eyes,*ev.observed,x)
        visibility.check(frames,cam,x)
        solid_evidence.check(x,cam,ev.eyes,ev.observed,refit=engine)
        acquire.half_check({},ev,engine,review=True)
        return x,info
    except measure.NUMERIC as exc:
        return dict(reason=str(exc)[:80] or "invalid"),info
