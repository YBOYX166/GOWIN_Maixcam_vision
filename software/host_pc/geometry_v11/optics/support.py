"""Reuse native ray votes across floor estimation and solid inference."""
import numpy as np
from .. import field_support as fs, panels
from ..panels import need
from . import native


def _sample(evidence, slot, cam):
    fb = cam["fx"]*cam["baseline_mm"]
    h,w = evidence.med.shape[1:]
    last = evidence.items[slot]["disp_q"].astype("f")/64.-cam["d_cx"]
    scores = evidence.pool[slot]
    y,x = np.nonzero((scores>0)&fs.measurable(last,fb))
    # One priority winner per cell without sorting the full image. Preserve
    # reference RNG order, as well as the order of the winning cells.
    cell = (y//12)*((w+11)//12)+x//12
    rng = np.random.default_rng(44013)
    values = scores[y,x].astype(float)+rng.random(len(y))
    best = np.zeros(((w+11)//12)*((h+11)//12))
    np.maximum.at(best,cell,values)
    tops = np.flatnonzero(values==best[cell])
    need(len(tops)>=75,"sparse_confirmed_floor")
    keys = tops[np.unique(cell[tops],return_index=True)[1]]
    y,x = y[keys],x[keys]
    d = last[y,x].astype(float)
    return x,y,d,rng


def seed(evidence, slot, cam, *, numeric=None):
    """Share the entire geometric solver, including rank and coverage gates."""
    fb = cam["fx"]*cam["baseline_mm"]
    h,w = evidence.med.shape[1:]
    draw = _sample if numeric is None else numeric.sample
    x,y,d,rng = draw(evidence,slot,cam)
    rays = panels.rays(np.column_stack([x,y]),cam)
    ids = rng.integers(len(d),size=(5200,3))
    ids = ids[abs(np.linalg.det(rays[ids]))>.01]
    need(len(ids),"poor_sample_span")
    norm = np.linalg.solve(rays[ids],d[ids,None])[:,:,0]
    size = np.linalg.norm(norm,axis=1)
    norm = norm[(norm[:,1]>.45*size)&(norm[:,2]>.04*size)&(abs(norm[:,0])<.45*size)
                &(size>fb/4500.)&(size<fb/60.)]
    need(len(norm),"no_ground_direction")
    tol = np.clip(.013*d,.12,.50)
    point = .65+.6*(y>h*.55)+.2*(abs(x-cam["cx"])>.33*w)
    r, cols, errs, wt = rays.astype("f"),d[:,None].astype("f"),tol[:,None].astype("f"),point.astype("f")
    best = -1.
    for start in range(0,len(norm),192):
        pv = norm[start:start+192]
        if numeric is None:
            err = (r@pv.T.astype("f")-cols)/errs
            merit = np.maximum(0.,1.-err*err).T@wt
        else:
            merit = numeric.score(r,pv,cols,errs,wt)
        peak = merit.argmax()
        if merit[peak]>best:
            best = merit[peak]
            plane = pv[peak]
    for _ in range(5):
        fraction = (rays@plane-d)/tol
        weight = np.sqrt(point)*np.maximum(0.,1.-(fraction*.5)**2)
        plane,_,rank,_ = np.linalg.lstsq(rays*weight[:,None],d*weight,rcond=None)
        need(rank==3,"floor_singular")
    pred = rays@plane
    covered = fs.measurable(pred,fb)
    good = covered&(abs(d-pred)<tol)
    need(good.sum()>=max(50,covered.sum()*.12),"weak_floor_consensus")
    u,v = x[good],y[good]
    need(np.ptp(u)>.42*w and np.ptp(v)>.19*h and (v>.55*h).sum()>=30,"no_lower_span")
    need((np.histogram(u,6,(0,w))[0]>=4).sum()>=4,"no_horizontal_span")
    n = plane/np.linalg.norm(plane)
    need(n[1]>.45 and n[2]>.04 and abs(n[0])<.45,"wall_or_ceiling")
    return plane


def dense(evidence, slot, cam, *, numeric=None):
    start = (seed(evidence,slot,cam) if numeric is None else
             seed(evidence,slot,cam,numeric=numeric))
    h,w = evidence.med.shape[1:]
    fb = cam["fx"]*cam["baseline_mm"]
    disp = evidence.med[slot].astype("f8")/64.-cam["d_cx"]
    y,x = np.nonzero(evidence.pairs[slot]&fs.measurable(disp,fb))
    need(len(y)>=120,"too_few_floor_returns")
    z = disp[y,x]
    band = np.clip(.013*z,.12,.50)
    idx = y//12*((w+11)//12)+x//12
    region = .65+.6*(y>.55*h)+.2*(abs(x-cam["cx"])>.33*w)
    rows = np.column_stack([(x-cam["cx"])/cam["fx"],(y-cam["cy"])/cam["fy"],z,band,idx,region])
    plane = start
    for _ in range(8):
        gram, rhs = native.equations(rows,plane)
        need(np.linalg.cond(gram)<1.e5,"floor_ill_conditioned")
        result = np.linalg.solve(gram,rhs)
        delta = np.linalg.norm(result-plane)
        plane = result
        if delta<1.e-4:
            break
    norm = np.linalg.norm(plane)
    need(plane[1]>.45*norm and plane[2]>.04*norm and abs(plane[0])<.45*norm,"wall_or_ceiling")
    pred = rows[:,0]*plane[0]+rows[:,1]*plane[1]+plane[2]
    err = z-pred
    chosen = (abs(err)<band)&fs.measurable(pred,fb)
    cells = len(np.unique(idx[chosen]))
    need(cells>=50 and np.ptp(x[chosen])>.42*w and np.ptp(y[chosen])>.19*h and
         len(np.unique(idx[chosen&(y>.55*h)]))>=30,"partial_floor")
    noise = max(1./64., 1.4826*float(np.median(abs(err[chosen]-np.median(err[chosen])))))
    return plane, dict(height_mm=float(fb/norm), down_deg=float(np.rad2deg(np.arcsin(plane[2]/norm))),
                       normal=(-plane/norm).tolist(), cells=cells, sigma_px=noise)


def fit(evidence, cam, motion, *, numeric=None):
    need(0.<=motion<=1., "moved_surface")
    kwargs = {} if numeric is None else dict(numeric=numeric)
    plane, description = dense(evidence,0,cam,**kwargs)
    others = [dense(evidence,i,cam,**kwargs)[0] for i in (1,2)]
    xy = np.array([[x,y] for x in (0.,639.) for y in (240.,479.)])
    rays = panels.rays(xy,cam)
    spread = [float(np.max(abs(rays@(p-plane)))) for p in others]
    need(max(spread)<=max(.50,3.*description["sigma_px"]),"inconsistent_floor")
    chart = native.Chart((description["normal"],description["height_mm"]),cam)
    return chart,dict(description,split_error_px=spread,motion=float(motion))
