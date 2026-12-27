"""Secondary E97 geometry probe, restricted to missing two-wall proposals.

Independent measurements come from dense native disparity blocks, paired raw
image registration and calibrated floor incidence. A single disparity offset
is a relative nuisance (Q6 minus image correspondences), not a modification of
the camera. A zero-point error shared by both channels cannot be removed this
way. The sparse production flat-panel test is *only* a final veto.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from geometry_v11 import burst, field_corner, field_solve, measure, panels
from geometry_v11.joint import bundle, current, facets, lines, uprights
from geometry_v11.optics import bootstrap, native, support
from geometry_v11.panels import need
from geometry_v11.quality import visibility, solid_evidence
from geometry_v11.v19 import discover_compact

import duel_br as br

PARENT = "a8ca6695f31de7546d8f3db70ae136c736305124fd917b1d1fb86b8648cdb4ec"
need(sha256(Path(br.__file__).read_text(encoding="utf-8").encode()).hexdigest() == PARENT,
     "changed_endpoint_solver")


def _interp(image, x, y):
    """Continuous bilinear samples. Cropped/invalid map taps are not filled."""
    h, w = image.shape
    need(np.isfinite(x).all() and np.isfinite(y).all() and np.min(x) >= 0. and
         np.max(x) < w-1 and np.min(y) >= 0. and np.max(y) < h-1, "outside_sensor")
    i, j = x.astype("i"), y.astype("i")
    du, dv = x-i, y-j
    return ((1.-dv)*((1.-du)*image[j,i]+du*image[j,i+1])
            + dv*((1.-du)*image[j+1,i]+du*image[j+1,i+1]))


def _warp(words, x, y):
    """Query the fixed Q4 optical grid without resampling the Q6 raster."""
    h, w = words.shape
    x, y = np.broadcast_arrays(x, y)
    need(words.ndim == 2 and words.dtype == np.uint32 and x.min() >= 0. and
         x.max() < w-1 and y.min() >= 0. and y.max() < h-1, "invalid_grid")
    i, j = x.astype("i"), y.astype("i")
    du, dv = x-i, y-j
    xx, yy = np.zeros_like(x, dtype=float), np.zeros_like(y, dtype=float)
    for m,n,wgt in ((0,0,(1.-du)*(1.-dv)), (1,0,du*(1.-dv)),
                    (0,1,(1.-du)*dv), (1,1,du*dv)):
        word = words[j+n, i+m]
        need((word != 0xffffffff).all(), "map_hole")
        pos = word >> 8
        xx += wgt*(pos % w + (word & 15)/16.)
        yy += wgt*(pos // w + ((word >> 4) & 15)/16.)
    return xx, yy


def _subpixel(sim, texture, shifts):
    """Parabolic peak on a localized NCC lobe, with ambiguity rejection."""
    i = np.arange(len(sim))
    best = sim.argmax(1)
    k = best.clip(1,len(shifts)-2)
    l, c, r = sim[i,k-1], sim[i,k], sim[i,k+1]
    den = 2.*c-l-r
    value = shifts[k]+(shifts[1]-shifts[0])*.5*(r-l)/np.maximum(den,1.e-9)
    rivals = np.where(np.abs(shifts-shifts[k,None])>=.50,sim,-np.inf).max(1)
    good = ((k==best)&(den>0.)&(c>.80)&(texture[i,k]>=4.)&(c-rivals>.012))
    return value,good


def _align(frames, maps, xy, shift, dx, dy):
    """Match independent raw halves after symmetric reprojection of each patch.

    shift is the predicted disparity *at the patch centre*. dx and dy are
    the two disparity slopes of its plane. The same local brightness offset
    and gain are eliminated independently on each side of the lens pair.
    """
    grid = np.arange(-1.125,1.126,.125)
    dv,du = np.mgrid[-2:3,-2:3].reshape(2,1,1,25)
    xx=xy[:,0,None,None]+du+grid[None,:,None]*.5
    yy=xy[:,1,None,None]+dv
    # Horizontal change of inverse range over a patch must follow the same
    # plane as the centre. Do not translate a slanted wall as a flat card.
    disp=(shift[:,None,None]+dx[:,None,None]*(xx-xy[:,0,None,None])
          +dy[:,None,None]*dv+grid[None,:,None])
    left=_warp(maps[...,0],xx,yy)
    right=_warp(maps[...,1],xx-disp,yy)
    halves=[]
    for group in (frames[:4],frames[4:]):
        data=[]
        for eye,coords in zip(("raw_left","raw_right"),(left,right)):
            img=sum(np.asarray(f[eye],float) for f in group)*.25
            patch=_interp(img,*coords)
            data.append(patch-patch.mean(2,keepdims=True))
        a,b=data
        sa=np.linalg.norm(a,axis=2)
        sb=np.linalg.norm(b,axis=2)
        corr=(a*b).sum(2)/np.maximum(1.e-9,sa*sb)
        halves.append(_subpixel(corr,np.minimum(sa,sb)/5.,grid))
    (u,ok),(v,held)=halves
    return .5*(u+v), ok & held & (abs(u-v)<.20)


@dataclass
class Observations:
    rays: np.ndarray
    face: np.ndarray
    d: np.ndarray
    sigma: np.ndarray

    def prediction(self, cam, vertices):
        normals,_=lines.basis(vertices)
        normal=normals[self.face]
        den=normal@vertices[0]
        need(not len(den) or np.min(abs(den))>1., "grazing_face")
        return cam["fx"]*cam["baseline_mm"]*np.sum(normal*self.rays,axis=1)/den


def _blocks(frames, maps, ev, cam, corners):
    """One central native observation and at most one raw patch per cell.

    Interior ownership uses eroded visible facets. Cells are in native pixel
    coordinates. The raw match does not use Q6 magnitude to choose a shift.
    """
    q, valid = ev.observed
    uv=lines.projection(corners,cam)[0]
    normals,_=lines.basis(corners)
    fb=cam["fx"]*cam["baseline_mm"]
    amplitude=cv2.Sobel(ev.eyes[0],cv2.CV_32F,1,0,ksize=3)
    gradient=cv2.boxFilter(abs(amplitude),-1,(5,5))
    native_rows=[]
    patches=[]
    counts=[]
    for k,side in ((1,4),(2,2)):
        poly=uv[[0,side,side+1,1]]
        inside=np.zeros(q.shape,"u1")
        cv2.fillConvexPoly(inside,np.rint(poly*16).astype("i"),1,shift=4)
        y,x=np.nonzero(valid & (cv2.distanceTransform(inside,cv2.DIST_L2,5)>=5.5))
        need(len(x)>=20, "too_few_interior_pixels")
        xy=np.c_[x,y]
        rays=panels.rays(xy,cam)
        plane=fb*normals[k]/(corners[0]@normals[k])
        predicted=rays@plane
        measured=q[y,x]/64.-cam["d_cx"]
        error=measured-predicted
        cells=(y//11)*64+x//11
        sort=np.lexsort((error,cells))
        ids=np.split(sort,np.flatnonzero(np.diff(cells[sort]))+1)
        kept=0
        for group in ids:
            if len(group)<5:
                continue
            i=group[len(group)//2]
            # The block retains the central *measured* ray, not an
            # extrapolation of its neighbours to an empty middle pixel.
            scatter=np.median(abs(error[group]-error[i]))*1.4826
            native_rows.append([*rays[i],k,measured[i],np.hypot(.12,scatter)])
            j=group[np.argmax(gradient[y[group],x[group]])]
            patches.append([x[j],y[j],k,predicted[j],plane[0]/cam["fx"],plane[1]/cam["fy"]])
            kept+=1
        counts.append(kept)
    need(min(counts)>=4, "too_few_independent_cells")
    records=np.array(native_rows)
    surface=Observations(records[:,:3],records[:,3].astype(int),records[:,4],records[:,5])
    pts=np.array(patches)
    if len(pts)>256:
        pts=pts[np.rint(np.linspace(0,len(pts)-1,256)).astype(int)]
    offsets,good=_align(frames,maps,pts[:,:2],pts[:,3]+cam["d_cx"],pts[:,4],pts[:,5])
    it=pts[good]
    optical=Observations(panels.rays(it[:,:2],cam),it[:,2].astype(int),it[:,3]+offsets[good],
                         np.full(len(it),.16))
    return surface,optical


def _crease(frames,maps,cam,corners):
    """Registration at the shared physical seam, not at occluding outer walls."""
    uv=lines.projection(corners,cam)
    length=float(np.linalg.norm(uv[:,0]-uv[:,1],axis=1).min())
    need(length>20.,"short_crease")
    s=np.linspace(.12,.88,max(2,int(.76*length/11.)))
    xy=uv[0,0]+s[:,None]*(uv[0,1]-uv[0,0])
    disparity=cam["fx"]*cam["baseline_mm"]/corners[:2,2]
    d=disparity[0]+s*(disparity[1]-disparity[0])
    rise=uv[0,1,1]-uv[0,0,1]
    need(abs(rise)>10.,"nonvertical_crease")
    dy=np.full_like(d,(disparity[1]-disparity[0])/rise)
    offset,valid=_align(frames,maps,xy,d+cam["d_cx"],np.zeros_like(d),dy)
    return s[valid],(d+offset)[valid]


def _ground(chart,bias):
    # d_native = d_optical + bias. The fitted floor in inverse depth is
    # corrected consistently with both object planes during this trial.
    fb=chart.F*chart.B
    plane=-fb*chart.n/chart.h - np.array([0.,0.,bias])
    scale=np.linalg.norm(plane)
    return -plane/scale,fb/scale


def _fit(frames,maps,chart,ev,corners,trace):
    """Single physical MAP solve, no sparse production score in this loss."""
    cam=chart.cam
    pixel,photo=_blocks(frames,maps,ev,cam,corners)
    fraction,stamp=_crease(frames,maps,cam,corners)
    trace["seam_blocks"]=len(stamp)
    coord=bundle.Local(chart,corners)
    edge=lines.extract(ev.eyes,corners,cam,3.25)
    trace.update(native_cells=[int(np.sum(pixel.face==k)) for k in (1,2)],
                 registered=[int(np.sum(photo.face==k)) for k in (1,2)])
    need(len(stamp)+len(photo.d)>=4, "insufficient_raw_registration")
    def residual(p):
        c=coord.model(p[:9])
        b=p[9]
        normal,height=_ground(chart,b)
        optical=edge.distance(lines.projection(c,cam))
        up=(c[1]-c[0])/np.linalg.norm(c[1]-c[0])
        floor=normal@c[[0,2,4,6]].mean(0)+height
        first,second=chart.F*chart.B/c[:2,2]
        crease=(first+fraction*(second-first)-stamp)/.18
        return np.r_[crease,((pixel.prediction(cam,c)+b-pixel.d)/pixel.sigma),
                     ((photo.prediction(cam,c)-photo.d)/photo.sigma),
                     (optical/edge.spread).ravel(),np.cross(up,normal)/np.deg2rad(.5),
                     floor/max(3.,.005*c[0,2]),b/.15]
    lim=np.r_[6.,6.,min(.65,.08*coord.center[2]/coord.delta),np.repeat(.13*coord.width,3),
              np.minimum(.20*coord.sizes/coord.scale,12.),.45]
    sol=least_squares(residual,np.zeros(10),bounds=(-lim,lim),loss="soft_l1",
                      f_scale=1.,x_scale="jac",max_nfev=35,ftol=1.e-6,xtol=1.e-6)
    need(sol.success and not sol.active_mask.any(), "unconstrained_range")
    result=coord.model(sol.x[:9])
    singular=np.linalg.svd(sol.jac,compute_uv=False)
    need(singular[-1]>1.e-4, "rank_defect")
    cov=np.linalg.inv(sol.jac.T@sol.jac)
    trace.update(offset_px=float(sol.x[9]),scale_adjustment_px=float(sol.x[2]),
                 nominal_sigma_px=float(np.sqrt(cov[2,2])),offset_sigma_px=float(np.sqrt(cov[9,9])),
                 rho=float(cov[2,9]/np.sqrt(cov[2,2]*cov[9,9])),
                 median_native_px=float(np.median(abs(pixel.prediction(cam,result)+sol.x[9]-pixel.d))),
                 median_photo_px=float(np.median(abs(photo.prediction(cam,result)-photo.d))) if len(photo.d) else None)
    return result


def _support(frames,cam):
    moving=burst.check([(fr["raw_left"].copy(),fr["raw_right"].copy()) for fr in frames])
    need(moving<=1.,"moved_surface")
    ev=native.Evidence(frames)
    chart,_=support.fit(ev,cam,moving)
    q,valid=ev.observed
    y,x=np.nonzero(valid)
    need(len(x)>=64,"missing_disparity")
    u,v,d=chart.chart(np.c_[x,y],q[y,x]/64.)
    rise=chart.h*d/chart.B-v
    cloud=field_corner.Cloud(u,v,d,rise).select((rise>7.)&(v>0.)&(d>0.))
    wall=bootstrap.planes(chart,cloud)[0]
    obs=br._initial(chart,ev,wall)
    need(obs[2],"missing_crease")
    candidates,score,_,_,_=br._walls(chart,ev,wall,obs)
    return chart,ev,candidates,score


def _hinge_check(frames,cam,corners,ev):
    view=lines.facing(corners,cam)
    need(view[0,1:].all() and not view[1,0],"unresolved_faces")
    hinge=br._hinge(frames,cam,corners)
    need(hinge[:,0].min()>.5,"weak_shared_crease")
    need(hinge[:,1].min()>1. and hinge[:,2].min()>1.,"continuing_contour")
    need(hinge[:,3].min()>.5 and hinge[:,4].min()>1.,"weak_floor_kink")
    transfer=br._time_transfer(ev,cam,corners)
    need(np.min(transfer[:,0])>2./64. and np.min(transfer[:,1])>.75,"indistinct_planes")


def _nominate(frames,cam,chart,ev,columns,candidates,score,trace):
    """BR's optical alternatives. No sparse single-plane score enters here."""
    seen=[]
    finalists=[]
    blocked={}
    for i in np.argsort(-score):
        if score[i]<score.max()*.85:
            break
        signature=lines.projection(candidates[i],cam)[0,[0,2,4],0]
        if any(np.max(abs(signature-key))<3. for key in seen):
            continue
        need(len(seen)<18,"ambiguous_contour")
        seen.append(signature)
        try:
            c=br.old._bundle(chart,ev,candidates[i],{})
            _hinge_check(frames,cam,c,ev)
            model=measure.geometry(lines.basis(c)[1][[1,2,0]],c,cam)
            outline=facets.outlines(chart,ev.eyes,model)
            need(outline["boundary"]>.28 and outline["corner"]>.25 and
                 outline["short_arc"]>.15 and outline["fold"]>.12,"weak_outer_profile")
            need(max(facets.continuation(chart,columns,c))<=4,"wall_continues")
            field_solve.witness(c,frames,cam)
        except measure.NUMERIC as err:
            reason=str(err)[:72] or "invalid"
            blocked[reason]=blocked.get(reason,0)+1
            continue
        finalists.append((c,float(score[i])))
    trace.update(optical_hypotheses=len(seen),preblocked=blocked,nominees=len(finalists))
    need(finalists,"missing_corroborated_hinge")
    return finalists


def _certify(frames,cam,chart,ev,columns,corners,merit,stats):
    """Defer projection refinement and every hard veto to the original path."""
    seed=measure.geometry(lines.basis(corners)[1][[1,2,0]],corners,cam)
    box,proof=bootstrap.evaluate(chart,*ev.observed,ev.eyes,columns,(merit,None,seed,None))
    c=np.asarray(box["corners"])
    # Check presence of the original hard controls independently of final
    # selection. They can veto this same winner, never select another one.
    stats.update(production_score=float(proof["score"]),terminal_flat=proof["flat_test"],
                 optical_px=proof["fit"]["optical_after_px"],
                 native_px=proof["fit"]["native_after_px"],
                 front_shift_px=proof["fit"]["pixel_shift"])
    observed=field_solve.witness(c,frames,cam)
    votes=[row for pair in observed.values() for row in pair]
    stats.update(min_native_fraction=min(v["fraction"] for v in votes),
                 min_native_cells=min(v["cells"] for v in votes))
    prop=dict(box,method="facets")
    engine=current.Refit(chart,ev.eyes,*ev.observed,prop)
    visibility.check(frames,cam,prop)
    solid_evidence.check(prop,cam,ev.eyes,ev.observed,refit=engine)
    halves=discover_compact.temporal_conflict(ev,engine)
    need(len(halves)>=2,"incomplete_temporal_faces")
    stats["temporal_faces"]=len(halves)
    _hinge_check(frames,cam,c,ev)
    return box,dict(proof,observations=observed)


def _recover(frames,cam,maps,trace):
    chart,ev,proposals,score=_support(frames,cam)
    columns=uprights.accumulate(chart,*ev.observed)
    finalists=_nominate(frames,cam,chart,ev,columns,proposals,score,trace)
    # All MAP estimates are frozen before the original tests can run.
    diagnostics=[]
    trace["audit"]=diagnostics
    fitted=[]
    for seed,merit in finalists:
        item={}
        diagnostics.append(item)
        fitted.append((_fit(frames,maps,chart,ev,seed,item),merit))
    certified=[_certify(frames,cam,chart,ev,columns,v,merit,info)
               for (v,merit),info in zip(fitted,diagnostics)]
    certified.sort(key=lambda data:-data[1]["score"])
    # This calls the production competition and sparse anti-panel tests. No
    # loser can be reconsidered if the selected geometry is not observable.
    response,_=facets.choose(certified)
    return response


def solve(frames,cam,maps,initial,baseline):
    info=dict(role="raw_pairs_and_native_planes",release=False)
    if initial is not None or baseline is not None:
        return dict(reason="already_nominated"),info
    try:
        return _recover(frames,cam,maps,info),info
    except measure.NUMERIC as err:
        return dict(reason=str(err)[:90] or "unresolved"),info
