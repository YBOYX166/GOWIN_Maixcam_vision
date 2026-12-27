"""Stereo motion about a fixed vertical pivot, with unknown shape and range.

Use only surviving LK landmarks with a native depth at BOTH stops. Source
disparity uncertainty is marginalized in projection. Intermediate frames
are separately tested around the inferred pivot, including during motion.
"""
from dataclasses import dataclass

import cv2
import numpy as np

from .flow import MIN_TRACKS, appearance, _enough
from .scene import need

# Native pixels (1.5 = two-way LK guard on the half raster). The Q6 error
# budget is in *disparity pixels*, independent of range and printed size.
SIGMA_D=.35
SIGMA_U=1.5
LIMIT=3.5


def rows(s,ids):
    loc=np.searchsorted(s.ids,ids)
    need(np.all(loc<len(s.ids)) and np.array_equal(s.ids[loc],ids),"broken_track")
    return loc


@dataclass
class Stop:
    first: int
    last: int
    ids: np.ndarray
    xy: np.ndarray
    depth: np.ndarray
    patches: np.ndarray
    box: tuple
    normal: np.ndarray


def stop(steps):
    need(len(steps)==11 and all(k.stable for k in steps[1:]),"not_stationary")
    a,b=steps[0],steps[-1]
    ids=np.intersect1d(a.ids,b.ids,assume_unique=True)
    need(len(ids)>=MIN_TRACKS,"disjoint_static_anchors")
    indexes=[rows(s,ids) for s in steps]
    d=np.stack([s.depth[i] for s,i in zip(steps,indexes,strict=True)])
    count=np.isfinite(d).sum(0)
    good=count>len(steps)//2
    need(good.sum()>=MIN_TRACKS,"too_few_stereo_anchors")
    d=np.nanmedian(d[:,good],axis=0)
    patches=np.mean([s.patch[i[good]] for s,i in zip(steps,indexes,strict=True)],axis=0)
    xy=b.xy[indexes[-1][good]]
    need(_enough(xy,b.box),"static_anchors_coincident")
    return Stop(a.seq,b.seq,ids[good],xy,d,patches,b.box,b.normal)


def _basis(normal):
    u=np.array([1.,0.,0.])-normal[0]*normal
    u/=np.linalg.norm(u)
    return np.stack([u,np.cross(u,normal),normal])


def _rot(theta):
    c=np.cos(theta)
    s=np.sin(theta)
    return (np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]]),
            np.array([[-s,c,0.],[-c,-s,0.],[0.,0.,0.]]))


def _pixels(xy,depth):
    return np.column_stack([xy.astype(float)*2.+.5,depth])


def _points(uvd,cam):
    z=cam["fx"]*cam["baseline_mm"]/uvd[:,2]
    return np.column_stack([(uvd[:,0]-cam["cx"])*z/cam["fx"],
                            (uvd[:,1]-cam["cy"])*z/cam["fy"],z])


def _stats(error,slope):
    # Schur complement of one unknown input disparity per landmark.
    # slope measures the effect of one sigma of source disparity error.
    denom=1.+(slope*slope).sum(-1)
    reduced=error-slope*((error*slope).sum(-1)/denom)[...,None]
    sq=np.maximum(0.,(error*reduced).sum(-1))
    return sq,reduced,denom


def _iterate(guess,local,code,next_obs,frame,cam):
    angle,tx,tz=guess
    R,dR=_rot(angle)
    without=local@R@frame
    estimate=without+np.array([tx,tz])@frame[:2]
    z=estimate[:,2]
    need(np.all(z>0.),"nonpositive_prediction")
    projected=estimate[:,:2]*[cam["fx"],cam["fy"]]/z[:,None]
    expected=np.column_stack([projected+[cam["cx"],cam["cy"]],
                              cam["fx"]*cam["baseline_mm"]/z])
    deriv=np.zeros((len(z),3,3))
    deriv[:,0,0]=cam["fx"]/z/SIGMA_U
    deriv[:,1,1]=cam["fy"]/z/SIGMA_U
    deriv[:,:2,2]=-projected/z[:,None]/SIGMA_U
    deriv[:,2,2]=-expected[:,2]/z/SIGMA_D
    err=(expected-next_obs)/[SIGMA_U,SIGMA_U,SIGMA_D]
    # Marginalize source depth, while retaining both eyes' observed Q6.
    slope=(deriv@without[:,:,None])[...,0]*(-SIGMA_D/code)[:,None]
    sq,eff,den=_stats(err,slope)
    direction=local@dR@frame
    jac=np.empty_like(deriv)
    jac[:,:,0]=(deriv@direction[:,:,None])[...,0]
    jac[:,:,1:]=deriv@frame[:2].T
    perp=jac-slope[:,:,None]*(((jac*slope[:,:,None]).sum(1))/den[:,None])[:,None,:]
    robust=1./(1.+sq/9.)
    lhs=(jac*robust[:,None,None]).reshape(-1,3).T
    hess=lhs@perp.reshape(-1,3)
    return hess,lhs@eff.ravel(),sq


def _fit(a,b,ia,ib,cam):
    basis=_basis(a.normal)
    start=_pixels(a.xy[ia],a.depth[ia])
    end=_pixels(b.xy[ib],b.depth[ib])
    source=_points(start,cam)@basis.T
    target=_points(end,cam)@basis.T
    x,y=(z[:,:2]-z[:,:2].mean(0) for z in (source,target))
    skew=(x[:,0]*y[:,1]-x[:,1]*y[:,0]).sum()
    angle=np.arctan2(skew,(x*y).sum())
    R,_=_rot(angle)
    guess=np.r_[angle,(target-source@R).mean(0)[:2]]
    for _ in range(6):
        h,g,_=_iterate(guess,source,start[:,2],end,basis,cam)
        step=np.linalg.solve(h,g)
        need(np.isfinite(step).all() and abs(step[0])<=.5,"unstable_rotation")
        guess-=step
        if np.linalg.norm(step)<1e-4:
            break
    h,g,sq=_iterate(guess,source,start[:,2],end,basis,cam)
    keep=sq<=LIMIT**2
    need(keep.sum()>=max(MIN_TRACKS,.7*len(keep)) and
         _enough(a.xy[ia[keep]],a.box) and _enough(b.xy[ib[keep]],b.box),
         "not_a_rigid_turn")
    angle=guess[0]
    need(np.radians(15.)<=abs(angle)<np.pi/2,"not_a_distinct_turn")
    normalised=h/np.sqrt(np.outer(h.diagonal(),h.diagonal()))
    need(np.linalg.cond(normalised)<1e5,"turn_degenerate")
    covariance=np.linalg.inv(h)*max(1.,np.median(sq)/2.37)
    uncertainty=np.sqrt(covariance[0,0])
    need(uncertainty<np.radians(3.),"turn_uncertain")
    R,D=_rot(angle)
    undo=np.linalg.inv(np.eye(2)-R[:2,:2])
    pivot=guess[1:]@undo
    # Propagate fit uncertainty into the common-ground pivot. This checks
    # geometry only and never returns a physical size or a position.
    gradient=np.vstack([pivot@D[:2,:2],np.eye(2)])@undo
    variance=gradient.T@covariance@gradient
    radii=np.linalg.norm(source[keep,:2]-pivot,axis=1)
    extent=np.linalg.norm(np.ptp(source[keep,:2],axis=0))
    need(np.median(radii)<1.5*extent and np.sqrt(np.trace(variance))<.25*extent,
         "pivot_unobservable")
    trace=dict(turn_deg=round(float(np.degrees(angle)),3),
               sigma_deg=round(float(np.degrees(uncertainty)),3),
               support=int(keep.sum()),surviving=int(len(keep)),
               median_standard_error=round(float(np.sqrt(np.median(sq))),3))
    return keep,angle,pivot,variance,extent,trace


def _footprints(a,b):
    """Local projected tangents from neighbouring rigid inliers alone.

    A printed patch foreshortens under yaw. Compare its common accessible
    area in both views without ever optimizing or rematching on intensity.
    """
    left=a[None,:,:]-a[:,None,:]
    right=b[None,:,:]-b[:,None,:]
    distance=np.sum(left*left,axis=2)
    scale=np.maximum(np.partition(distance,6,axis=1)[:,6],1.)
    weights=(1.+distance/scale[:,None])**-2
    ridge=.03*scale[:,None,None]*np.eye(2)
    w=weights
    for _ in range(3):
        lhs=left.transpose(0,2,1)*w[:,None,:]
        tangent=np.linalg.solve(lhs@left+ridge,lhs@right+ridge)
        residual=left@tangent-right
        w=weights/(1.+np.sum(residual*residual,axis=2))
    u,s,v=np.linalg.svd(tangent)
    plausible=(s[:,1]>1./3.) & (s[:,0]<3.) & (np.linalg.det(tangent)>0.)
    # Contract along any direction that would otherwise require reading
    # outside the measured 9x9 patch. No extension of a texture or depth map.
    shrink=(u*np.minimum(1.,1./np.maximum(.1,s))[:,None,:])@u.transpose(0,2,1)
    return shrink,shrink@tangent,plausible


def _descriptor(patches,indices,warp):
    # flow._patch enumerates x first, y second. Transpose into raster order.
    n=len(patches)
    src=patches.reshape(n,9,9).transpose(0,2,1).reshape(-1,9)
    transform=np.tile(np.eye(2),(n,1,1))
    transform[indices]=warp
    uv=np.stack(np.mgrid[-3:4,-3:4],axis=-1).reshape(49,2)@transform
    uv=np.clip(uv,-4.,4.)+4.
    uv[:,:,1]+=np.arange(n)[:,None]*9
    return appearance(cv2.remap(src,uv.astype("f"),None,cv2.INTER_LINEAR))


def _print(a,b,ia,ib):
    # Only physically tracked correspondences are tested. Searching for the
    # most similar patch could falsely relabel repeated stripes as one object.
    left,right,plausible=_footprints(a.xy[ia],b.xy[ib])
    p,ok1=_descriptor(a.patches,ia,left)
    q,ok2=_descriptor(b.patches,ib,right)
    matrix=p@q.T
    ncc=matrix[ia,ib].copy()
    matrix[ia,ib]=-np.inf
    rival=np.maximum(matrix.max(1)[ia],matrix.max(0)[ib])
    agreement=(ncc>.55)&ok1[ia]&ok2[ib]&plausible
    unique=agreement & (ncc>rival+.035)
    need(agreement.sum()>=max(8,.4*len(ia)) and unique.sum()>=6,
         "ambiguous_or_changed_print")
    def spans(s,idx):
        x,y,r,v=s.box
        return min(np.ptp(s.xy[idx[unique]],axis=0)*2./[r-x,v-y])>=.18
    need(spans(a,ia) and spans(b,ib),"local_print_only")
    return (dict(distinct_patches=int(unique.sum()),matched_print=int(agreement.sum()),
                 median_patch_correlation=round(float(np.median(ncc)),3)),
            agreement,unique)


def _curve(start,end,world,pivot,theta,frame,cam,xy,depth):
    """Evaluate every exposure, jointly vectorized over a short chunk."""
    valid=np.isfinite(depth)
    need((valid.sum(1)>=max(6,.25*len(start))).all(),"trajectory_depth_hole")
    base=end[:,:2]-start[:,:2]
    denom=np.sum(base*base)
    need(denom>len(start),"turn_flow_unobservable")
    alpha=((xy-start[None,:,:2])*base).sum((1,2))/denom
    angle=np.clip(alpha,-.1,1.1)*theta
    x=world[:,0]-pivot[0]
    z=world[:,1]-pivot[1]
    h=world[:,2]
    f=np.array([cam["fx"],cam["fy"]])
    fb=cam["fx"]*cam["baseline_mm"]
    for k in range(4):
        c=np.cos(angle[:,None])
        s=np.sin(angle[:,None])
        dx=x*c-z*s
        dz=x*s+z*c
        points=((dx+pivot[0])[:,:,None]*frame[0]+(dz+pivot[1])[:,:,None]*frame[1]
                +h[:,None]*frame[2])
        distance=points[:,:,2]
        need((distance>0).all(),"trajectory_behind_camera")
        slope=points[:,:,:2]/distance[:,:,None]
        angular=dx[:,:,None]*frame[1]-dz[:,:,None]*frame[0]
        original=(points+(pivot[0]*(c-1.)-pivot[1]*s)[:,:,None]*frame[0]
                  +(pivot[0]*s+pivot[1]*(c-1.))[:,:,None]*frame[1])
        err=np.empty(points.shape)
        err[:,:,:2]=(slope*f+[cam["cx"],cam["cy"]]-xy)/SIGMA_U
        err[:,:,2]=np.where(valid,(fb/distance-depth)/SIGMA_D,0.)

        def gradient(g):
            d=np.empty(points.shape)
            d[:,:,:2]=(g[:,:,:2]-slope*g[:,:,2:])*f/distance[:,:,None]/SIGMA_U
            d[:,:,2]=np.where(valid,-fb*g[:,:,2]/distance**2/SIGMA_D,0.)
            return d

        du=gradient(original)*(-SIGMA_D/start[:,2])[None,:,None]
        sq,eff,den=_stats(err,du)
        if k<3:
            jac=gradient(angular)
            robust=1./(1.+sq/9.)
            norm=(jac*jac).sum(2)-(jac*du).sum(2)**2/den
            weight=(norm*robust).sum(1)
            need((weight>1.).all(),"no_motion_constraint")
            angle-=((jac*eff).sum(2)*robust).sum(1)/weight
    inlier=sq<=LIMIT**2
    direct=(inlier&valid).sum(1)
    need((inlier.mean(1)>=.65).all() and (direct>=6).all(),"nonrigid_intermediate")
    return angle,int(direct.min())


def bridge(steps,a,b,cam):
    linked,ia,ib=np.intersect1d(a.ids,b.ids,assume_unique=True,return_indices=True)
    need(len(linked)>=MIN_TRACKS,"no_persistent_tracks")
    keep,yaw,pivot,var,span,trace=_fit(a,b,ia,ib,cam)
    ia,ib=ia[keep],ib[keep]
    common=linked[keep]
    texture,agreement,distinct=_print(a,b,ia,ib)
    trace.update(texture)
    start=_pixels(a.xy[ia],a.depth[ia])
    end=_pixels(b.xy[ib],b.depth[ib])
    ref=_basis(a.normal)
    world=_points(start,cam)@ref.T
    angles=[]
    count=len(ia)
    for offset in range(0,len(steps),48):
        entries=steps[offset:offset+48]
        loc=[rows(s,common) for s in entries]
        xy=np.stack([s.xy[idx] for s,idx in zip(entries,loc,strict=True)])*2.+.5
        d=np.stack([s.depth[idx] for s,idx in zip(entries,loc,strict=True)])
        theta,smallest=_curve(start,end,world,pivot,yaw,ref,cam,xy,d)
        count=min(count,smallest)
        angles.extend(theta)
    angle=np.degrees(np.r_[0.,angles,yaw])*np.sign(yaw)
    need(angle.min()>-5. and angle.max()<angle[-1]+5. and
         np.max(abs(np.diff(angle)))<12., "interrupted_turn")
    need(sum(not s.stable for s in steps)>=3, "no_observed_motion")
    trace.update(frames=len(steps),min_direct_stereo=count,
                 largest_step_deg=round(float(np.max(abs(np.diff(angle)))),3))
    return trace,common,pivot,var,span,common[agreement],common[distinct]


def together(first,second):
    shared=np.intersect1d(first[1],second[1],assume_unique=True)
    need(len(shared)>=6,"no_common_tracks_across_three")
    printed=np.intersect1d(first[5],second[5],assume_unique=True)
    found=np.intersect1d(printed,np.union1d(first[6],second[6]),assume_unique=True)
    need(len(found)>=3,"no_distinct_print_across_three")
    change=first[2]-second[2]
    span=min(first[4],second[4])
    uncertainty=first[3]+second[3]+np.eye(2)*(.03*span)**2
    squared=float(change@np.linalg.solve(uncertainty,change))
    need(squared<=9.21 and np.linalg.norm(change)<=.25*span,"different_pivots")
    return dict(common_tracks=int(len(shared)),common_print=int(len(printed)),
                distinct_across_three=int(len(found)),pivot_normalized_sq=round(squared,3))
