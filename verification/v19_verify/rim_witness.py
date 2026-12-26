"""Conservative confirmation of proposed vertical silhouettes. Research only.

Input is an existing native.Evidence and a rectified VGA D96 calibration.
No data access or depth filling. Half-burst medians are sampled on the left
integer grid. Both terminal grayscale pairs independently witness each line.
A failed test raises ValueError. Success never supplies an unobserved side,
moves a supplied vertex, or supersedes the production release checks.
"""
import numpy as np


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    _need(np.all(norm > 1e-6), "degenerate_rim")
    return v/norm


def _project(points, cam):
    _need(np.all(points[..., 2] > 0.), "behind_camera")
    z = points[..., 2:]
    left = points[..., :2]*[cam["fx"], cam["fy"]]/z+[cam["cx"], cam["cy"]]
    right = left.copy()
    right[..., 0] -= cam["fx"]*cam["baseline_mm"]/z[..., 0]+cam["d_cx"]
    return np.stack((left, right))


def _sample(image, xy):
    # Bilinear intensity only, with no extrapolation at a missing border.
    x, y = xy[..., 0], xy[..., 1]
    h, w = image.shape
    _need(np.all((x>=0)&(x<w-1)&(y>=0)&(y<h-1)), "truncated_rim")
    i, j = x.astype(int), y.astype(int)
    a, b = x-i, y-j
    return ((1.-b)*((1.-a)*image[j,i]+a*image[j,i+1])
            + b*((1.-a)*image[j+1,i]+a*image[j+1,i+1]))


def _geometry(cam, fold, end):
    _need(fold.shape == end.shape == (2,3) and np.all(np.isfinite([fold,end])),
          "invalid_rim")
    _need(min(cam["fx"],cam["fy"],cam["baseline_mm"]) > 0., "invalid_calibration")
    axis, upright = end[0]-fold[0], end[1]-end[0]
    _need(np.linalg.norm(fold[1]-fold[0]-upright)<1e-4 and
          abs(_unit(axis)@_unit(upright)) < .001, "nonrectangular_face")
    normal = _unit(np.cross(axis, upright))
    dist = normal@end[0]
    _need(dist*(dist-cam["baseline_mm"]*normal[0]) > 0., "one_eye_only")

    a, b = _project(fold, cam), _project(end, cam)
    step = b[:, 1]-b[:, 0]
    _need(np.all(abs(step[:,1])>=24.), "short_rim")
    # A depth edge has a different image normal in each eye. Orient each
    # normal from the shared fold toward the exterior of this same wall.
    n = _unit(step[:, [1,0]]*[1.,-1.])
    n *= np.sign(np.sum((b-a).mean(1)*n,axis=1,keepdims=True))
    span = np.sum((b-a)*n[:,None,:],axis=2)
    _need(span.min()>11. and n[0,0]*n[1,0]>.50, "edge_on_side")
    count = min(60, int(abs(step[0,1])*.72))
    rows = np.rint(b[0,0,1]+step[0,1]*np.linspace(.12,.88,count)).astype(int)
    _need(len(np.unique(rows))==count, "reused_rows")
    t = (rows-b[0,0,1])/step[0,1]
    centre = b[:, :1]+step[:, None]*t[None,:,None]
    return a,b,n,rows,centre,normal,dist


def _junctions(image, fold, end):
    # Both horizontal arms must actually terminate at this vertical line.
    # A printed vertical stripe often has a strong step on the entire face
    # but the upper or lower rim continues straight past it.
    tangent = _unit(end-fold)
    cross = tangent[:, [1,0]]*[-1.,1.]
    p = end[:,None]+tangent[:,None]*np.array([-6.,-4.,-2.5,2.5,4.,6.])[:,None]
    grad = _sample(image,p+1.4*cross[:,None])-_sample(image,p-1.4*cross[:,None])
    inside = abs(np.median(grad[:,:3],axis=1))
    outside = np.median(abs(grad[:,3:]),axis=1)
    return inside-outside


def _steps(image, centre, n):
    # Signed gradients and independent subpixel line centres. Polarity need
    # not match across cameras: the newly visible background can differ.
    x = np.arange(-5.,5.01,.5)
    p = centre[:,None]+n*x[:,None]
    grad = _sample(image,p+1.1*n)-_sample(image,p-1.1*n)
    core = abs(x)<=1.
    peak = grad[:,core]
    peak = peak[np.arange(len(peak)),abs(peak).argmax(1)]
    w = np.maximum(0.,grad*np.sign(peak[:,None])-.25*abs(peak[:,None]))**2
    w[:,abs(x)>2.5]=0.
    loc = (w@x)/np.maximum(1e-8,w.sum(1))
    intensity = [_sample(image,centre+s*n) for s in (-2.,2.)]
    step = intensity[1]-intensity[0]
    valid = (abs(peak)>=10.) & (abs(step)>=10.) & (step*peak>0.) & (abs(loc)<=1.15)
    rival = (abs(grad)>=np.maximum(10.,.85*abs(peak[:,None]))) & (abs(x)>=3.)
    return valid,loc,step,intensity[0],rival


def _depth(cam, geom, q, stable, frame):
    a,b,n,y,centre,normal,dist = geom
    # Horizontal epipolar scans at matched physical heights. Test the
    # disparity at the actual pixel, including the wall's slope; comparing
    # against a constant edge depth would wrongly accept a receding wall.
    xe = centre[:,:,0]
    code_edge = xe[0]-xe[1]
    _need(np.all((code_edge>0.) & (code_edge<96.)), "unobservable_rim")
    x = np.arange(max(0,int(xe[0].min())-127),min(q.shape[1],int(xe[0].max())+128))
    yy = y[:,None]
    median = q[yy,x].astype("i4")
    terminal = frame["disp_q"][yy,x].astype("i4")
    confirmed = ((frame["conf"][yy,x]&0xd2)==0xc2)
    raw = terminal/64.
    # Optical and depth witnesses refer to the SAME exposure. A half-window
    # median is an independent veto on that terminal sample, not a depth map
    # to copy over a missing code in the photograph being checked.
    good = (stable[yy,x] & confirmed & (median>0) & (median<6144) &
            (abs(median-terminal)<=16) & (raw>0.) & (raw<96.) & (x-raw>=3.))
    sl = n[0,0]*(x-xe[0,:,None])
    sr = n[1,0]*(x-raw-xe[1,:,None])
    ref = code_edge[:,None]
    slope = cam["baseline_mm"]*normal[0]/dist
    pred = ref+slope*(x-xe[0,:,None])
    same = good & (abs(raw-pred)<.50)
    inner = same & (sl<=-1.5) & (sl>=-9.) & (sr<=-1.)
    supported = (inner.sum(1)>=2) & (inner & (sl>=-6.)).any(1)

    # A nearer ray can intercept the predicted right rim even if its left
    # sample lies well outside the nominal contour. Include those rays.
    pred_r = ref+slope/(1.-slope)*(x-raw-xe[1,:,None])
    closer = good & (raw>ref+.75) & (
        ((sl>=-5.) & (sl<=10.) & ((sl>1.) | (raw>pred+.75))) |
        ((sr>=-5.) & (sr<=10.) & ((sr>1.) | (raw>pred_r+.75))))
    blocked = closer.sum(1)>=2
    same_out = same & (sl>=2.5) & (sl<=25.) & (sr>=1.)
    extended = same_out.sum(1)>=3

    # For a left silhouette a far ray at u-4 can still be hidden behind
    # the parcel in the right eye. Compare the two actual signed distances.
    # No invalid sample, or ray projecting inside either eye, counts as far.
    visible = np.minimum(sl,sr)
    far = good & (raw<ref-1.5) & (visible>=1.5) & ~same
    first = (far & (visible<=6.)).any(1)
    distant = (far & (visible>=9.) & (visible<=23.)).sum(1)>=2
    outer = first & distant & ((far & (visible<=9.)).sum(1)>=2)
    return supported,outer,blocked,extended


def _bands(mask):
    return [int(v.sum()) for v in np.array_split(mask,3)]


def _window(ev, cam, geom, slot, log):
    a,b,n,y,centre,_,_ = geom
    frame = ev.items[slot]
    images = (frame["left"],frame["right"])
    med, pairs = ev.med[slot],ev.pairs[slot]
    _need(med.shape==pairs.shape==frame["disp_q"].shape==frame["conf"].shape==(480,640)
          and med.dtype==frame["disp_q"].dtype==np.uint16 and frame["conf"].dtype==np.uint8 and
          pairs.dtype==bool and all(im.shape==med.shape and im.dtype==np.uint8
                                    for im in images), "invalid_layout")
    inside,far,blocked,extended = _depth(cam,geom,med,pairs,frame)
    log.update(interior=_bands(inside), background=_bands(far),
               blocked=_bands(blocked), extension=_bands(extended))
    _need(max(log["blocked"])<max(2, .05*len(y)), "foreground_occlusion")
    _need(max(log["extension"])<max(2, .05*len(y)), "wall_continues")

    tips = np.array([_junctions(im,f,e) for im,f,e in zip(images,a,b)])
    log["junction_drop"] = tips.tolist()
    _need(tips.min()>=8., "unconfirmed_junctions")
    steps = [_steps(im,c,d) for im,c,d in zip(images,centre,n)]
    good,loc,delta,gray,other = (np.stack(values) for values in zip(*steps))
    contrast = gray[0]-gray[1]
    _need(inside.any(), "no_inner_support")
    bias = float(np.median(contrast[inside]))
    _need(abs(bias)<30., "unrelated_foreground")
    reversed_sign = delta[0]*delta[1]<0.
    optical = (good.all(0) & (abs(loc[0]-loc[1])<=1.1) &
               (abs(contrast-bias)<16.) &
               (~reversed_sign | (abs(delta[0]-delta[1])>=24.)))
    rival = (other[0]&other[1]).any(1)
    geometric = inside & far & ~blocked & ~extended
    joint = geometric & optical
    log.update(optical=_bands(optical),joint=_bands(joint),rivals=_bands(rival),
               opposite_sign=int((joint & reversed_sign).sum()))
    # A rival often corrupts the candidate's local photometric agreement.
    # Do not prefilter it away with the very optical test it can defeat.
    _need((geometric & rival).sum()<max(3,.20*geometric.sum()), "competing_edges")
    _need(joint.sum()>=max(8,.27*len(y)) and min(log["joint"])>=2,
          "no_joint_rim_support")
    log["centre_px"] = np.median(loc[:,joint],axis=1).tolist()
    return joint,loc


def edge(ev, cam, fold, end, *, trace=None):
    """Confirm one terminal edge. fold and end are each [foot, cap] in mm."""
    log = {} if trace is None else trace
    log.clear()
    try:
        fold,end = np.asarray(fold,float),np.asarray(end,float)
        geom = _geometry(cam,fold,end)
        # Local sensitivity of the projected silhouette to changes along
        # the face. This is a conditioning diagnostic, not an accuracy bound.
        width = np.linalg.norm(end[0]-fold[0])
        span = np.sum((geom[1]-geom[0])*geom[2][:,None,:],axis=2)
        scale = width*end[:,2]/(span*fold[:,2])
        log.update(mm_per_px=scale.tolist(), max_fraction_per_px=float(scale.max()/width))
        log["windows"] = []
        result = []
        for slot in (1,2):
            detail = dict(slot=slot)
            log["windows"].append(detail)
            result.append(_window(ev,cam,geom,slot,detail))
        (m1,p1),(m2,p2) = result
        common = m1 & m2
        log["common"] = _bands(common)
        _need(common.sum()>=max(6,.16*len(m1)) and min(log["common"])>0,
              "disjoint_rim_evidence")
        drift = float(np.percentile(abs(p1[:,common]-p2[:,common]),90))
        log["drift_px"] = drift
        _need(drift<.8, "moving_rim")
        return log
    except ValueError as err:
        log["reason"] = str(err)
        raise


def profile(ev, cam, face, *, side, position, trace=None):
    """Check the offset returned by folda_dev.profile without changing it."""
    origin = face.distance*face.normal+face.fold*face.tangent
    fold = origin+np.array([face.foot,face.cap])[:,None]*face.up
    axis = face.normal if side else face.tangent
    _need(np.isfinite(position) and position>0., "invalid_offset")
    return float(position),edge(ev,cam,fold,fold+position*axis,trace=trace)


def check(ev, cam, corners, *, trace=None):
    """Confirm both visible exterior edges in the geometry_v11 vertex order."""
    c = np.asarray(corners,float)
    _need(c.shape==(8,3), "invalid_corners")
    log = {} if trace is None else trace
    log.clear()
    for i in (2,4):
        detail = {}
        log[str(i)] = detail
        edge(ev,cam,c[:2],c[i:i+2],trace=detail)
    return log
