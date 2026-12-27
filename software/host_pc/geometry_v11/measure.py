"""Same-observation metrology. No training data, depth generators or file I/O here."""
import math, time
import numpy as np
import cv2
from geometry_v10 import fast_location, strip_selection
from geometry_v10.signal_panel import check_signal
from udp_contest_v9 import reliable

PARAMS = ("fx", "fy", "cx", "cy", "baseline_mm", "d_cx")
PLANES = ("left", "right", "disp_q", "conf")
EDGES = [(i, i ^ b) for b in (1, 2, 4) for i in range(8) if i < (i ^ b)]
NUMERIC = (ValueError, np.linalg.LinAlgError, cv2.error, FloatingPointError)


def camera(geom):
    return {k:float(geom.cam[k]) for k in PARAMS}


def identity(f):
    return dict(id=f["frame_id"], tick=str(f["certificate"]["tick"]), epoch=f["cfg_epoch"],
                cal=f["calib_id"], generation=f["generation"], crc=f["crc32"])


def planes(f):
    # A contiguous, read-only view for each solver. Never hand a solver wire/config metadata.
    data = tuple(np.ascontiguousarray(f[k]) for k in PLANES)
    for v in data:
        v.flags.writeable = False
    return data


def compact(row):
    if not row or not row.get("found"):
        return dict(found=False, reason=(row or {}).get("reason", "no_target"))
    p = row["position"]
    v = np.array([*p["box"], p["u"], p["v"], *p["xyz_mm"]], float)
    if v.shape != (9,) or not np.isfinite(v).all() or v[8] <= 0 or min(v[2:4]-v[:2]) <= 0:
        raise ValueError("invalid_location")
    return dict(found=True, roi=v[:4].tolist(), uv=v[4:6].tolist(), xyz=v[6:9].tolist(),
                range_mm=float(np.linalg.norm(v[6:9])), method=row.get("route", row.get("method", "Q6")))


def geometry(dims, corners, cam, center=None, sensor=None):
    # Reprojection of the *same* rigid model into both cameras. Reject a
    # non-orthogonal, clipped or spliced model rather than closing it by eye.
    if sensor is None:
        # Older VGA cameras carry no size. Internal fits have the intrinsics
        # but no image buffer, so carry an explicit shape for other sensors.
        if ("width" in cam) != ("height" in cam):
            raise ValueError("incomplete_sensor_shape")
        sensor = (cam.get("width", 640), cam.get("height", 480))
        if not all(isinstance(n, (int, np.integer)) and not isinstance(n, bool)
                   and n > 0 for n in sensor):
            raise ValueError("invalid_sensor_shape")
    a = np.asarray(corners, np.float64)
    dims = np.asarray(dims, np.float64)
    if (a.shape!=(8,3) or dims.shape!=(3,) or not np.isfinite(a).all() or
            not np.isfinite(dims).all() or min(dims)<=0 or a[:,2].min()<=0):
        raise ValueError("invalid_cuboid")
    axes = a[[1,2,4]]-a[0]
    lengths = np.linalg.norm(axes,axis=1)
    expected = np.column_stack([(np.arange(8)&b)>0 for b in (1,2,4)])@axes+a[0]
    if not (np.allclose(a,expected,atol=.01,rtol=1.e-6) and
            np.allclose(axes@axes.T,np.diag(lengths**2),atol=.02,rtol=1.e-6) and
            np.allclose(sorted(lengths[1:]),sorted(dims[:2]),atol=.01) and
            abs(lengths[0]-dims[2])<=.01):
        raise ValueError("inconsistent_sides")
    xyz=a.mean(axis=0)
    if center is not None and not np.allclose(center,xyz,atol=.01,rtol=1.e-6):
        raise ValueError("displaced_center")
    uv=a[:,:2]/a[:,2,None]*[cam["fx"],cam["fy"]]+[cam["cx"],cam["cy"]]
    shift=cam["fx"]*cam["baseline_mm"]/a[:,2]+cam["d_cx"]
    right=uv.copy()
    right[:,0]-=shift
    if any(np.any(v<0) or np.any(v>=np.asarray(sensor)) for v in (uv,right)):
        raise ValueError("clipped_stereo")
    middle=xyz-[cam["baseline_mm"]*.5,0.,0.]
    return dict(dims=[float(max(dims[:2])),float(min(dims[:2])),float(dims[2])],
                volume_cm3=float(np.prod(dims)*.001), xyz=xyz.tolist(), range_mm=float(np.linalg.norm(xyz)),
                rig_range_mm=float(np.linalg.norm(middle)), corners=a.tolist(), left=uv.tolist(),
                right=right.tolist(), hidden_inferred=True, accuracy_verified=False)


def extract(shape,cam,sz):
    if shape.get("state")=="v9_retained":
        a=shape["station"]
        return geometry(a["dimensions_mm"],a["corners_xyz_mm"],cam,a["xyz_mm"],sz)
    if "candidate" in shape:
        a=shape["candidate"]
        return geometry(a["spans_mm"],a["corners_xyz_mm"],cam,a["xyz_mm"],sz)
    return None


def fast(data,cam):
    prior,fit,_=fast_location.preview(*data,cam)
    return dict(surface=compact(fit),evidence=prior.get("evidence"),prior=prior.get("reason"))


def rigid(data,cam):
    pos,shape,_,decision=strip_selection.review(*data,cam)
    loc=compact(pos)
    result=extract(shape,cam,data[0].shape[::-1])
    return dict(surface=loc,box=result,state=shape["state"],reason=shape.get("reason"),
                decision=decision["decision"],model=shape.get("candidate",{}).get("model"),
                checks=shape.get("limits",{}).get("questions",[]))


def legacy(data,cam,name):
    # Evaluation only. Include previous solvers without using their guesses
    # to initialise the new one, or selecting a method based on the answer.
    l,r,q,c=data
    if name=="joint_H":
        from metrology_v6 import measure_box_v6
        val=measure_box_v6(l,r,q,**cam,mode="joint_H",conf_u8=c)
    elif name=="v7":
        from metrology_v7 import measure_box_v7
        val=measure_box_v7(l,r,q,**cam,conf_u8=c)
    else:raise ValueError("method")
    if not val.get("valid"):
        return dict(reason=val.get("reject_reason","no_estimate"))
    dims=[float(val[k]) for k in ("L_mm","W_mm","H_mm")]
    if min(dims)<=0 or not np.isfinite(dims).all():raise ValueError("invalid_dims")
    return dict(dims=dims, reason="diagnostic")


def solve(f,geom,method,data=None):
    t=time.perf_counter()
    meta=identity(f)
    try:
        geom.identity(f)
        if data is None:data=planes(f)
        cam=camera(geom)
        if method=="fast":out=fast(data,cam)
        elif method=="rigid":out=rigid(data,cam)
        elif method in ("anchored","live_fast"):
            from .anchored import localize
            if method=="live_fast":
                c=f["certificate"]
                hw={k:c[k] for k in ("x0","y0","x1","y1","z_mm")} if (
                    c["found"] and c["loc_ok"] and not c["loc_error"]) else None
            else:hw=geom.check(f)["proposal"]
            if hw and check_signal(f["raw_left"],f["raw_right"],False)[1]:
                out=dict(reason="dim",surface=dict(found=False),box=None)
            else:
                out=localize(data,cam,hw)
                if method=="live_fast" and not out["surface"]["found"]:
                    trial=out["reason"]
                    out=dict(fast(data,cam),hardware_review=trial)
        elif method=="live_model":
            # Validate the board proposal independently of the host solver.
            # A missed hardware candidate cannot create or confirm a dimension.
            from .visible import estimate
            meta_check=geom.check(f)
            if check_signal(f["raw_left"],f["raw_right"],False)[1]:
                out=dict(reason="dim",surface=dict(found=False),box=None)
            else:
                out=rigid(data,cam)
                if out.get("box") is None:
                    candidate=estimate(data,cam,meta_check["proposal"])
                    if candidate.get("plane"):
                        candidate.update(state="surface",primary_reason=out.get("reason"))
                        out=candidate
                    elif not out["surface"]["found"]:
                        out.update(surface_reason=candidate["reason"])
        elif method=="panels":
            from . import panels
            out=panels.evaluate(data,cam)
        elif method=="hardware_gate":
            v=geom.inspect(f)
            out=dict(reason=v["reason"],proposal=v["proposal"],box=None)
            if v["box"]:
                b=v["box"]
                # Conventional bottom-front, top-front etc. to binary XYZ order.
                corners=np.array(b["corners_mm"])[[0,3,1,2,4,7,5,6]]
                out["box"]=geometry([b[k+"_mm"] for k in "LWH"],corners,cam,b["center_mm"])
        elif method in ("joint_H","v7"):out=legacy(data,cam,method)
        else:raise KeyError(method)
    except NUMERIC as e:
        out=dict(reason=str(e)[:150],error=type(e).__name__)
    return dict(out,method=method,frame=meta,ms=1000*(time.perf_counter()-t),
                accuracy_verified=False)


def describe(f):
    c=f["certificate"]
    a,b,glare,l,r=check_signal(f["raw_left"],f["raw_right"],False)
    return dict(frame=identity(f),trusted=100-c["excluded"]/3072.,invalid=c["invalid"]/3072.,
                dt=c["skew_lines"],alert_ms=c["alert_ms"],location_ms=c["location_ms"],
                luma=[float(l),float(r)],dim=bool(b),dark=bool(a),glare=bool(glare),
                hw=({k:c[k] for k in ("x0","y0","x1","y1","x_mm","y_mm","z_mm")} if c["found"] else None))
