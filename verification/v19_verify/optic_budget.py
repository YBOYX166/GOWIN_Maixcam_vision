"""Optical support on already reconstructed E97 boxes, without size labels.

Scale projections at a fixed horizontal field of view. These are sampling
budgets. They neither simulate a sensor mode nor score a higher resolution.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import dev_roll as d
import duel_run as tr
from geometry_v11.joint import lines
from geometry_v11.optics import native

np = d.np
cv2 = d.cv2


def masks(quad, width, height):
    # Rasterize on integer pixel centres. Use convex support in the same plane,
    # and exclude warped samples close to the image boundary.
    loc = np.rint(np.asarray(quad, float)*16.).astype('i4')
    poly = cv2.convexHull(loc)
    m = np.zeros((height,width), 'u1')
    cv2.fillConvexPoly(m, poly, 1, shift=4)
    return m, cv2.erode(m, np.ones((11,11),'u1'), borderType=cv2.BORDER_CONSTANT, borderValue=0)


def faces(verts, cam, mult=1., width=640, height=480, observation=None):
    scale = width/640.
    sensor = [width, height]
    tune = {**cam, "baseline_mm": mult*cam["baseline_mm"]}
    uv = (lines.projection(verts, tune) - [320.,240.])*scale + np.array(sensor)*.5
    full = bool(np.all((uv>=0.) & (uv<sensor)))
    seen = lines.facing(verts, tune)
    areas, supported, withq = [], [], []
    bit = np.arange(8)
    for far, axis in zip(*np.nonzero(seen)):
        idx = np.flatnonzero(((bit & (1<<axis))>0) == far)
        left,right = [masks(view[idx],width,height) for view in uv]
        areas.append(int(min(right[0].sum(), left[0].sum())))
        supported.append(int(min(right[1].sum(), left[1].sum())))
        if observation is not None:
            code,valid = observation
            # Back-project the *selected* left sensor samples to the candidate
            # face. They must have native, not filled, agreeing disparity.
            y,x = np.nonzero(valid & (left[1]>0))
            base = verts[idx[0]]
            n = verts[1<<axis]-verts[0]
            u = (x-cam["cx"])/cam["fx"]
            v = (y-cam["cy"])/cam["fy"]
            inv = (n[0]*u + n[1]*v+n[2])/(n@base)
            disp = cam["baseline_mm"]*cam["fx"]*inv+cam["d_cx"]
            xr = np.rint(x-disp).astype(int)
            ok = (abs(code[y,x]/64.-disp)<.5) & (xr>=0) & (xr<width)
            good = ok & (right[1][y,np.clip(xr,0,width-1)]>0)
            withq.append(int(good.sum()))
    dd = uv[0,:,0]-uv[1,:,0]
    # Q6 depth bias per 0.1px under fixed rays. A sensitivity, not noise.
    z = verts[:,2].mean()
    fb = tune["fx"]*scale*tune["baseline_mm"]
    return dict(visible=full, areas=areas, interior=supported, observed=withq,
                dmax=float(dd.max()), dmin=float(dd.min()), center_disp=float(fb/z),
                dz_mm=float(z-(fb/(fb/z+.1))))


def profile(frames, cam, box):
    if "dims" not in box:
        return dict(reason=box["reason"])
    verts = np.asarray(box["corners"])
    ev = native.Evidence(frames)
    return {"vga": faces(verts,cam,observation=ev.observed),
            "qhd": faces(verts,cam,1.,960,540),
            "hd": faces(verts,cam,1.,1280,720),
            "wide": faces(verts,cam,2.)}


def main(name):
    # Use all unsupervised anchor predictions. No score or reference data here.
    src = d.version(Path(__file__), Path(tr.__file__))
    pack = d.read(name)
    import sys
    d.require("grade" not in sys.modules and pack["type"]=="duel_e97_v1" and
              pack["blind"] is pack["board"] is False and len(pack["rows"])==27,
              "expected development record")
    plan, maps, cam = tr.setup()
    d.require(cam==pack["camera"] and plan.digest==pack["grid_digest"],"unmatched calibration")
    data = {}
    for key, frames, camera in tr.control.samples():
        d.require(camera==cam and all(plan.check(f.tobytes())==0 for f in frames),"wrong input")
        data[key]=profile(frames,cam,pack["rows"][key]["refine"])
    d.require(src==d.version(Path(__file__),Path(tr.__file__)) and len(data)==27,"changed inputs")
    for k in ("vga","qhd","hd","wide"):
        obs = [r[k] for r in data.values() if k in r]
        print(k, "n",len(obs), "full",sum(r["visible"] for r in obs),
              "max d",round(max(r["dmax"] for r in obs),3),
              "d96",sum(r["dmax"]>=96 for r in obs),
              "interiors",dict(Counter(sum(x>0 for x in r["interior"]) for r in obs)),
              "observed",dict(Counter(sum(x>0 for x in r["observed"]) for r in obs)))
    d.save("optic_budget",dict(type="pixel_support_e97",source=src,rows=data, blind=False,
           prediction=sha256(d.path(name).read_bytes()).hexdigest(),
           board=False, measured_high_resolution=False))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("name")
    main(**vars(parser.parse_args()))
