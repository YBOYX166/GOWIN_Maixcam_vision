"""Select a geometrically consistent path through three measured visits.

Scope is ONE confirmed physical carton, on one face under a fixed stereo
pair. The inputs are small sets of separately fitted, fully verified pose
candidates. Each candidate must already be expressed in both calibrated
eyes. The output is a report about the set, never a live position or a new
measurement of the most recent frame. Exhaustive search is at most 3**3.
"""
from itertools import product
import numpy as np

from .. import measure
from ..joint import lines
from ..panels import need
from ..quality import replicate, repeat_projection
from . import multiview as mv


def association(views, cam, *, fixed):
    items, corners = [], []
    for b in views:
        need(isinstance(b,dict) and b.get("accuracy_verified") is False,"invalid_import")
        measure.geometry(b["dims"],b["corners"],cam,b["xyz"])
        v = replicate.Measurement.read(b,cam)
        mv.novelty(items,v)
        items.append(v)
        corners.append(b["corners"])
    check = replicate.compare(items)
    need(check["ok"],check["reason"])
    proposed = check["median_mm"]
    tests = repeat_projection.check(corners,proposed,cam)
    need(tests["compatible"],"inconsistent_reprojection")
    spread = np.asarray(tests["movement_px"])
    center = np.asarray([b["xyz"] for b in views])
    uv = lines.projection(center,cam)
    axis = np.asarray(corners,float)[:,1]-np.asarray(corners,float)[:,0]
    axis /= np.linalg.norm(axis,axis=1)[:,None]
    lean = np.linalg.norm(np.ptp(axis,axis=0))
    shift = float(np.linalg.norm(np.ptp(uv,axis=1),axis=-1).max())
    depth = float(np.ptp(cam["fx"]*cam["baseline_mm"]/center[:,2]))
    if fixed:
        need(lean<=np.sin(np.radians(2.)),"different_vertical")
        need(shift<=repeat_projection.MAX_MOVE_PX and depth<=.5,"pivot_moved")
    # Numerical repeatability in pixels. The second term discourages
    # poses at opposite ends of the admissible motion interval.
    loss = float(np.mean(spread**2))
    if fixed:
        loss += shift**2 + (depth*(repeat_projection.MAX_MOVE_PX/.5))**2
    return dict(dims=proposed,projection=tests,loss=loss,movement_px=shift,
                depth_change_px=depth,bearings=[mv.bearing(a) for a in items])


def resolve(candidates,cam,*,confirmed,fixed):
    """Reject inconsistent alternatives even when each fits its own image."""
    need(confirmed is True and type(fixed) is bool,"confirm_same_object")
    need(len(candidates)==3 and all(isinstance(c,dict) and len(c)<=3 for c in candidates),
         "invalid_visits")
    need(all(candidates),"missing_observation")
    results = []
    for tags in product(*(c.keys() for c in candidates)):
        cases = [row[tag] for tag,row in zip(tags,candidates,strict=True)]
        try:
            result = association(cases,cam,fixed=fixed)
        except measure.NUMERIC:
            continue
        results.append((tags,cases,result))
    need(results,"no_path")
    tags,best,proposal = min(results,key=lambda r:r[2]["loss"])
    # Two very different cartons could both have coherent explanations.
    # The winning sizes must reproject to all other surviving observations.
    for _,views,other in results:
        if other is proposal:
            continue
        for group,dims in ((views,proposal["dims"]),(best,other["dims"])):
            a = repeat_projection.check([r["corners"] for r in group],dims,cam)
            need(a["compatible"],"different_credible_shapes")
    return dict(proposal, visits=list(tags), valid_paths=len(results), fixed=fixed, compatible=True,
                volume_cm3=float(np.prod(proposal["dims"])*.001), diagnostic_only=True,
                accuracy_verified=False,repeat_only=True)
