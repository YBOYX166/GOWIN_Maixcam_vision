"""Surface observability in the static window. This code never issues a pass.

Only the current stop is visible here. It can produce a warning, not select
a physical measurement, overwrite disparity or forgive failed LIVE checks.
"""
import numpy as np
from ...joint import lines
from ...panels import need
from .. import hd_probe, roof_room, vantage, wire
from ..upright.window import within


class _Trust:
    """Compute the original reliable mask at probe taps, never a full HD copy."""
    def __init__(self, q, conf):
        self.q, self.conf = q, conf

    def __getitem__(self, keys):
        return wire.reliable(self.q[keys], self.conf[keys])


def _set(face, xyz, cam):
    k = face.axis
    facing = lines.facing(xyz,cam)
    need(facing[:,k].any(),"invisible_face")
    bit = lines.BITS[k]
    a,b = lines.BITS[lines.BITS!=bit]
    ids = (bit if facing[1,k] else 0)+np.array([0,a,a+b,b])
    left,right = lines.projection(xyz,cam)[:,ids]
    # Restrict original positions to whole windows. These positions are
    # selected before reading samples, regardless of residual quality.
    x,y = face.x,face.y
    ok = within(left,x,y,5.,5.) & within(right,x-np.rint(face.expected),y,6.,5.)
    return ok,right


def _read(face, native, allowed, right, delta):
    q,c = native
    trusted = _Trust(q,c)
    stats = face.inspect(q,trusted,delta)
    # Directly intersect with the measured match window. This determines
    # whether the evidence could come entirely from the predicted face.
    x,y = face.x,face.y
    actual = q[y,x].astype(float)/64.
    signal = trusted[y,x] & (actual>delta)
    on_face = allowed & within(right,x-np.rint(actual),y,6.,5.)
    cells = face.cells[signal & on_face]
    grid = np.bincount(cells,minlength=16).reshape(4,4)>0
    support = (len(cells)>=max(12,.08*len(x)) and grid.sum()>=4 and
               grid.any(0).sum()>=2 and grid.any(1).sum()>=2)
    return bool(stats["conflict"]),bool(stats["ok"]),bool(support),len(cells)


def inspect(model,cam,native):
    """Summarize one current image or four DIFFERENT training exposures.

    'watch' refers to a geometrically thin or sloping roof. 'caution' is
    stronger: two walls cannot be supported or a native contradiction
    persists. Neither represents the future three LIVE exposures.
    """
    need(len(native) in (1,4),"advice_length")
    c = hd_probe.camera(cam)
    for i,(q,conf) in enumerate(native):
        need(q.dtype==np.uint16 and conf.dtype==np.uint8 and
             q.shape==conf.shape==(c["height"],c["width"]),"advice_frame")
        for prev in native[:i]:
            need(not np.shares_memory(q,prev[0]) and not np.shares_memory(conf,prev[1]),
                 "reused_advice_frame")
    initial = dict(diagnostic_only=True, metric_authorized=False, accuracy_verified=False,
                   n=len(native))
    if model is None:
        return dict(initial,caution=True,status="missing",watch=False)
    solid = hd_probe.geometry(model,c)
    points = np.asarray(solid["corners"])
    cover = vantage.report(points,c)
    setup = roof_room.survey([points],c)
    roof = setup["views"][0]["reason"]
    sparse = hd_probe.prepare_q6(c,model)
    faces = {}
    for face in sparse.faces:
        ok,right = _set(face,points,c)
        values = [_read(face,s,ok,right,c["d_cx"]) for s in native]
        collision,agree,seen,hits = zip(*values,strict=True)
        faces[face.axis] = dict(conflict=sum(collision),agrees=sum(agree),
                               support=sum(seen), min_points=min(hits), capacity=int(ok.sum()))
    major = len(native)//2+1
    edge = [faces.get(k,{}) for k in (1,2)]
    narrow = not cover["sufficient"]
    walls = any(f.get("conflict",0)>=major for f in edge)
    insufficient = any(f.get("agrees",0)<major or f.get("support",0)<major for f in edge)
    lid = faces.get(0,{}).get("conflict",0)>=major
    status = ("turn" if narrow else "walls" if walls else "roof" if lid
              else "weak" if insufficient else "quiet")
    warning = status!="quiet"
    lift = setup["suggested"]
    return dict(initial,status=status,caution=warning,watch=roof in ("slope","footprint","hidden"),
                native_roof=lid, native_walls=walls, insufficient=insufficient,
                geometry=narrow, roof=roof, faces=faces,
                limited_wall=cover["limited_face"], limited_axis=cover["direction"],
                fraction=cover["min_fraction"], lift_mm=lift["lift_mm"] if lift else None)
