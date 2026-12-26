"""Distinct-frame accounting with a sliding 10 second floor, no FPS smoothing."""
from bisect import bisect_left, bisect_right
import math


def window(times, begin, end, duration=10.):
    """Min/max count in *any* complete half-open window within [begin,end).

    A minimum can occur when the left boundary has just passed a frame,
    or at the first window. A maximum can be measured at a frame start.
    """
    if end <= begin or duration <= 0:
        raise ValueError("invalid interval")
    if any(a > b for a, b in zip(times, times[1:])):
        raise ValueError("out of order times")
    section = times[bisect_left(times, begin):bisect_left(times, end)]
    # Normalize once to integer nanoseconds. 0.005+10.0 and 400/40+0.005
    # must select the same boundary even after conversion from browser ms.
    ticks = 1_000_000_000
    t = [round((x-begin)*ticks) for x in section]
    span = round((end-begin)*ticks)
    width = round(duration*ticks)
    n = len(t)
    out = dict(seconds=round(end-begin, 6), count=n, average_hz=round(n/(end-begin), 4),
               width_s=duration, min_count=None, max_count=None, gap_max_ms=None)
    out["gap_max_ms"] = round(max(b-a for a, b in zip([0]+t, t+[span]))/1.e6, 3)
    if span < width:
        return out
    lo = hi = bisect_left(t, width)
    worst = 0
    for a in t:
        if a+width >= span:
            break
        hi = max(hi, bisect_left(t, a+width)-bisect_left(t, a))
        k = bisect_right(t, a+width)-bisect_right(t, a)
        if k < lo:
            lo, worst = k, a
    last = n-bisect_left(t, span-width)
    if last < lo:
        lo, worst = last, span-width
    return dict(out, min_count=lo, max_count=max(hi,last), worst_offset_s=round(worst/ticks, 5),
                floor_hz=round(lo/duration, 4))


def distinct(rows, begin, end, duration=10.):
    """Count each hardware exposure at most once, including across generation resets."""
    seen = set()
    ids = []
    times = []
    repeats = bad = lost = 0
    for when, frame in rows:
        if not begin <= when < end:
            continue
        if frame in seen:
            repeats += 1
            continue
        if ids:
            gap = (frame-ids[-1]) & 0xffffffff
            if gap >= 1 << 31:
                bad += 1
            else:
                lost += gap-1
        seen.add(frame)
        ids.append(frame)
        times.append(when)
    return dict(window(times, begin, end, duration), repeated=repeats, reversed=bad, skipped=lost,
                first=ids[0] if ids else None, last=ids[-1] if ids else None)


def _number(n):
    return type(n) in (float,int) and math.isfinite(n)


def _facet(f, meta, solid):
    """Audit the six visible vertices before counting a non-metric hint.

    The observer runs before Stream.head adds the XYZ packet. The browser
    checks that packet independently. No vertices enter the scalar trace.
    """
    face = solid.get("facet")
    if (solid.get("state") != "facets" or not isinstance(face,dict)
            or set(solid)-{"state","facet","initial","pose","box"}
            or solid.get("pose") is not None or solid.get("box") is not None
            or set(face)!={"frame","method","left","right","corners","lines","measured",
                           "uncertainty_mm","accuracy_verified"}
            or face["method"]!="observed_facets" or face["accuracy_verified"] is not False
            or any(meta.get(k) is not None for k in ("pose","box","dims","volume","volume_cm3"))
            or meta.get("tracking",{}).get("volume") is not False
            or meta.get("origin")!="hardware" or meta.get("live") is not True
            or meta.get("accuracy_verified") is not False
            or meta.get("confidence_layout")!="axes_r4_q6_v11"
            or not meta.get("loc_ok") or meta.get("loc_error")
            or not _number(meta.get("dt")) or abs(meta["dt"])>1
            or any(meta.get(k) for k in ("dim","dark","weak_eye"))
            or len(meta["luma"])!=2 or not all(_number(y) and 33<=y<=255 for y in meta["luma"])):
        raise ValueError("invalid facet state")
    tick = f["certificate"]["tick"]
    expected = dict(id=f["frame_id"],crc=f["crc32"],tick=str(tick),epoch=f["cfg_epoch"],
                    cal=f["calib_id"],generation=f["generation"])
    if (type(tick) is not int or not 0<=tick<1<<64 or expected["epoch"]!=99
            or not all(type(n) is int and 0<=n<1<<53 for k,n in expected.items() if k!="tick")
            or max(expected["id"],expected["crc"])>=1<<32
            or meta.get("key")!="%08x-%016x-%08x"%(expected["id"],tick,expected["crc"])
            or not all(stamp==expected and all(type(stamp[k]) is type(n) for k,n in expected.items())
                       for stamp in (meta.get("frame"),face["frame"]))):
        raise ValueError("invalid facet identity")
    if (type(face["lines"]) is not int or not 4<=face["lines"]<1<<53
            or type(face["measured"]) is not list or type(face["uncertainty_mm"]) is not list
            or len(face["measured"])!=2 or not all(type(n) is int and 0<n<1<<53 for n in face["measured"])
            or len(face["uncertainty_mm"])!=2 or not all(_number(n) and n>0 for n in face["uncertainty_mm"])):
        raise ValueError("missing facet support")
    for key,n in (("left",2),("right",2),("corners",3)):
        rows = face[key]
        if not (type(rows) is list and len(rows)==6 and
                all(type(r) is list and len(r)==n and all(map(_number,r)) for r in rows)):
            raise ValueError("invalid facet geometry")
    cam = meta["cam"]
    for eye,poly in enumerate((face["left"],face["right"])):
        for (u,v),(x,y,z) in zip(poly,face["corners"],strict=True):
            if not (z>0 and 0<=u<640 and 0<=v<480 and
                    math.hypot(cam["cx"]-eye*cam["d_cx"]+cam["fx"]*(x-eye*cam["baseline_mm"])/z-u,
                               cam["cy"]+cam["fy"]*y/z-v)<.1):
                raise ValueError("misprojected facet")
        if any(poly[i][1]<=poly[i+1][1] for i in (0,2,4)):
            raise ValueError("inverted facet")
        # Both convex quads must lie on opposite sides of their shared edge.
        direction = 0
        for edge in (2,4):
            q = [poly[0],poly[1],poly[edge+1],poly[edge]]
            for i,(x,y) in enumerate(q):
                a,b = q[(i+1)%4]
                u,v = q[(i+2)%4]
                cross = (a-x)*(v-y)-(b-y)*(u-x)
                direction = direction or (1 if cross>0 else -1)
                if cross*direction*(1 if edge==2 else -1)<=0:
                    raise ValueError("invalid facet fold")


class Profile:
    """Bounded session trace. Nothing here contains pixels, dimensions or point coordinates."""

    STAGES = ("relay", "metadata", "planes", "localizer", "cuboid", "surface", "publish")

    def __init__(self):
        from collections import deque
        self.rx = deque(maxlen=40000)
        self.pc = deque(maxlen=40000)
        self.cube = deque(maxlen=40000)
        self.pose = deque(maxlen=40000)
        self.facets = deque(maxlen=40000)
        self.ms = deque(maxlen=40000)
        self.identity = deque(maxlen=40000)
        self.xyz_identity = deque(maxlen=40000)
        self.begin = self.end = None

    def ingest(self, rows):
        for r in rows:
            self.rx.append((r["seconds"], r["frame_id"]))
            cert = r["certificate"]
            self.identity.append((cert["tick"], r["crc32"], cert["commit_ms"], cert["alert_ms"]))

    def scalar_trace(self):
        return dict(begin=self.begin, end=self.end, frequency_hz=27000000,
                    rx=[[*r,*identity] for r,identity in zip(self.rx,self.identity,strict=True)],
                    analysed=list(self.pc), cuboid=list(self.cube), pose=list(self.pose),
                    facets=list(self.facets), xyz_identity=list(self.xyz_identity))

    def result(self, f, meta, marks):
        pair = (marks[-1], f["frame_id"])
        solid = meta.get("solid", {})
        if solid.get("state")=="facets" or solid.get("facet") is not None:
            try:
                _facet(f,meta,solid)
            except (KeyError,TypeError,OverflowError,AttributeError) as err:
                raise ValueError("incomplete facet observation") from err
            self.facets.append(pair)
        elif solid.get("state") == "live":
            box = solid.get("box") or {}
            if (solid.get("pose") is not None or solid.get("frame")!=pair[1]
                    or solid.get("crc")!=f["crc32"] or box.get("method")=="observed_facets" or "facet" in box
                    or box.get("fresh") is not True or len(box.get("corners",()))!=8
                    or len(box.get("dims",()))!=3 or not all(_number(x) and x>0 for x in box["dims"])
                    or not _number(box.get("volume_cm3"))
                    or box["volume_cm3"]<=0):
                raise ValueError("invalid cuboid observation")
            self.cube.append(pair)
        elif solid.get("pose") is not None:
            p = solid["pose"]
            if (solid.get("state") != "checking" or solid.get("box") is not None
                    or p.get("method")=="observed_facets" or "facet" in p
                    or ("corners" in p and len(p["corners"])!=8)
                    or p.get("fresh") is not True or p.get("metric_ready") is not False
                    or p.get("frame") != p.get("measured_frame") or p.get("frame") != pair[1]
                    or p.get("crc") != f["crc32"]):
                raise ValueError("invalid pose identity")
            self.pose.append(pair)
        # Numeric witness for the independent browser overlay audit. A
        # non-XYZ legacy stream cannot qualify a spatial observation.
        if "xyz_crc" in f:
            self.xyz_identity.append((pair[1], f["generation"], meta["rx_generation"],
                                      f["cfg_epoch"], f["calib_id"], f["xyz_crc"], f["xyz_count"]))
        self.pc.append(pair)
        self.ms.append(tuple((b-a)*1000. for a,b in zip((f["seconds"],)+marks[:-1], marks)))

    def report(self):
        import numpy as np
        if not self.pc or not self.rx or self.begin is None or self.end is None:
            return {}
        first = max(self.begin, self.rx[0][0], self.pc[0][0])
        # Warm-up is excluded only when it is also reported.
        start = first+(2. if self.end-first>12. else 0.)
        if self.end<=start:
            return {}
        durations = np.array([v for (t,_),v in zip(self.pc,self.ms) if start<=t<self.end])
        stages = {}
        if durations.size:
            q = np.percentile(durations, [50,95,99,100], axis=0).round(3)
            stages = {s:q[:,i].tolist() for i,s in enumerate(self.STAGES)}
            stages["receipt_to_panel"] = np.percentile(
                durations.sum(axis=1), [50,95,99,100]).round(3).tolist()
        return dict(warmup_s=round(start-self.begin, 4), startup_included=False,
                    first_analysis_ms=round((self.pc[0][0]-self.begin)*1000.,3),
                    max_samples=self.pc.maxlen, stage_ms_p50_p95_p99_max=stages,
                    **{k: distinct(v,start,self.end) for k,v in
                       (("rx",self.rx),("pc",self.pc),("live_cuboid",self.cube),
                        ("live_pose",self.pose),("live_facets",self.facets))})
