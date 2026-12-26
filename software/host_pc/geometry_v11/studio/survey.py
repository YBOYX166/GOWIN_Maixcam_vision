"""Asynchronous chart proposals with a strictly current-frame measurement.

Only one discovery job may own a previous exposure, and there is no queued
backlog. Successful jobs *propose* a region for future exposures. Even for
a stationary object we need new Q6, new two-eye boundaries and new support.
"""
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import time
import zlib
from .. import measure
from ..panels import need
from . import tracking, chart_search, chart_sample, chart_refresh, surface_stage
from . import cargo_points, cargo_voter, chart_span, chart_crossing, cadence, patch_witness


def acquire(data, cam, seed):
    started = time.perf_counter()
    out = chart_search.hypothesis(data,cam,seed)
    return out, 1000.*(time.perf_counter()-started)


def stamp(meta):
    f = meta["frame"]
    return tracking.lineage(meta), int(f["id"]), int(f["tick"]), meta.get("capture_class",30)


def intervals(current, reference):
    if reference is None or reference[0] != current[0]:
        return None
    frames = (current[1]-reference[1]) & 0xffffffff
    ticks = (current[2]-reference[2]) & 0xffffffffffffffff
    kind = current[3] if len(current)>3 else 30
    prior = reference[3] if len(reference)>3 else 30
    if kind != prior or not cadence.interval(ticks, frames, kind, .024, .047):
        return None
    return frames


class Proposals:
    """Memory is bounded. Epoch, sequence, generation or timing change void all votes."""
    def __init__(self, *, background=True):
        self.pool = ThreadPoolExecutor(1,thread_name_prefix="survey") if background else None
        self.job = None
        self.token = 0
        self.stats = Counter()
        self.faults = Counter()
        self.times = deque(maxlen=18000)
        self.refits = deque(maxlen=18000)
        self.votes = deque(maxlen=5)
        self.reset()

    def reset(self):
        self.token += 1
        self.last = self.launch = None
        self.anchor = self.site = None
        self.face_at = self.site_at = None
        self.votes.clear()

    def offer(self,proposal,at,token,now):
        delay = intervals(now,at)
        if self.token != token or delay is None or delay>18:
            self.stats["expired"] += 1
            return
        self.stats["accepted_jobs"] += 1
        self.faults.update(proposal["reasons"].values())
        if "plane" in proposal:
            self.stats[proposal["method"]] += 1
            face = proposal["plane"]
            if self.anchor is not None and not tracking.agree(face,self.anchor):
                # Never let a single new region certify a different target.
                self.votes.clear()
                self.stats["changed_proposal"] += 1
            self.face_at, self.anchor = at,face
        if "site" in proposal:
            self.stats["region"] += 1
            self.site_at, self.site = at,proposal["site"]

    def poll(self,meta,now,data):
        if self.job:
            future,at,token = self.job
            if not future.done():
                return
            self.job = None
            proposal,ms = future.result()
            self.times.append(ms)
            self.offer(proposal,at,token,now)
        spacing = intervals(now,self.launch)
        if not self.pool or not meta["hw"] or (spacing and spacing < (10 if self.anchor else 4)):
            return
        # The receiver passes immutable planes, and the worker only sees the
        # calibration and hardware seed for the exposure it actually received.
        need(not any(a.flags.writeable for a in data),"mutable_survey")
        trial = self.pool.submit(acquire,data,dict(meta["cam"]),dict(meta["hw"]))
        self.job = trial,now,self.token
        self.launch = now
        self.stats["launched"] += 1

    def update(self,meta,data):
        now = stamp(meta)
        if self.last:
            steps = intervals(now,self.last)
            if not steps or steps > 3:
                self.stats["reset"] += 1
                self.reset()
        try:
            tracking.allowed(meta)
        except measure.NUMERIC as exc:
            self.reset()
            return dict(reason=str(exc)[:72], stable=False, votes=0, mode="off")
        self.last = now
        self.poll(meta,now,data)
        if self.face_at and (intervals(now,self.face_at) or 100)>24:
            self.votes.clear()
            self.anchor = self.face_at = None
        if self.site_at and (intervals(now,self.site_at) or 100)>24:
            self.site = self.site_at = None
        current = None
        reason = "survey"
        if self.anchor is not None:
            start = time.perf_counter()
            try:
                measured = chart_refresh.refit(data,meta["cam"],self.anchor,meta["hw"])
                need(tracking.agree(measured,self.anchor),"moving_border")
                cam=meta["cam"]
                d=cam["fx"]*cam["baseline_mm"]/measured["xyz"][2]+cam["d_cx"]
                chart_crossing.verify(data,measured["left"],d)
                current = chart_sample.confirm(data,cam,measured)
                self.anchor = current
            except measure.NUMERIC as exc:
                reason = str(exc)[:72]
                if reason=="crossing_layer":self.votes.clear()
            self.refits.append(1000.*(time.perf_counter()-start))
        self.votes.append((now,current))
        votes = sum(tracking.agree(current,old) for then,old in self.votes
                    if then==now or (intervals(now,then) or 6)<=4)
        accepted = bool(current and votes>=3)
        out = dict(reason="" if accepted else "collecting" if current else reason,
                   votes=int(votes),stable=accepted,mode="refit" if current else "survey")
        if accepted:
            out.update(plane=current)
        return out

    def report(self):
        from .stream import quantiles
        return dict(counts=dict(self.stats),acquisition_ms=quantiles(self.times),
                    current_plane_ms=quantiles(self.refits),search=dict(self.faults))

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True,cancel_futures=True)
            self.pool = None
        self.job = None
        self.reset()


def locate(data, cam, payload, request):
    """Two alternatives on a single immutable exposure, no cross-frame cache.

    Both paths require the same fresh local plane and binocular observation.
    A failure in either shared step must reject this exposure. When primary
    isolation fails the fallback still needs independent posts, a rim, depth
    breaks and a verified native record. Its failure takes precedence.
    """
    if "span" not in request:
        return chart_sample.locate(data,cam,payload,request)
    patch = chart_sample.fit(data,cam,request)
    stereo = patch_witness.stereo(data,cam,patch)
    try:
        return chart_sample._locate(data,cam,payload,patch,stereo)
    except measure.NUMERIC:
        return chart_span._observe(data,cam,payload,patch,request["span"],stereo)


class Locator(surface_stage.Marker):
    """Same ordered privileges as Marker, with an independently acquired candidate."""
    def __init__(self, proposals):
        super().__init__()
        self.proposals = proposals
        self.identity = self.rim = None

    def reset(self):
        super().reset()
        self.identity = self.rim = None

    def candidates(self,wire,crc,meta,data):
        frame = meta["frame"]
        if zlib.crc32(wire)!=crc:
            self.reset()
            return dict(available=False,reason="changed_cloud")
        tracker = self.proposals
        if tracker.last != stamp(meta):
            self.reset()
            return dict(available=False,reason="stale_site")
        if self.identity != tracker.token:
            self.reset()
            self.identity = tracker.token
        args = frame["id"],frame["tick"],tracking.lineage(meta)
        cam = meta["cam"]
        reason = "undetermined_patch"
        if self.enabled:
            try:
                raw = cargo_points.observe(data[2],data[3],wire,cam)
                gate = self.guard.witness(raw,data,cam,*args,kind=meta.get("capture_class",30))
            except measure.NUMERIC as exc:
                self.reset()
                return dict(available=False,reason=str(exc)[:72])
            if "conservative" in cargo_voter.release(gate):
                self.patch.reset()
                try:
                    chart_crossing.verify(data,gate["component"]["window"],gate["record"]["q6"]/64.)
                except measure.NUMERIC as exc:
                    self.reset()
                    return dict(available=False,reason=str(exc)[:72])
                return dict(available=True,source="standing",record=gate["record"],token=frame.copy(),
                    cloud_crc=crc,component=gate["component"],edges=gate["edges"],
                    votes=gate["votes"],optical_votes=gate["optical_votes"])
            reason = gate["cause"] if not gate["available"] else "unconfirmed_foreground"
        current = None
        if meta.get("hw") and tracker.site is not None:
            try:
                seed = meta["hw"]
                (x0,y0),(x1,y1) = tracker.site["bounds"]
                need(max(seed["x0"],x0)<min(seed["x1"],x1) and
                     max(seed["y0"],y0)<min(seed["y1"],y1),"changed_proposal")
                current = locate(data,cam,wire,tracker.site)
            except measure.NUMERIC as exc:
                reason = str(exc)[:72]
        if current:
            try:
                chart_crossing.verify(data,current["component"]["window"],current["record"]["q6"]/64.)
            except measure.NUMERIC as exc:
                self.patch.reset()
                return dict(available=False,reason=str(exc)[:72])
            self.rim = current.get("rim",{}).get("edge")
        point = self.patch.update(current,*args[:2],(args[2],self.rim),kind=meta.get("capture_class",30))
        if point:
            return dict(point,available=True,source="patch",token=frame.copy(),cloud_crc=crc)
        return dict(available=False,reason=reason if not current else "unconfirmed_patch")

    def report(self):
        return dict(super().report(),discovery=self.proposals.report())
