"""Two-view silhouette acquisition in gravity-aligned image coordinates.

An outer edge must agree with the end of the elevated Q6 return as well
as a signed optical transition in both eyes. The pair of endpoints is
chosen *before* ranking interior folds. This prevents a collection of dark
printed stripes from crowding a weaker surface boundary out of a top-k list.
A new seed still has to pass the original two-wall and static evidence gates.
"""
from time import perf_counter

import numpy as np

from udp_contest_v9 import reliable
from .. import field_corner as fc, field_edges, measure
from ..joint import current, facets, inference, uprights
from ..optics import bootstrap
from ..panels import need
from ..quality import solid_evidence, visibility
from ..v19 import acquire, track_seed
from . import continuous, hd, hd_evidence


def profile(chart, eyes, columns, mode):
    """Sample both eyes at common physical heights, not fixed sensor rows."""
    lo, hi = mode.span
    ids = mode.columns
    x = np.arange(lo-16.,hi+16.001,.25)
    a = np.interp(x,columns.x[ids],columns.disparity[ids])
    # Local 3-column depth predictions. Each shift maps the same world
    # line to both eyes; no disparity resampling enters the 3D solver.
    level = chart.h - np.linspace(.15,.85,47)[:,None]*mode.height
    y = level*a/chart.B
    signed = []
    for i, image in enumerate(eyes):
        value,valid = chart.sample(image,x,y,a,i)
        signed.append((value[:,8:]-value[:,:-8])*(valid[:,8:]&valid[:,:-8]))
    u,v = signed
    shared = np.minimum(abs(u),abs(v))*(u*v>0.)
    pooled = np.clip(shared/19.,0.,1.)
    component = np.maximum((pooled*(u>0)).mean(0), (pooled*(u<0)).mean(0))
    # The end of a wall may meet a bright floor and a dark wall in
    # different rows. Only the two eyes, not all rows, must agree in sign.
    magnitude = np.sqrt(component*pooled.mean(0))
    return x[4:-4],magnitude


def boundary_prior(chart, ev, columns, mode, rough, sign):
    """Bracket the end by the last near and first far native samples.

    Missing Q6 is censored, never classified as background. Each gravity
    row contributes at most one interval. Widen the optical search when
    rows disagree or when only a single side of the gap was measured.
    """
    q, valid = ev.observed
    h,w = q.shape
    steps = np.arange(-12.,12.01,.5)
    x = rough+sign*steps
    ids = mode.columns
    d = np.interp(x,columns.x[ids],columns.disparity[ids])
    y = (chart.h-mode.height*np.linspace(.2,.8,41)[:,None])*d/chart.B
    pt = chart.project(x,y,d,0)
    u,v = np.rint(pt).astype(int).transpose(2,0,1)
    inside = (u>=0)&(u<w)&(v>=0)&(v<h)
    v,u = v.clip(0,h-1),u.clip(0,w-1)
    known = valid[v,u] & inside
    z = x*chart.u[2]-y*chart.n[2]+chart.F*chart.t[2]
    error = q[v,u]/64.-chart.cam["d_cx"]-chart.F*d/z
    near = known & (abs(error)<=.5)
    last = np.max(np.where(near,steps,-np.inf),axis=1)
    beyond = known & (steps>last[:,None]) & (error<-.5)
    first = np.min(np.where(beyond,steps,np.inf),axis=1)
    certain = np.isfinite(last) & (last<11.)
    if np.count_nonzero(certain)<len(last)//2:
        return 1.5,5.5
    lo = last[certain]
    hi = np.minimum(first[certain],lo+11.)
    # Model the edge inside a censored band. With no far sample,
    # nominate within the 11x11 support and keep a broad likelihood.
    target = np.where(hi-lo>=11.,lo+2.5,(lo+hi)*.5)
    mu = np.median(target)
    mad = 1.4826*np.median(abs(target-mu))
    width = np.median(hi-lo)/np.sqrt(12.)
    return float(mu), float(np.hypot(max(width,1.25),mad))


def locations(chart, ev, columns, mode):
    x, signal = profile(chart,ev.eyes,columns,mode)
    ends = []
    for rough,sign in zip(mode.span,(-1.,1.)):
        # A 3 px column and the median/11x11 footprint define the
        # localisation window. Depth nominates, only real edges localise.
        outward = (x-rough)*sign
        mean,width = boundary_prior(chart,ev,columns,mode,rough,sign)
        score = signal*np.exp(-.5*((outward-mean)/width)**2)
        peaks = field_edges.peak_list(score,x,(signal>.06)&(abs(outward)<11.),1.5,2)
        need(peaks,"missing_outer_transition")
        where,_ = peaks[0]
        ends.append((where,float(np.interp(where,x,signal))))
    a,b = ends
    keep = (x>a[0]+9.)&(x<b[0]-9.)&(signal>.06)
    middle = field_edges.peak_list(signal,x,keep,1.5,16)
    return a, b, middle


def propose(chart,ev,columns,trace):
    rows = []
    for mode in columns.modes():
        try:
            a,b,folds = locations(chart,ev,columns,mode)
        except measure.NUMERIC:
            continue
        options = []
        for mid in folds:
            options.extend(uprights.triples(chart,columns,mode,[a,mid,b],limit=1))
        trace.setdefault("profiles",[]).append(dict(span=list(map(float,mode.span)),
                                                    extent=[a,b], hypotheses=len(options)))
        for merit,rough,height in sorted(options,key=lambda r:-r[0])[:5]:
            try:
                refined = continuous.continuous(chart,columns,height,rough)
                roof,upper = facets.boundary(chart,ev.eyes,refined,height,True)
                base,lower = facets.boundary(chart,ev.eyes,refined,height,False)
                need(min(roof,base)>.18,"no_consistent_boundaries")
                seed = fc.Chart((chart.n,lower),chart.cam).box(refined,lower-upper)
                outline = facets.outlines(chart,ev.eyes,seed)
                merit *= roof*base*(.15+outline["score"])**2
                rows.append((merit,refined,seed,outline))
            except measure.NUMERIC:
                continue
    return sorted(rows,key=lambda x:-x[0])[:10]


def find(chart, ev, frames, trace):
    q, valid = ev.observed
    columns = uprights.accumulate(chart,q,valid)
    candidates = []
    fails = []
    for row in propose(chart,ev,columns,trace):
        try:
            box,proof = bootstrap.evaluate(chart,q,valid,ev.eyes,columns,row)
            need(max(continuous.continues(box["corners"],chart.cam,ev))<=.5,"wall_continues")
            candidates.append((box,proof))
        except measure.NUMERIC as exc:
            fails.append(str(exc)[:60])
    trace.update(discarded=fails, surviving=len(candidates))
    box,proof,work = track_seed.adjudicate(candidates,frames,chart.cam)
    trace.update(work, flat_gain=float(proof["flat_test"]["gain_px"]))
    return box


def reviewed(chart, ev, frames, box, trace):
    cam = chart.cam
    proposal = inference.select({},box)
    need("dims" in proposal, "no_consensus")
    engine = current.Refit(chart,ev.eyes,*ev.observed,proposal)
    acquire.half_check(trace,ev,engine)
    visibility.check(frames,cam,proposal)
    solid_evidence.check(proposal,cam,ev.eyes,ev.observed,refit=engine)
    state = acquire.Initial(chart,ev,proposal,engine,trace)
    candidate = acquire.reviewed(state,frames,"refine").proposal
    need(max(continuous.continues(candidate["corners"],cam,ev))<=.5,"wall_continues")
    shape = hd.geometry(candidate,cam)
    q, conf = frames[-1]["disp_q"],frames[-1]["conf"]
    endpoint = hd.check_q6(q,reliable(q,conf),cam,candidate)
    need(endpoint["ok"],endpoint["reason"])
    trace.update(endpoint=endpoint)
    return dict(shape, method=candidate["method"],
                adjusted=bool(candidate.get("review",{}).get("applied")),
                dual_support=bool(candidate.get("dual_support",False)))


def reconstruct(frames,cam):
    start = perf_counter()
    trace = dict(solver="v20_envelope", source="measured_floor", floor_observed=False,
                 used_reference=False, visibility="not_confirmed", accuracy_verified=False)
    try:
        cam = hd.camera(cam,require_hd=True)
        trace["motion"] = hd_evidence.validate(frames)
        ev = hd_evidence.evidence(frames,trace)
        chart,trace["floor"] = hd_evidence.floor(ev,cam)
        trace["floor_observed"] = True
        box = reviewed(chart,ev,frames,find(chart,ev,frames,trace),trace)
        trace.update(reason="ok",combined="ok",visibility="checked")
        return box,trace
    except measure.NUMERIC as e:
        trace["reason"] = trace["combined"] = str(e)[:96]
        return None,trace
    finally:
        trace["elapsed_ms"] = (perf_counter()-start)*1000.
