"""Fast cold start, same native measurements and rejection policy as joint.

Full-depth voting and both temporal halves are shared, optical projection
uses the same 1/32 px sampling, strip consensus is processed in batches,
and the wall objective is differentiated analytically. No operator metadata.
"""
from dataclasses import dataclass
import time
import numpy as np
from .. import burst, field_corner, field_face, field_lid, field_solve, measure
from ..panels import need
from ..field_lab import top, solve
from ..joint import inference, facets, uprights
from . import native, support, anchor, rim


def fraction(a,q):
    k = q*(len(a)-1)
    i = int(k)
    u = k-i
    if i==len(a)-1:
        return a[i]
    delta = a[i+1]-a[i]
    return a[i]+delta*u if u<.5 else a[i+1]-delta*(1.-u)


def modes(cloud):
    """At most three depth modes per 8 px strip, with genuine vertical extent."""
    x, y, a, rise = cloud.x, cloud.y, cloud.a, cloud.rise
    strip = np.floor(x/8.).astype(int)
    order = np.argsort(strip, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(strip[order]))+1)
    rows = []
    for ids in groups:
        if len(ids) < 16:
            continue
        quant = np.rint(a[ids]/.18).astype(int)
        # Retain each mode independently. No averaging across occlusions.
        hist = np.bincount(quant)
        density = np.convolve(hist, [1., 2., 1.])[1:-1]
        chosen = []
        for k in np.argsort(-density):
            if density[k] < 25 or len(chosen) == 3:
                break
            if any(abs(k-old) < 4 for old in chosen):
                continue
            hit = ids[abs(quant-k) <= 2]
            if len(hit) < 16:
                continue
            sorted_y = np.sort(y[hit])
            low, high = fraction(sorted_y,.05), fraction(sorted_y,.95)
            if high-low < 20.:
                continue
            r = np.sort(rise[hit])
            footprint = fraction(np.sort(rise[hit]+y[hit]), .5)
            if high < .7*footprint or fraction(r,.2) > .4*footprint:
                continue
            chosen.append(k)
            rows.append([x[hit].mean(), fraction(np.sort(a[hit]), .5), low, high,
                         len(hit), fraction(r,.95)])
    need(len(rows) >= 3, "no_repeated_uprights")
    return np.asarray(rows).T


def planes(chart, cloud):
    """A deterministic two-column consensus in angle, depth and approximate rise."""
    x, d, low, high, count, rise = modes(cloud)
    height = rise*chart.B/d
    i, j = np.where(x[:, None]+60. < x)
    m = (d[i]-d[j])/(x[i]-x[j])
    b = d[i]-m*x[i]
    keep = ((b > 0.) & (abs(m)*chart.F < 1.05*b)
            & (abs(np.log(height[i]/height[j])) < .28))
    slopes, intercepts = m[keep], b[keep]
    heights = .5*(height[i]+height[j])[keep]
    mass = np.sqrt(np.minimum(count, 180.)*np.minimum(high-low, 180.))
    votes = np.zeros(len(slopes))
    for start in range(0, len(slopes), 512):
        sub = slice(start, start+512)
        err = abs(slopes[sub, None]*x+intercepts[sub, None]-d)
        gate = abs(np.log(height/heights[sub, None])) < .33
        votes[sub] = (np.maximum(0., 1.-(err/.37)**2)**2*mass*gate).sum(1)
    solutions = [field_face.Plane(*row) for row in
                 native.walls(x,d,height,count,slopes,intercepts,heights,votes)]
    need(solutions, "no_upright_consensus")
    return solutions


def proposals(chart, eyes, cloud, *, probes=None):
    front = top if probes is None else probes
    candidates = []
    for initial in planes(chart, cloud):
        try:
            for line, confidence in front.borders(chart, eyes, initial):
                try:
                    wall = front.front(chart, cloud, line)
                except measure.NUMERIC:
                    continue
                duplicate = any(abs(w.left-wall.left)+abs(w.right-wall.right)
                                +8.*abs(w.intercept-wall.intercept) < 2. for w in candidates)
                if not duplicate:
                    candidates.append(wall)
                    yield wall, confidence
        except measure.NUMERIC:
            continue


def lid(chart,ev,*,probes=None):
    q,valid = ev.observed
    v,u = np.nonzero(valid)
    need(len(u)>=64,"no_stable_samples")
    x,y,a = chart.chart(np.column_stack((u,v)),q[v,u]/64.)
    rise = chart.h*a/chart.B-y
    cloud = field_corner.Cloud(x,y,a,rise).select((rise>7.)&(y>0.)&(a>0.))
    answers = []
    for plane,signs in proposals(chart,ev.eyes,cloud,probes=probes):
        try:
            answers.extend(rim.hypotheses(chart,ev.eyes,cloud,plane,signs,ev.observed,
                                          probes=probes))
        except measure.NUMERIC:
            continue
    return field_lid.choose(answers)


def evaluate(chart, q, mask, eyes, columns, row):
    merit, _, original, _ = row
    box, metrics = anchor.adjust(chart, eyes, q, mask, original, require_two_walls=True)
    outline = facets.outlines(chart, eyes, box)
    cr = np.asarray(box["corners"])
    extra = facets.continuation(chart, columns, cr)
    need(max(extra) <= 4, "wall_continues")
    need(outline["boundary"] > .28 and outline["corner"] > .25 and
         outline["short_arc"] > .15 and outline["fold"] > .12, "broken_outline")
    need(metrics["native_after_px"] < .28 and metrics["optical_after_px"] < .72,
         "inconsistent_reprojection")
    quality = outline["score"]**2*np.sqrt(outline["fold"])*merit**.20
    quality /= ((.40+metrics["optical_after_px"])*(.20+metrics["native_after_px"])
                * (1.+.13*sum(extra)))
    flat = facets.flat_challenge(chart.cam, cr, q, mask)
    return box, dict(outline=outline, continuation=extra, fit=metrics, flat_test=flat, score=float(quality))


def pairs(chart,ev,frames):
    q,valid = ev.observed
    columns = uprights.accumulate(chart,q,valid)
    hits = []
    for row in facets.hypotheses(chart,ev.eyes,columns):
        try:
            model,info = evaluate(chart,q,valid,ev.eyes,columns,row)
            witness = field_solve.witness(model["corners"],frames,chart.cam)
        except measure.NUMERIC:
            continue
        hits.append((model,dict(info,observations=witness)))
    return facets.choose(sorted(hits,key=lambda r:-r[1]["score"]))


@dataclass(frozen=True)
class Start:
    chart: object
    evidence: object
    result: dict


def initialize(frames, cam):
    """Evaluate only the no-reference method; return reusable evidence to tracker."""
    start = time.perf_counter()
    ev = native.Evidence(frames)
    motion = burst.check([(f["raw_left"].copy(),f["raw_right"].copy()) for f in frames])
    chart,plane = support.fit(ev,cam,motion)
    end = time.perf_counter()
    roof = solve.shot(lambda:lid(chart,ev))
    side = solve.shot(lambda:pairs(chart,ev,frames))
    output = inference.select(solve.combine(dict(reason="no_reference"),roof),side)
    record = dict(floor=plane,top=roof,facets=side,unassisted=output, setup_ms=(end-start)*1000.,
                  ms=(time.perf_counter()-start)*1000.)
    return Start(chart,ev,record)
