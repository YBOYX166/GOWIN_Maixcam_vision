"""Continuous upright nomination after an otherwise valid burst lacks a box.

The discrete angular samples are starting points only. Inverse depth is
affine per plane after gravity alignment. Estimate its peak and both plane
slopes (coupled by metric orthogonality) before running the existing local
nine-parameter solve. No changed inlier limits or class-specific priors.
"""
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares

from udp_contest_v9 import reliable
from .. import field_corner as fc, measure, panels
from ..joint import current, facets, inference, lines, uprights
from ..optics import bootstrap
from ..panels import need
from ..quality import solid_evidence, visibility
from ..v19 import acquire, track_seed
from . import hd, hd_evidence


def continuous(chart, columns, height, profile):
    x, d, votes, h = (columns.x, columns.disparity, columns.votes, columns.height)
    keep = ((x > profile.left+2.) & (x < profile.right-2.) & (h > .24*height)
            & (h < 1.27*height) & (np.abs(np.log(d/profile.peak)) < .29))
    x, d, votes, h = (v[keep] for v in (x, d, votes, h))
    need(len(x) >= 6 and min(np.sum(x > profile.middle),np.sum(x < profile.middle))>=2,
         "insufficient_side_columns")
    # Reuse the physical vote strength and residual scale of uprights.triples.
    weights = np.sqrt(np.minimum(1., np.sqrt(votes/45.)) *
                      (.40+.60*np.maximum(0.,1.-(np.log(h/height)/.235)**2)))

    def residual(parameters):
        peak, theta = parameters
        return (fc.inverse(x, profile.middle, peak, theta, chart.F)-d)*weights

    off = np.arctan(profile.middle/chart.F)
    bounds = ([.8*profile.peak, .13-off], [1.3*profile.peak, 1.44-off])
    fit = least_squares(residual, [profile.peak, profile.angle], loss="cauchy",
                        f_scale=.18, bounds=bounds, x_scale="jac")
    need(fit.success and not fit.active_mask.any() and np.linalg.matrix_rank(fit.jac)==2,
         "orientation_underdetermined")
    return fc.Profile(*profile.edges, *fit.x)


def continues(corners, cam, ev):
    """Independent veto for a vertical stripe embedded in the visible wall.

    Extrapolate the actual plane to neighbouring pixels, without extending
    a disparity edge by filtering. A majority in each temporal half beyond
    the 11x11 radius, out to the existing far ribbons, contradicts the end.
    """
    c = np.asarray(corners, float)
    xy = lines.projection(c, cam)[0]
    normals, _ = lines.basis(c)
    h, w = ev.observed[0].shape
    beyond = []
    for k, other in ((2,2),(4,1)):
        normal = normals[other]
        a, b = xy[k], xy[k+1]
        vec = b-a
        length = np.linalg.norm(vec)
        need(length>6., "unresolved_outer_edge")
        axis = vec[[1,0]] * [1.,-1.]/length
        if axis @ (a-xy[0])<0.:
            axis = -axis
        # Ignore corners, the lid and shadows at the floor.
        anchor = a + np.linspace(.25,.75,max(8,int(length*.5)))[:,None]*vec
        ij = np.rint(anchor[:,None]+np.arange(6,11)[:,None]*axis).astype(int)
        x, y = ij.transpose(2,0,1)
        in_bounds = (x>=0)&(x<w)&(y>=0)&(y<h)
        rays = panels.rays(ij.reshape(-1,2), cam)
        rho = normal@c[0]
        need(abs(rho)>.25,"grazing_plane")
        expected = ((rays@normal).reshape(x.shape)*cam["fx"]*cam["baseline_mm"]/rho
                    +cam["d_cx"])
        y,x = y.clip(0,h-1),x.clip(0,w-1)
        good = in_bounds & (expected>0.) & (expected<96.)
        votes = good & ev.pairs[1:,y,x] & (abs(ev.med[1:,y,x]/64.-expected)<=.5)
        beyond.append(float(np.min(np.mean(np.mean(votes, axis=2)>.5, axis=1))))
    return beyond


def proposals(chart, ev, frames, trace, *, boundary=True):
    q, mask = ev.observed
    columns = uprights.accumulate(chart, q, mask)
    candidates, extended = [], 0
    for weight, coarse, raw, _ in facets.hypotheses(chart, ev.eyes, columns):
        try:
            height = raw["dims"][2]
            refined = continuous(chart, columns, height, coarse)
            upper,y1 = facets.boundary(chart,ev.eyes,refined,height,True)
            lower,y0 = facets.boundary(chart,ev.eyes,refined,height,False)
            need(min(upper,lower)>.18,"no_consistent_boundaries")
            seed = fc.Chart((chart.n,y0),chart.cam).box(refined,y0-y1)
            box, proof = bootstrap.evaluate(chart,q,mask,ev.eyes,columns,
                                            (weight,refined,seed,None))
            if boundary and max(continues(box["corners"],chart.cam,ev)) > .5:
                extended += 1
                continue
            candidates.append((box,proof))
        except measure.NUMERIC:
            continue
    trace.update(surviving=len(candidates),continuation_veto=extended)
    box, info, work = track_seed.adjudicate(candidates,frames,chart.cam)
    trace.update(work, flat_gain=float(info["flat_test"]["gain_px"]))
    proposal = inference.select({},box)
    need("dims" in proposal, "no_consensus")
    return proposal


def reviewed(frames, chart, ev, log, *, boundary=True):
    """Apply the same independent geometry checks used for a normal HD box."""
    proposal = proposals(chart,ev,frames,log,boundary=boundary)
    cam = chart.cam
    measure.geometry(proposal["dims"], proposal["corners"], cam)
    engine = current.Refit(chart, ev.eyes, *ev.observed, proposal)
    acquire.half_check(log, ev, engine)
    visibility.check(frames,cam,proposal)
    solid_evidence.check(proposal,cam,ev.eyes,ev.observed,refit=engine)
    state = acquire.Initial(chart,ev,proposal,engine,log)
    selected = acquire.reviewed(state,frames,"refine").proposal
    if boundary:
        need(max(continues(selected["corners"],cam,ev))<=.5,"wall_continues")
    return selected


def eligible(audit):
    return (audit.get("combined")=="missing_views" and audit.get("floor_observed") is True
            and audit.get("source")=="measured_floor"
            and audit.get("facets") not in ("single_plane_explains_corner","ok"))


def rescue(frames,cam,*,boundary=True):
    """Independent hypothesis. Caller rejects it on conflicting primary evidence."""
    cam = hd.camera(cam, require_hd=True)
    trace = dict(floor_observed=True, source="measured_floor", motion=hd_evidence.validate(frames))
    ev = hd_evidence.evidence(frames,trace)
    chart, trace["floor"] = hd_evidence.floor(ev,cam)
    box = reviewed(frames,chart,ev,trace,boundary=boundary)
    shape = hd.geometry(box,cam)
    q, conf = frames[-1]["disp_q"], frames[-1]["conf"]
    endpoint = hd.check_q6(q,reliable(q,conf),cam,box)
    need(endpoint["ok"],endpoint["reason"])
    review = box.get("review",dict(applied=False,reason=trace.get("review","seed")))
    return (dict(shape,method=box["method"],adjusted=bool(review["applied"]),
                 dual_support=bool(box.get("dual_support",False))),
            dict(endpoint=endpoint, continuous=hd._plain(trace),boundary=hd._plain(review),
                 solution=trace.get("review","seed"), adjusted=bool(review["applied"])))


def reconstruct(frames,cam):
    """No override of an accepted solid, conflict or failed integrity gate."""
    start = perf_counter()
    model,audit = hd.reconstruct(frames,cam)
    if model is not None or not eligible(audit):
        return model,audit
    audit["primary_reason"] = audit["reason"]
    try:
        model,proof = rescue(frames,cam)
        audit.update(proof, solver="v20_continuous",combined="ok",reason="ok",visibility="checked")
        return model,audit
    except measure.NUMERIC as exc:
        audit["continuous_reason"] = str(exc)[:96]
        return None,audit
    finally:
        audit["elapsed_ms"] = (perf_counter()-start)*1000.
