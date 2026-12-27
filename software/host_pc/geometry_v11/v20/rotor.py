"""Acquire a new upright pose in a short, explicitly armed turn session.

An earlier cuboid locates image search windows only. Each new orientation
is selected on BOTH current eyes by image derivatives, then fitted to
current optical samples and native Q6. There is no nominal rotation input,
archive, reference image, learned model or list of known dimensions.

This is a development-only path. A rejected fresh observation never
generates a new output copied from the previous pose.
"""
import numpy as np

from udp_contest_v9 import reliable
from .. import measure
from ..joint import current, facets, inference, lines, uprights
from ..optics import bootstrap, projective
from ..panels import need
from ..quality import repeat_projection, replicate, solid_evidence, visibility
from ..v19 import acquire, track_seed
from . import continuous, hd, multiview as mv


def orbit(chart, previous):
    """Enumerate 180 degrees modulo symmetry. Order by visible left and right."""
    ref = replicate.Measurement.read(previous,chart.cam)
    pose = projective.Pose.read(previous["corners"],chart.cam)
    need(pose.axes[0] @ chart.n >= np.cos(np.radians(2.)), "tilt_changed")
    l, w, h = ref.spans
    # Preserve the measured centre as a SEED, including the observed
    # distance to the floor, to avoid propagating fitted floor height bias.
    center = pose.center
    mid = center - [.5*chart.B,0.,0.]
    t = np.radians(np.arange(-89.5,90.,.5))[:,None]
    a = np.cos(t)*chart.u + np.sin(t)*chart.t
    b = -np.sin(t)*chart.u + np.cos(t)*chart.t
    # Choose the common corner nearest the binocular mid-point.
    a *= np.where((a@mid)>0,1.,-1.)[:,None]*l
    b *= np.where((b@mid)>0,1.,-1.)[:,None]*w
    left = np.where((a@chart.u < b@chart.u)[:,None],a,b)
    right = a+b-left
    axes = np.stack([np.broadcast_to(h*chart.n,left.shape),left,right],axis=1)
    c = center + projective.BITS[None]@axes
    # Both vertical walls must be seen in both eyes, including the most
    # oblique eye. No grazing face or extrapolated content outside FOV.
    eyes = np.array([[0.,0.,0.],[chart.B,0.,0.]])
    facing = np.einsum("bij,bkj->bik",axes[:,1:],c[:,0,None,:]-eyes)
    good = (facing>0.).all((1,2)) & (c[:,:,2].min(1)>60.)
    return c[good],np.degrees(t[good,0])


def response(chart, ev, corners):
    """Score entire projected edge sets, not single high-contrast stripes."""
    rear = 7 if chart.n @ corners[0,1] < 0. else 1
    ij = np.array(((2,3),(4,5),(0,1),(0,2),(0,4),(3,rear),(5,rear)))
    # Same positions in the two eyes. Interiors and common hinge constrain
    # the orientation; a long face cannot dominate the short side.
    faces = np.linspace(.09,.91,25)
    a,b = corners[:,ij[:,0]],corners[:,ij[:,1]]
    points = a[:,:,None,:] + ((b-a)[:,:,None,:]*faces[:,None])
    seg = lines.projection(corners,chart.cam)
    uv = lines.projection(points,chart.cam)
    tangent = seg[:,:,ij[:,1]]-seg[:,:,ij[:,0]]
    length = np.maximum(1.e-6,np.linalg.norm(tangent,axis=-1))
    normal = tangent[..., [1,0]]*[1.,-1.]/length[...,None]
    # Sample 2.5 px apart, same band as the existing optical witness.
    energy = []
    for k, im in enumerate(ev.eyes):
        h,w = im.shape
        steps = 1.25*normal[k,:,:,None,:]
        delta = lines.sample(im,uv[k]+steps) - lines.sample(im,uv[k]-steps)
        energy.append(delta)
    left,right = energy
    agree = np.minimum(abs(left),abs(right))*(left*right>0)
    quality = np.clip(agree/19.,0.,1.).mean(-1)
    score = np.exp(np.log(.04+quality).mean(-1))
    valid = (((seg>2.) & (seg<[w-3.,h-3.])).all((0,2,3))
             & (length.min((0,2))>6.))
    return score*valid


def hypotheses(chart, ev, previous, *, limit=5):
    c, theta = orbit(chart,previous)
    need(len(c)>0,"no_possible_turn")
    scores = response(chart,ev,c)
    seen = []
    for i in np.argsort(-scores):
        if scores[i]<=0. or len(seen)>=limit:
            break
        if any(abs(theta[i]-s)<2. for s in seen):
            continue
        seen.append(theta[i])
        size = lines.basis(c[i])[1][[1,2,0]]
        yield float(theta[i]), (float(scores[i]),None,measure.geometry(size,c[i],chart.cam),None)


def refit(chart, ev, frames, previous, trace):
    q, mask = ev.observed
    columns = uprights.accumulate(chart,q,mask)
    candidates, trace["search"] = [], []
    for theta,row in hypotheses(chart,ev,previous):
        item = dict(yaw_seed=theta, response=float(row[0]))
        trace["search"].append(item)
        try:
            box, proof = bootstrap.evaluate(chart,q,mask,ev.eyes,columns,row)
            need(max(continuous.continues(box["corners"],chart.cam,ev))<=.5,"wall_continues")
            candidates.append((box,proof))
            item.update(gain=proof["flat_test"]["gain_px"], merit=proof["score"])
        except measure.NUMERIC as exc:
            item["declined"] = str(exc)[:68]
    cam = chart.cam
    box, info, work = track_seed.adjudicate(candidates,frames,cam)
    trace.update(work, flat_gain=float(info["flat_test"]["gain_px"]))
    proposal = inference.select({},box)
    need("dims" in proposal, "no_consensus")
    engine = current.Refit(chart,ev.eyes,q,mask,proposal)
    acquire.half_check(trace,ev,engine)
    visibility.check(frames,cam,proposal)
    solid_evidence.check(proposal,cam,ev.eyes,ev.observed,refit=engine)
    state = acquire.Initial(chart,ev,proposal,engine,trace)
    selected = acquire.reviewed(state,frames,"refine").proposal
    need(max(continuous.continues(selected["corners"],cam,ev))<=.5,"wall_continues")
    return selected


def consistency(previous, candidate, cam):
    """Require a new direction and a compatible centre in both eyes."""
    prior = replicate.Measurement.read(previous,cam)
    item = replicate.Measurement.read(candidate,cam)
    mv.novelty([prior],item)
    points = np.array([previous["xyz"],candidate["xyz"]])
    uv = lines.projection(points,cam)
    movement = np.linalg.norm(uv[:,0]-uv[:,1],axis=-1)
    change = np.ptp(cam["fx"]*cam["baseline_mm"]/points[:,2])
    need(movement.max()<=repeat_projection.MAX_MOVE_PX and change<=.5, "pivot_moved")
    return dict(changed_px=movement.tolist(), depth_delta_px=float(change),
                pose_change_deg=float(mv.distinct(prior,item)))


def oriented(frames, cam, previous, chart, ev, trace):
    selected = refit(chart,ev,frames,previous,trace)
    shape = hd.geometry(selected,cam)
    q, conf = frames[-1]["disp_q"], frames[-1]["conf"]
    endpoint = hd.check_q6(q,reliable(q,conf),cam,selected)
    need(endpoint["ok"],endpoint["reason"])
    model = dict(shape,method=selected["method"],
                 adjusted=bool(selected.get("review",{}).get("applied")),
                 dual_support=bool(selected.get("dual_support",False)))
    trace.update(consistency=consistency(previous,model,cam),endpoint=endpoint)
    return model
