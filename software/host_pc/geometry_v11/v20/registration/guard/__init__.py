"""Strict three-pose *diagnostic* before attempting any live integration.

The operator must move one carton through three poses in one calibrated
session. The caller supplies a binding token from that session and current
verified local observations. Tokens themselves do not prove identity.
No position, depth, model or image is returned. A fresh current-pixel check
and new held-out validation are still needed before any operational use.
"""
from dataclasses import dataclass
import numpy as np

from .... import measure
from ....panels import need
from ....quality import replicate, repeat_projection
from ... import multiview as mv
from .. import faces, leverage, visit


@dataclass(frozen=True, repr=False)
class Receipt(faces.Local):
    # These are upstream session and calibration/eye-order digests.
    session: bytes
    binding: bytes
    local: visit.Visit


def validate(receipts, *, confirmed):
    need(confirmed is True, "same_carton_not_confirmed")
    need(isinstance(receipts, (list,tuple)) and len(receipts)==replicate.COUNT and
         all(isinstance(a,Receipt) and isinstance(a.local,visit.Visit) for a in receipts),
         "missing_visit")
    for key in ("session","binding"):
        tags = [getattr(r,key) for r in receipts]
        need(all(type(t) is bytes and len(t)==32 and any(t) for t in tags) and
             len(set(tags))==1,"mixed_"+key)
    views = [r.local for r in receipts]
    cam = views[0].pose.cam
    need(all(v.pose.cam==cam for v in views),"different_rig")
    marks = [i for v in views for i in v.exposures]
    need(all(len(v.exposures)==16 for v in views) and len(set(marks))==len(marks) and
         all(type(v) is bytes and len(v)==32 for v in marks),"missing_or_shared_exposure")

    group = list(faces.groups(faces.links(views)))
    need(len(group)==1 and len(group[0][0])==replicate.COUNT,"ambiguous_or_missing_print")
    models = []
    items = []
    reference = None
    for v, mapping in zip(views,group[0][1],strict=True):
        points = v.pose.points()
        order = [1,2,0] if v.pose.side[1]>=v.pose.side[2] else [2,1,0]
        model = measure.geometry(v.pose.side[order],points,cam)
        # Require independently oriented artwork and independently estimated
        # extents to agree on which direction is long and which one is short.
        if reference is None:
            reference = order
        need(np.array_equal(mapping[reference],order),"print_axis_mismatch")
        item = replicate.Measurement.read(dict(model,method=v.method),cam)
        mv.novelty(items,item)
        items.append(item)
        models.append(model)
    status = replicate.compare(items)
    need(status["ok"],status["reason"])
    return models, cam


def diagnostic(receipts, *, confirmed):
    models, cam = validate(receipts,confirmed=confirmed)
    # Target is the current visit only. Keep the same target-first order as
    # the frozen directional trial. Do not try alternatives after a veto.
    ordered = [models[-1],*models[:-1]]
    observations = [leverage.Observation.read(m,cam) for m in ordered]
    spans = leverage.solve(observations,"novelty")
    check = repeat_projection.check([m["corners"] for m in ordered],spans,cam)
    need(check["compatible"],"inconsistent_projection")
    return dict(candidate_mm=spans.tolist(), projection=check,
                diagnostic_only=True, accuracy_verified=False, publishable=False,
                current_pixels_rechecked=False, operator_confirmed=True)
