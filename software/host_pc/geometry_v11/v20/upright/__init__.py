"""Diagnostic 8+3 measurements, only for upright cartons on observed ground.

The ordinary perimeter, live and firmware gates remain unchanged. The
sensitivity of a candidate to thin unobservable faces is always reported.
"""

import numpy as np
from ... import measure
from ...joint import lines
from ...panels import need
from .. import faceprint as fp, hd_probe as hd, rigid, turnset, hd_evidence, continuity
from ..perimeter.scene import Scene
from .window import verify
from .unfold import Upright


def acquire(visit, cam):
    try:
        need(len(visit) == 11, "need_8_plus_3")
        hd_evidence.validate(visit[:8])
        projection = Upright(Scene(visit[:8], cam))
        pose = projection.start()
        model = dict(hd.geometry(dict(corners=pose.points()), cam), method="walls")
        audit = verify(model, cam, visit)
        return dict(model=model, reason="ok", wall_px=projection.rib_mad, window=audit)
    except measure.NUMERIC as e:
        return dict(model=None, reason=str(e)[:96] or "no_geometry")


def register(shots, cam, boxes, tr):
    la, start = fp.initial(boxes, cam)
    visits = [rigid.Feature.observe(b, cam, f[3]) for b, f in zip(boxes, shots, strict=True)]
    terms = rigid.system(la, visits, cam)
    eyes = fp.average([a[:4] for a in shots])
    p = start
    for _ in range(2):
        ties = fp.ties.collect(la, p, cam, eyes)
        tr.setdefault("associations", []).append(ties.trace())
        p = fp.fit(p, ties, terms)
    need(np.max(abs(p[6:])) < np.deg2rad(fp.multiview.MIN_SEPARATION * 0.5), "turn_outside_basin")
    check = fp.ties.collect(la, p, cam, fp.average([s[4:8] for s in shots]))
    tr["print_check"] = fp.confirm(check, p)
    output = []
    tr["shift_px"] = []
    tr["windows"] = []
    for old, v, s in zip(boxes, la.vertices(p), shots, strict=True):

        value = dict(hd.geometry(dict(corners=v, dims=p[:3]), cam), method="walls")
        prev = np.asarray(old["corners"])
        need(np.array_equal(lines.facing(prev, cam), lines.facing(v, cam)), "changed_face")
        shift = float(
            np.linalg.norm(lines.projection(v, cam) - lines.projection(prev, cam), axis=-1).max()
        )
        tr["shift_px"].append(shift)
        need(shift <= fp.LIMIT, "projection_disagrees")
        tr["windows"].append(verify(value, cam, s))
        output.append(value)
    return output


def estimate(shots, cam, *, confirmed, fixed):
    """Require the caller's persistent same-carton and turn-centre witness."""
    need(confirmed is True and fixed is True, "confirm_same_pivot")
    cam = hd.camera(cam, require_hd=True)
    turnset.bind(shots, [{} for _ in shots], cam)
    tr = {}
    out = dict(
        accepted=False,
        diagnostic_only=True,
        accuracy_verified=False,
        identity_verified=False,
        repeat_only=True,
        detail=tr,
        legacy_ok=False,
    )
    try:
        out["seeds"] = [acquire(shot, cam) for shot in shots]
        boxes = [item["model"] for item in out["seeds"]]
        need(all(boxes), "missing_view")
        values = register(shots, cam, boxes, tr)
        legacy = all(w["legacy_ok"] for w in tr["windows"]) and all(
            s["window"]["legacy_ok"] for s in out["seeds"]
        )
        out.update(views=values, accepted=True, reason="ok", legacy_ok=legacy)
    except measure.NUMERIC as ex:
        out["reason"] = str(ex)[:96] or "rejected"
    # A separate screen can veto display. It cannot certify identity.
    out["continuity"] = continuity.inspect(
        out, cam, eyes=fp.average([s[4:8] for s in shots]) if out["accepted"] else None
    )
    return out
