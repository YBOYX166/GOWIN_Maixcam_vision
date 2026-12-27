"""Fixed-centre third-visit recovery and joint geometry, strictly offline.

All three visits must have independent, fixed-pivot, operator-witnessed
identity. For each, use the first eight images for optical measurement
and three additional, distinct images for Q6 evidence only. No current
pose, countable exposure, or calibration authority is produced here.
"""

from __future__ import annotations
from zlib import crc32

import numpy as np
from udp_contest_v9 import reliable
from ... import measure
from ...panels import need
from ...quality import solid_evidence
from .. import association, hd_evidence, hd_probe, rigid, wire, recover
from ..recover import rim


def check(slot, model, cam):
    """All three reserved witnesses must confirm the particular option."""
    probe = hd_probe.prepare_q6(cam, model)
    for f in slot[8:]:
        q = f["disp_q"]
        trusted = reliable(q, f["conf"] & wire.CONF_LIVE)
        support = probe(q, trusted)
        need(support["ok"], support["reason"])
        solid_evidence.outside(model, cam, (q, trusted))


def bind(turns, options, cam):
    seen = set()
    need(len(turns) == len(options) == 3, "three_turns_required")
    for slot, choices in zip(turns, options, strict=True):
        need(len(slot) == 11 and type(choices) is dict and len(choices) <= 3, "incomplete_visit")
        hd_evidence.validate(slot[:8])
        for j, f in enumerate(slot):
            if j >= 8:
                rigid.image(f)
            for eye in ("raw_left", "raw_right"):
                key = crc32(np.ascontiguousarray(f[eye]))
                need(key not in seen, "reused_exposure")
                seen.add(key)
        for item in choices.values():
            hd_probe.geometry(item, cam)


def third(slots, options, cam, anchors, trace):
    missing = [j for j, v in enumerate(options) if not v]
    if not missing:
        return options
    need(len(missing) == 1, "two_qualified_views_required")
    j = missing[0]
    prior = [v[tag] for v, tag in zip(options, anchors, strict=True) if v]
    for tag, func in [("turn", recover.recover), ("rim", rim.recover)]:
        try:
            candidate = func(slots[j][:8], cam, prior, confirmed=True, fixed=True)
            check(slots[j], candidate, cam)
            full = [{tag: candidate} if k == j else v for k, v in enumerate(options)]
            association.resolve(full, cam, confirmed=True, fixed=True)
        except measure.NUMERIC as error:
            trace[tag] = str(error)[:88]
            continue
        trace.update(assisted=tag, which=j)
        return full
    raise ValueError("third_not_established")


def resolve(turns, options, anchors, cam, *, confirmed, fixed):
    """Inputs are already measured independent choices; no external lengths.

    The public caller must own sensor-mode and capture-session checks.
    A rejected trial never replaces a successful independent estimate.
    """
    need(confirmed is True and fixed is True, "confirm_one_fixed_pivot")
    cam = hd_probe.camera(cam, require_hd=True)
    bind(turns, options, cam)
    need(
        len(anchors) == 3 and all(not c or tag in c for c, tag in zip(options, anchors, strict=True)),
        "wrong_original",
    )
    log = {}
    result = dict(
        compatible=False, diagnostic_only=True, accuracy_verified=False, repeat_only=True, details=log
    )
    try:
        full = third(turns, options, cam, anchors, log)
        basic = association.resolve(full, cam, confirmed=True, fixed=True)
        selected = [c[t] for c, t in zip(full, basic["visits"], strict=True)]
        for slot, model in zip(turns, selected, strict=True):
            check(slot, model, cam)
        result.update(compatible=True, checked_median=basic, selected=selected)
    except measure.NUMERIC as error:
        log["model"] = str(error)[:88]
        return result
    try:
        joint = rigid.refine(
            selected,
            cam,
            [row[3] for row in turns],
            [row[7] for row in turns],
            confirmed=True,
            fixed=True,
        )
        views = []
        for slot, old, points in zip(turns, selected, joint["measured_corners_mm"], strict=True):
            box = dict(
                hd_probe.geometry(dict(corners=points, dims=joint["dims"]), cam), method=old["method"]
            )
            check(slot, box, cam)
            views.append(box)
        result.update(candidate=joint, candidate_views=views)
    except measure.NUMERIC as error:
        log["joint"] = str(error)[:88]
    return result
