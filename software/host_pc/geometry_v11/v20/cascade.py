"""Explicit experimental selection for a *single* original OSH4 burst.

A box with a verified lid retains the lid solver. No prior dimensions or
past images are supplied to the extent solver. It cannot remove a source,
time, camera, competing-method, flat-wall or evidence veto. A newly proposed
shape must independently pass every current-view gate.
"""
from time import perf_counter

from . import continuous, envelope


def eligible(box, trace):
    return (trace.get("source")=="measured_floor" and trace.get("floor_observed") is True
            and trace.get("reason") in ("ok","missing_views")
            and trace.get("facets")!="single_plane_explains_corner"
            and (box is None or box.get("method")!="top"))


def reconstruct(frames,cam):
    t = perf_counter()
    original, note = continuous.reconstruct(frames,cam)
    if not eligible(original,note):
        return original, note
    other, proof = envelope.reconstruct(frames,cam)
    result, info = (original,note) if other is None else (other,proof)
    audit = dict(info, base_reason=note["reason"], base_solver=note["solver"],
                 extent_reason=proof["reason"], extent_adopted=other is not None,
                 elapsed_ms=1000.*(perf_counter()-t), experimental=True)
    return result, audit
