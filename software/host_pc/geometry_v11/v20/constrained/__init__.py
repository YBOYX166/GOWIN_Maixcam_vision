"""Offline three-stop fit. An acquisition seed is never a measurement ticket.

prepare() reads one 8-frame burst. freeze() seals all candidates BEFORE the
independent LIVE exposures are opened. review() is purely a sequence of vetoes.
Only the synthetic experiment may inspect rejected numerical candidates.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json

import numpy as np

from ... import measure
from ...panels import need
from ...quality import solid_evidence
from .. import hd, hd_probe, continuity, turnset, upright, wire
from . import ground
from .readout import prepare


@dataclass(frozen=True, repr=False)
class Plan:
    payload: bytes
    digest: str

    def unpack(self):
        need(sha256(self.payload).hexdigest() == self.digest, "changed_plan")
        return json.loads(self.payload)


def _identity(visits, cam):
    if not all(v.initial is not None and v.ordinary for v in visits):
        reason = "missing_independent_seed"
    else:
        try:
            return continuity.check([v.initial for v in visits], cam, [v.check for v in visits])
        except (*measure.NUMERIC, KeyError, IndexError, TypeError, AttributeError) as ex:
            reason = str(ex)[:96] or "no_border_witness"
    return dict(status="unresolved", reason=reason, additional_veto=True, identity_verified=False,
                requires_external_witness=True, diagnostic_only=True, accuracy_verified=False)


def freeze(visits, *, confirmed, same_support, ablate=False):
    """Same object, stationary calibrated rig and common support required.

    confirmed is an explicit external witness, never established by texture.
    In synthetic challenges it is merely the hypothesis under test.
    """
    need(confirmed is True and same_support is True, "witness_required")
    need(len(visits) == 3, "three_static_visits_required")
    cam = hd_probe.camera(visits[0].cam, require_hd=True)
    need(all(k.cam == cam for k in visits), "sensor_changed")
    keys = [s for k in visits for s in k.signatures]
    need(len(set(keys)) == len(keys) == 48, "reused_exposure")
    fits = ground.solve(visits, cam, prints=True)
    if ablate:
        for i, j in combinations(range(3), 2):
            # Each pair derives its own normal, scale and pose estimates.
            # The omitted visit is never involved in these estimates.
            fits[f"pair{i}{j}"] = ground.solve([visits[i], visits[j]], cam, prints=False)["shape"]
    body = dict(cam=cam, fits=fits, independent=[v.describe() for v in visits],
                continuity=_identity(visits, cam), diagnostic_only=True)
    payload = json.dumps(hd._plain(body), sort_keys=True, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return Plan(payload, sha256(payload).hexdigest())


def _fields(frames, count):
    need(len(frames) == count, "missing_live_exposure")
    data = []
    for q, flag in frames:
        need(isinstance(q, np.ndarray) and isinstance(flag, np.ndarray)
             and q.shape == flag.shape == hd_probe.HD and q.dtype == np.uint16
             and flag.dtype == np.uint8 and not np.any(flag & (255 ^ wire.CONF_LIVE)),
             "live_q6_flags_only")
        data.append(dict(disp_q=q, conf=flag))
    return data


def _one(model, cam, frames):
    """Run the historical gates unchanged, plus per-frame results without early exit."""
    if model is None:
        return dict(strict=False, reason="missing", frames=[], original=None)
    point = hd_probe.prepare_q6(cam, model)
    scope, _ = upright.window.support(model, cam)
    rows = []
    for f in frames:
        q = f["disp_q"]
        use = wire.reliable(q, f["conf"])
        old, full = point(q, use), scope(q, use)
        try:
            solid_evidence.outside(model, cam, (q, use))
            edge = "ok"
        except measure.NUMERIC as ex:
            edge = str(ex)[:96]
        rows.append(dict(old=old["reason"], full=full["reason"], border=edge,
                         supported=full["supported"],
                         conflict=[s["face"] for s in full["faces"] if s["conflict"]]))
    try:
        record = upright.verify(model, cam, [None]*8 + frames)
        reason = "ok" if record["legacy_ok"] else "historical_veto"
    except measure.NUMERIC as ex:
        record, reason = None, str(ex)[:96]
    all_clear = all(r["old"] == r["full"] == r["border"] == "ok" for r in rows)
    if not all_clear and reason == "ok":
        reason = "frame_veto"
    return dict(strict=reason == "ok", reason=reason, frames=rows, original=record)


def review(plan, live, *, independent):
    """Only Q6 and the three native LIVE flags per exposure.

    Caller verifies station/session, independent exposure IDs and timestamps.
    Reusing buffers or passing the full confidence byte is rejected here too.
    """
    need(independent is True and len(live) == 3, "three_live_sequences_required")
    frozen = plan.unpack()
    cam = frozen["cam"]
    sets = [_fields(v, 3) for v in live]
    for key in ("disp_q", "conf"):
        arrays = [f[key] for v in sets for f in v]
        need(not any(np.shares_memory(a, b) for a, b in combinations(arrays, 2)), "repeated_live")
    starts = frozen["independent"]
    base, seeds = [], []
    for s, v in zip(starts, sets, strict=True):
        m = s["proposal"]
        proof = _one(m, cam, v)
        base.append(proof)
        original = proof["original"] if s["original_available"] else None
        seeds.append(dict(model=m if original else None, window=original,
                          reason=("ok" if original else proof["reason"])
                          if s["original_available"] else s["reason"]))
    reports = {}
    for key, fit in frozen["fits"].items():
        use = [int(c) for c in key[-2:]] if key.startswith("pair") else [0, 1, 2]
        trials = fit["candidates"]
        reports[key] = [_one(m, cam, sets[i]) for m, i in zip(trials, use, strict=True)] if trials else []
    linked = frozen["fits"]["linked"]
    witnesses = reports["linked"]
    original_ok = all(s["original_available"] and v["strict"]
                      for s, v in zip(starts, base, strict=True))
    linked_ok = len(witnesses) == 3 and all(t["strict"] for t in witnesses)
    witness = frozen["continuity"]
    blockers = []
    if not original_ok:
        blockers.append("independent_veto")
    if linked["reason"] != "ok":
        blockers.append(linked["reason"])
    elif linked.get("stability") != "ok":
        blockers.append(linked["stability"])
    if linked.get("transfer") != "ok":
        blockers.append(linked.get("transfer", "missing_transfer"))
    if not linked_ok:
        blockers.append("live_veto")
    if witness["additional_veto"]:
        blockers.append(witness["reason"])
    result = dict(accepted=not blockers, reason=blockers[0] if blockers else "ok",
                  identity_verified=False, diagnostic_only=True, accuracy_verified=False,
                  repeat_only=True, shared_center=False, metric_authorized=False,
                  continuity=witness, seeds=seeds, legacy_ok=original_ok and linked_ok,
                  detail=dict(frozen=plan.digest, independent=base, checks=reports,
                              print_check=linked.get("print_check", []), vetoes=blockers,
                              windows=[v["original"] for v in witnesses]))
    if not blockers:
        result["views"] = linked["candidates"]
    return result


def estimate(shots, cam, *, confirmed, same_support):
    """Adapter for the existing three 8+3 bursts; no raw exposure is stored."""
    need(confirmed is True and same_support is True, "witness_required")
    need(len(shots) == 3 and all(len(v) == 11 for v in shots), "need_three_bursts")
    visits = [prepare(v[:8], cam) for v in shots]
    plan = freeze(visits, confirmed=confirmed, same_support=same_support)
    # Only after all hypotheses have been fixed may exposure uniqueness be
    # checked over the complete visit and held-out LIVE fields be unpacked.
    turnset.bind(shots, [{} for _ in shots], cam)
    live = [[(f["disp_q"], f["conf"] & wire.CONF_LIVE) for f in v[8:]] for v in shots]
    return review(plan, live, independent=True)
