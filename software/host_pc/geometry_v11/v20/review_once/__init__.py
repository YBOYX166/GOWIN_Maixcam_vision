"""Single-pass diagnostic verification of a frozen three-stop proposal.

Visit-major order. At most three reliability masks live at any point.
No state or decision is shared between poses, sessions or frames.
The sealed constrained.review remains the differential oracle.
"""
from copy import deepcopy
from itertools import combinations
import json
from weakref import ref as weak
import numpy as np

from ... import measure
from ...panels import need
from .. import constrained as ref, wire


def planes(frames):
    need(len(frames) == 3, "missing_live_exposure")
    return [(f["disp_q"], wire.reliable(f["disp_q"], f["conf"])) for f in frames]


def one(model, cam, native):
    """Both old and full-window witnesses, plus all per-frame conflicts.

    Keep the first failure of window.verify in its original order but
    still evaluate every remaining frame. The same old probe, inner probe
    and exterior test are used only once for each model and new exposure.
    """
    need(len(native)==3, "missing_live_exposure")
    if model is None:
        return dict(strict=False, reason="missing", frames=[], original=None)
    sparse = ref.hd_probe.prepare_q6(cam, model)
    window, count = ref.upright.window.support(model, cam)
    rows = []
    first = None
    for q, reliable in native:
        old, full = sparse(q, reliable), window(q, reliable)
        edge = None
        try:
            ref.solid_evidence.outside(model, cam, (q, reliable))
        except measure.NUMERIC as ex:
            edge = str(ex)[:96]
        if first is None:
            if not full["ok"]:
                first = "full_"+full["reason"]
            elif not set(old["supported"]) >= {1, 2}:
                first = "both_walls_required"
            elif any(s["conflict"] and (s["face"] != 0 or count.get(0)!=0)
                     for s in old["faces"]):
                first = "original_conflict"
            elif edge is not None:
                first = edge
        rows.append(dict(old=old["reason"], full=full["reason"],
                         border=edge if edge is not None else "ok", supported=full["supported"],
                         conflict=[a["face"] for a in full["faces"] if a["conflict"]]))
    if first is not None:
        return dict(strict=False,reason=first[:96],frames=rows,original=None)
    reasons = [row["old"] for row in rows]
    old_ok = all(r=="ok" for r in reasons)
    record = dict(eligible_pixels=[count.get(t,0) for t in range(3)], original=reasons,
                  legacy_ok=old_ok,roof_visible_support=count.get(0,0)>0)
    complete = all(r["old"]==r["full"]==r["border"]=="ok" for r in rows)
    return dict(strict=complete, reason="ok" if complete else
                ("frame_veto" if old_ok else "historical_veto"), frames=rows, original=record)


def _immutable(f):
    owner = f
    while type(owner) is np.ndarray:
        owner = owner.base
    return (type(f) is np.ndarray and not f.flags.writeable and f.flags.c_contiguous
            and type(owner) is bytes)


def _key(model,cam):
    return json.dumps(ref.hd._plain([cam,model]),allow_nan=False,sort_keys=True,
                      separators=(",",":"))


class Original:
    """One already checked single view. Weak references cannot retain images.

    The fast path requires the same immutable bytes-backed ndarray objects,
    offsets and unchanged model and camera. No cross-generation lookup,
    caller-supplied verdict or alias from a different allocation.
    """
    def __init__(self,model,cam,data):
        ref._fields([(r["disp_q"],r["conf"]) for r in data],3)
        arrays = [f[k] for f in data for k in ("disp_q","conf")]
        self._ref = (tuple((weak(a),a.ctypes.data) for a in arrays)
                     if all(map(_immutable,arrays)) else ())
        self._key = _key(model,cam)
        self._proof = one(model,cam,planes(data))

    def proof(self):
        return deepcopy(self._proof)

    def match(self,model,cam,data):
        if not self._ref or _key(model,cam)!=self._key:
            return False
        arrays = [f[k] for f in data for k in ("disp_q","conf")]
        return len(self._ref)==len(arrays) and all(
            ptr() is a and address==a.ctypes.data and _immutable(a)
            for (ptr,address),a in zip(self._ref,arrays,strict=True))


def _by_visit(frozen, groups, originals):
    seeds, independent = [], []
    fits = frozen["fits"]
    checks = {key:[] for key in fits}
    schedule = {}
    for key, fit in fits.items():
        ids = tuple(map(int,key[-2:])) if key.startswith("pair") else (0,1,2)
        choices = fit["candidates"]
        need(tuple(sorted(set(ids))) == ids and set(ids)<={0,1,2}, "invalid_baseline")
        schedule[key] = dict(zip(ids,choices,strict=True)) if choices else {}
    for i, (s, group) in enumerate(zip(frozen["independent"],groups,strict=True)):
        native = planes(group)
        seed = s["proposal"]
        prior = originals[i] if originals else None
        if type(prior) is Original and prior.match(seed,frozen["cam"],group):
            evidence = prior.proof()
        else:
            evidence = one(seed,frozen["cam"],native)
        independent.append(evidence)
        original = evidence["original"] if s["original_available"] else None
        seeds.append(dict(model=seed if original else None, window=original,
                          reason=s["reason"] if not s["original_available"] else
                          ("ok" if original else evidence["reason"])))
        for key, by_stop in schedule.items():
            if i in by_stop:
                checks[key].append(one(by_stop[i], frozen["cam"],native))
        del native
    return seeds, independent, checks


def review(plan, live, *, independent, originals=()):
    need(independent is True and len(live)==3, "three_live_sequences_required")
    need(type(originals) is tuple and len(originals) in (0,3), "wrong_originals")
    frozen = plan.unpack()
    groups = [ref._fields(row,3) for row in live]
    for key in ("disp_q","conf"):
        fields = [x[key] for g in groups for x in g]
        need(not any(np.shares_memory(a,b) for a,b in combinations(fields,2)), "repeated_live")
    seeds, base, checks = _by_visit(frozen, groups, originals)
    original_ok = all(row["original_available"] and test["strict"]
                      for row,test in zip(frozen["independent"],base,strict=True))
    tested = checks["linked"]
    linked_ok = len(tested)==3 and all(s["strict"] for s in tested)
    linked, witness = frozen["fits"]["linked"], frozen["continuity"]
    vetoes = []
    if not original_ok:
        vetoes.append("independent_veto")
    if linked["reason"]!="ok":
        vetoes.append(linked["reason"])
    elif linked.get("stability")!="ok":
        vetoes.append(linked["stability"])
    if linked.get("transfer")!="ok":
        vetoes.append(linked.get("transfer","missing_transfer"))
    if not linked_ok:
        vetoes.append("live_veto")
    if witness["additional_veto"]:
        vetoes.append(witness["reason"])
    detail = dict(frozen=plan.digest,independent=base,checks=checks,vetoes=vetoes,
                  windows=[s["original"] for s in tested],print_check=linked.get("print_check",[]))
    result = dict(accepted=not vetoes,reason=vetoes[0] if vetoes else "ok",
                  identity_verified=False, diagnostic_only=True, accuracy_verified=False,
                  repeat_only=True, shared_center=False, metric_authorized=False,
                  legacy_ok=original_ok and linked_ok,continuity=witness,seeds=seeds,detail=detail)
    if not vetoes:
        result["views"] = linked["candidates"]
    return result
