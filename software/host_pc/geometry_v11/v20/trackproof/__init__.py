"""Retrospective 720p OHX1 + LIVE evidence for isolated geometry workers.

No camera authority is created here. add and solve are serial worker calls.
cut is terminal and may run concurrently with either operation. A caller
must discard already dispatched replies after a stream reset or cancellation.
"""

from copy import deepcopy
from dataclasses import asdict
from threading import Lock
from time import perf_counter

from ... import measure
from .. import continuity, faceprint, hd_probe, translation, upright, wire
from .contract import bind, digest, mark, need, reopen

__all__ = ["Book", "mark", "reopen"]
_REJECT = measure.NUMERIC + (KeyError, TypeError, IndexError, OverflowError, AttributeError,
                             RuntimeError, ZeroDivisionError)
_FLAGS = dict(diagnostic_only=True, metric_authorized=False, repeat_only=True,
              identity_verified=False, accuracy_verified=False, current=False)


def _sha(value):
    return (type(value) is str and len(value)==64 and value!="0"*64
            and all(c in "0123456789abcdef" for c in value))


def _why(err):
    return str(err)[:128] or "invalid_evidence"


def _refusal(reason):
    return dict(_FLAGS, accepted=False, legacy_ok=False, eligible=False, views=[], seeds=[],
                detail={}, reason=reason, eligibility_reason=reason,
                continuity=dict(status="unresolved", reason="upstream_refused",
                                additional_veto=True, identity_verified=False))


def _failed(reason):
    return dict(_FLAGS, model=None, eligible=False, reason=reason)


def _header(profile, cam, grid_sha, source):
    need(type(profile) is wire.Profile and profile.peer[0]=="127.0.0.1"
         and profile.calib_id==0x06000001, "loopback_diagnostic_only")
    need(_sha(grid_sha) and _sha(source) and source!=grid_sha, "missing_source_or_grid_sha")
    ref = dict(contract="OHX1-LIVE-8+3-v1", profile=asdict(profile), grid_sha=grid_sha,
               source=source, camera=cam, camera_sha=digest(cam), diagnostic_only=True)
    return dict(ref, binding_sha=digest(ref))


def _visit(header, visit, detector, verified):
    evidence = dict(header, **visit.evidence, detector=detector, source_crc_verified=verified)
    return dict(evidence, visit_sha=digest(evidence))


def _reference(visit, native_crc, live_crc, expected):
    need((native_crc is None)==(live_crc is None),"incomplete_sender_crc")
    verified = native_crc is not None
    need(expected is None or verified==expected,"changed_sender_crc_policy")
    if verified:
        for field, data in (("native_crc", native_crc), ("live_crc", live_crc)):
            need(type(data) in (tuple,list) and all(type(k) is int for k in data)
                 and list(data)==visit.evidence[field],"wrong_sender_"+field)
    return verified


def _collect(mode, cam, seeds, shots):
    detail = {}
    out = dict(_refusal("rejected"), solver=mode, shared_center=mode=="upright",
               seeds=seeds, detail=detail)
    try:
        op = upright.register if mode=="upright" else translation.joint
        values = op(shots, cam, [s["model"] for s in seeds], detail)
        need(len(values)==len(detail["windows"])==3,"missing_view")
        legacy = all(row["legacy_ok"] for row in detail["windows"]) and all(
            seed["window"]["legacy_ok"] for seed in seeds)
        out.update(accepted=True, views=values, reason="ok", legacy_ok=legacy)
    except measure.NUMERIC as exc:
        out["reason"] = _why(exc)
    out["continuity"] = continuity.inspect(
        out, cam, eyes=faceprint.average([s[4:8] for s in shots]) if out["accepted"] else None)
    # Keep geometry acceptance separate, exactly as in translation.estimate.
    # Do not let geometric acceptance override the older probe or print veto.
    reason = (out["reason"] if not out["accepted"] else
              "legacy_q6_not_confirmed" if not out["legacy_ok"] else
              out["continuity"]["reason"] if out["continuity"]["additional_veto"] else "ok")
    out.update(eligible=reason=="ok", eligibility_reason=reason)
    return out


class Book:
    """One acquisition session, one calibration source, at most three stops.

    grid_sha is the digest of the FPGA LUT bytes, not its packet wrapper.
    source is the digest of the original public optical receipts. Both are
    out-of-band bindings from the caller, not fields in the OSH4 protocol.
    """

    def __init__(self, profile, cam, *, grid_sha, source, detector="upright"):
        need(type(detector) is str and detector in ("upright","extent"),"unknown_detector")
        self._detector = detector
        self._verified = None
        self._profile = profile
        self._cam = hd_probe.camera(cam, require_hd=True)
        self._header = _header(profile, self._cam, grid_sha, source)
        self._serial = Lock()
        self._state = Lock()
        self._stops = []
        self._cache = {}
        self._closed = None

    def cut(self, reason):
        """Invalidate in flight work and drop retained images. Never re-arm."""
        with self._state:
            if self._closed is None:
                self._closed = _why(reason) if reason else "cancelled"
            self._stops.clear()
            self._cache.clear()

    def add(self, burst, witness, tail, *, record, native_crc=None, live_crc=None):
        """Check one released stop, fit once and report any concrete failure.

        Invalid transport closes the book. A valid stop with no visible box
        consumes that stop, returns model=None and blocks the joint fit.
        A new attempt must use a new book, not replace a failed angle.
        Optional independent sender digests require both 8 native CRCs and
        11 LIVE CRCs in order, consistently for every stop in this book.
        """
        with self._serial:
            with self._state:
                if self._closed:
                    return _failed(self._closed)
                prior = tuple(v for v, _ in self._stops)
            start = perf_counter()
            try:
                need(len(prior)<3, "too_many_stops")
                visit = bind(self._profile, burst, witness, tail, deepcopy(record), prior)
                checked = _reference(visit, native_crc, live_crc, self._verified)
                evidence = _visit(self._header, visit, self._detector, checked)
                admitted = perf_counter()
                with self._state:
                    if self._closed:
                        return _failed(self._closed)
                if self._detector=="extent":
                    from .. import extent as method
                else:
                    method = upright
                seed = method.acquire(visit.images, dict(self._cam))
                end = perf_counter()
                seed.update(_FLAGS, evidence=evidence, stop=len(prior)+1,
                            eligible=bool(seed["model"] and seed["window"]["legacy_ok"]),
                            admission_ms=1000*(admitted-start), fit_ms=1000*(end-admitted))
            except _REJECT as exc:
                self.cut(_why(exc))
                return _failed(self._closed)
            with self._state:
                if self._closed:
                    return _failed(self._closed)
                self._verified = checked
                self._stops.append((visit, seed))
                return deepcopy(seed)

    def solve(self, mode, *, confirmed=False, same_support=False, fixed=False):
        """One cached diagnostic fit per algorithm, never the current pose.

        accepted is the upstream geometric test. Only eligible jointly passes
        the old Q6 gate and continuity veto. Neither authorizes metrology.
        """
        with self._serial:
            with self._state:
                if self._closed:
                    return _refusal(self._closed)
                if type(mode) is not str or mode not in ("upright","translation","extent"):
                    return _refusal("unknown_solver")
                if (mode=="extent") != (self._detector=="extent"):
                    return _refusal("detector_mismatch")
                if mode=="upright" and (confirmed is not True or fixed is not True):
                    return _refusal("confirm_same_pivot")
                if mode!="upright" and (confirmed is not True or same_support is not True):
                    return _refusal("witness_required")
                if mode in self._cache:
                    return deepcopy(self._cache[mode])
                if len(self._stops)!=3:
                    return _refusal("three_turns_required")
                stops = tuple(self._stops)
            shots = tuple(v.images for v,_ in stops)
            seeds = [deepcopy(seed) for _,seed in stops]
            first = next((s for s in seeds if s["model"] is None), None)
            started = perf_counter()
            try:
                if first:
                    out = dict(_refusal(first["reason"]), failed_stop=first["stop"],
                               seeds=seeds, solver=mode)
                else:
                    out = _collect(mode, dict(self._cam), seeds, shots)
                evidence = dict(self._header, visit_sha=[s["evidence"]["visit_sha"] for s in seeds],
                                solver=mode, confirmed=True, fixed=mode=="upright",
                                same_support=mode!="upright")
                out.update(evidence=dict(evidence, series_sha=digest(evidence)),
                           solve_ms=1000*(perf_counter()-started))
            except _REJECT as exc:
                self.cut(_why(exc))
                return _refusal(self._closed)
            with self._state:
                if self._closed:
                    return _refusal(self._closed)
                self._cache[mode] = out
                return deepcopy(out)
