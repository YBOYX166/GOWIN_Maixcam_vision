"""Offline, one-thread observation of a single production facets Probe.

    with diagnostics(probe, stats):
        facet = probe.challenge(measure.planes(frame), frame)

No replay, new measurements, Guard substitution, method patching or extra
decisions. Totals are integers only. challenge.* is the terminal accounting;
fit.*, warp.*, motion.* and surface.* are sub-attempts and may overlap. In
particular an initial rejection can recover before the terminal decision.
Timing with tracing enabled does NOT measure live throughput.
"""
from collections import Counter
from contextlib import contextmanager
import sys

import numpy as np
from udp_contest_v9 import reliable
from geometry_v11.joint import current
from geometry_v11.v19 import flank, lock, probe_backend, tracked_motion as tm


# Never use arbitrary exception messages as keys. All other dynamic suffixes
# are fixed names, face indices 0..2 or two eye names.
_KNOWN = frozenset("""
motion_at_object global_lighting_change motion_inputs broad_motion clipped_hull
lost_second_surface lost_binocular_edges changed_surface different_surface
untextured_motion no_translation_consensus asymmetric_motion motion_outside
visibility_change signature_outside depth_outside outside_local_range moving_box
poor_current_fit nearer_occlusion local_occlusion clipped_change invalid_cuboid
unobservable_surface inconsistent_sides displaced_center clipped_cuboid
no_current_facets invalid_facet clipped_facet edge_on_facet missing_facet_witness
zero_facet negative_projection singular_facet clipped_stereo
pose_kernel_anchor_changed
""".split())


def _reason(exc):
    arg = exc.args[0] if exc.args else None
    return arg if type(arg) is str and arg in _KNOWN else "other"


def _audit_surface(count, prefix, patch, q, conf, actual):
    """Explain a rejected or partially supported call on its actual patch.

    Diagnostic recomputation only. The translated patch is a shallow copy
    with different addresses, prediction AND reference. Missing data are
    never attributed to a residual failure before support has been checked.
    """
    code, mask = q[patch.y, patch.x], conf[patch.y, patch.x]
    strong = reliable(code, mask) & ((mask & 192) == 192)
    residual = patch.seed - code.astype(float)/64.
    ok = strong & (abs(residual) < .78)
    predicted = []
    count[prefix + ".audits"] += 1
    for axis, face, bands in zip(patch.supported, patch.by_face, patch.regions, strict=True):
        p = prefix + (".axis0.", ".axis1.", ".axis2.")[int(axis)]
        ids = face[ok[face]]
        n, ns = len(ids), int(strong[face].sum())
        count[p+"audits"] += 1
        count[p+"samples"] += len(face)
        count[p+"strong"] += ns
        count[p+"inliers"] += n
        checks = {"minimum8": n < 8, "fraction19": n < .19*len(face),
                  "inlier52": n < .52*ns}
        for name, groups in (("xband", bands[:4]), ("yband", bands[4:])):
            failed = sum(int(ok[g].sum()) < max(1., .15*len(g)) for g in groups)
            checks[name] = failed > 0
            count[p+name+"_misses"] += failed
        if not any(checks.values()):
            e = residual[ids]
            center = float(np.median(e))
            median = abs(center)
            mad = max(.10, float(np.median(abs(e-center)))*1.4826)
            drift = float(np.median(abs(code[ids]/64.-patch.reference[ids])))
            checks.update(median=median >= .5, mad=mad >= .50, drift=drift > .24)
            count[p+"residual_checks"] += 1
            for key, val in (("abs_median", median), ("sigma", mad), ("drift", drift)):
                count[p+key+"_millipx_sum"] += round(val*1000)
        reasons = [name for name, bad in checks.items() if bad]
        for name in reasons:
            count[p+"fail."+name] += 1
        if reasons:
            count[p+"first."+reasons[0]] += 1
        else:
            count[p+"pass"] += 1
        predicted.append(0 if reasons else n)
    # This checks the reference replay against the result that was actually
    # observed, including accelerated rejections (whose counts aren't returned).
    if actual is None:
        differs = np.count_nonzero(predicted) >= 2
    else:
        differs = np.count_nonzero(predicted) < 2 or predicted != list(actual)
    if differs:
        count[prefix+".audit_disagreement"] += 1


def _overlap(count, key, local):
    # Guard short-circuits at the first overlap. Report both geometric
    # intersections separately, not as two rejects or as raw motion sources.
    hits = []
    for name, (rect, body) in zip(("left", "right"), local["projected"], strict=True):
        n = int(np.count_nonzero(local["margin"][rect] & body))
        count[key+"."+name+"_pixels"] += n
        hits.append(bool(n))
    side = (".none", ".left_only", ".right_only", ".both")[int(hits[0])+2*int(hits[1])]
    count[key+side] += 1
    if side == ".none":
        count[key+".audit_disagreement"] += 1


_CHALLENGE = flank.Probe.challenge.__code__
_FIT = {lock.Differential.update.__code__: "initial",
        current.Refit.update.__code__: "initial", lock.translated.__code__: "translated"}
_PATCH = current.Patches.measure.__code__
_ACCEL = probe_backend.MeasuredPatches.measure.__code__
_STAGE = {lock.Motion.propose.__code__: "warp",
          tm.Guard.changes.__code__: "motion.changes",
          lock.LocalChange.check.__code__: "local",
          flank.visible.__code__: "visible"}
_HOT = tm.hot_samples.__code__
_PACKED = tm.tracked_kernel.Threshold.samples.__code__
_CHECK = tm.disjoint.__code__
_TRACK = {*_FIT, *_STAGE, _HOT, _PACKED, _CHECK, _PATCH, _ACCEL}


class _Trace:
    """Per-call local trace callbacks retain no frame, pixels or traceback."""

    def __init__(self, probe):
        self.probe = probe
        self.count = Counter()
        self.active = False
        self.changed = 0

    def __call__(self, frame, event, arg):
        if event != "call":
            return None
        code = frame.f_code
        if code is not _CHALLENGE and (not self.active or code not in _TRACK):
            return None
        try:
            return self._enter(frame, code)
        except Exception:
            self.count["diagnostics.errors"] += 1
            return None

    def _enter(self, frame, code):
        count = self.count
        guard = self.probe.guard
        parent = frame.f_back.f_code
        if code is _CHALLENGE:
            if self.active or frame.f_locals["self"] is not self.probe:
                return None
            self.active = True
            self.changed = 0
            key = "challenge"
            outside = getattr(guard, "outside_changes", 0)
            count["guard.absent" if guard is None else "guard.present"] += 1
        elif code in _FIT:
            if parent is not lock.Lock.update.__code__:
                return None
            key = "fit."+_FIT[code]
        elif code in (_PATCH, _ACCEL):
            if parent is _ACCEL:
                count["surface.accelerator_fallback"] += 1
                return None
            if parent not in _FIT:
                return None
            key = "surface."+_FIT[parent]
            count[key+(".dispatcher" if code is _ACCEL else ".numpy")] += 1
        elif code is _CHECK:
            if frame.f_back.f_locals.get("self") is not guard:
                return None
            if parent is tm.Guard.before.__code__:
                key = "motion.before_seed"
            elif parent is tm.Guard.after.__code__:
                key = ("motion.after_fixed" if frame.f_locals["margin"] is guard.fixed
                       else "motion.after_current")
            else:
                return None
        elif code is _HOT:
            eye = frame.f_back.f_locals["eye"]
            key = ("hot.left", "hot.right")[eye]
        elif code is _PACKED:
            key = "hot.packed"
        else:
            key = _STAGE[code]
        count[key+".attempts"] += 1
        frame.f_trace_lines = False
        error = None

        def leave(f, event, result):
            nonlocal error
            try:
                if event == "exception":
                    error = _reason(result[1])
                elif event == "return":
                    # A Python exception exits via a None return event.
                    # Successful disjoint() and changes() can also return None.
                    reason = error if result is None else None
                    count[key+(".reject."+reason if reason else ".success")] += 1
                    if code is _CHALLENGE:
                        self.active = False
                        if getattr(guard, "outside_changes", 0) > outside:
                            count["guard.outside_changes"] += 1
                    elif code in (_PATCH, _ACCEL):
                        if reason == "lost_second_surface" or (result is not None and 0 in result[2]):
                            vals = f.f_locals
                            _audit_surface(count, key, vals["self"], vals["q"], vals["c"],
                                           None if reason else result[2])
                    elif code is _CHECK and reason == "motion_at_object":
                        _overlap(count, key, f.f_locals)
                        # This is the presence of hot samples in the current
                        # input, not attribution to any particular hot pixel.
                        if key == "motion.after_fixed":
                            count[key+".anchor_zones"] += 1
                        else:
                            input_eyes = ("unknown", "left", "right", "both")[self.changed]
                            count[key+".hot_input."+input_eyes] += 1
                    elif code is _HOT and result is not None:
                        n = int(np.count_nonzero(result))
                        count[key+".samples"] += n
                        if n:
                            self.changed |= 1 if key == "hot.left" else 2
                    elif code is _PACKED and result is not None:
                        self.changed = int(result[0]) & 3
                        for name, mask in zip(("left", "right"), result[1], strict=True):
                            n = int(np.count_nonzero(mask))
                            count["hot."+name+".samples"] += n
                            if bool(n) != bool(result[0] & (1 if name == "left" else 2)):
                                count["hot.packed.audit_disagreement"] += 1
                    elif key == "motion.changes" and reason == "broad_motion":
                        # The open-preview coverage proof may still establish
                        # isolation. Only challenge.* is the final disposition.
                        protected = f.f_locals.get("protected")
                        stage = ("projected_area" if protected is None else
                                 "expanded_area" if np.any(protected) else "empty_projection")
                        count["motion.broad."+stage] += 1
                    elif key == "warp" and result is not None:
                        count["warp.zero" if result == (0, 0) else "warp.nonzero"] += 1
            except Exception:
                count["diagnostics.errors"] += 1
            return None
        return leave


@contextmanager
def diagnostics(probe, stats):
    """Accumulate counts on exit, even if the challenge raises unchanged.

    An existing trace (such as a debugger) is never displaced. In that case
    only diagnostics.skipped_trace is incremented. Reject diagnostic reports
    with errors, skipped traces or audit disagreements. Do not nest.
    """
    if sys.gettrace() is not None:
        stats["diagnostics.skipped_trace"] = stats.get("diagnostics.skipped_trace", 0)+1
        yield
        return
    trace = _Trace(probe)
    sys.settrace(trace)
    try:
        yield
    finally:
        sys.settrace(None)
        for key, value in trace.count.items():
            stats[key] = stats.get(key, 0)+int(value)
