"""Non-blocking diagnostic session for a sealed three-stop 720p recording.

Exposures eligible for geometry are defined by actual ARM acknowledgements,
never by a rendered image or a presumed reference pose. The display path
does not feed samples back into estimation. Nothing here authorizes a
production measurement, even when all diagnostics pass.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from ... import measure
from ...panels import need
from .. import trackproof as tp, hd_probe, wire
from ..upright import window


@dataclass(frozen=True)
class Check:
    old: object
    inner: object
    roof: int
    geometry: dict
    cam: dict

    @classmethod
    def build(cls, m, c):
        old = hd_probe.prepare_q6(c, m)
        inner, n = window.support(m, c)
        return cls(old, inner, n.get(0, 0), m, c)

    def active(self, frame):
        """Return compatibility, old gate, reason. A negative remains terminal."""
        q, mask = frame.q, frame.trusted
        try:
            evidence = self.inner(q, mask)
            prior = self.old(q, mask)
            need(evidence["ok"], "full_" + evidence["reason"])
            need(set(prior["supported"]) >= {1, 2}, "both_walls_required")
            for row in prior["faces"]:
                if row["conflict"]:
                    need(row["face"] == 0 and self.roof == 0, "original_conflict")
            window.solid_evidence.outside(self.geometry, self.cam, (q, mask))
            return True, prior["ok"], "ok"
        except measure.NUMERIC as e:
            return False, False, str(e)[:72]


@dataclass
class _Handoff:
    """Move the only queued copy of the three image tuples into add().

    A ThreadPoolExecutor retains its argument tuple until the callback exits.
    Passing frames there directly pins all eight originals throughout solve().
    This wrapper is owned by one work item. It never edits any input frame.
    """
    images: tuple | None

    def add(self, actor, **options):
        need(self.images is not None, "history_already_consumed")
        images, self.images = self.images, None
        return actor.add(*images, **options)


class Angles:
    """Call live for each LIVE frame; accumulate complete verified histories separately.

    This class accepts only a diagnostic localhost binding. A transport cut
    invalidates every angle, including pending jobs. No implicit reuse across
    sessions or pauses. The caller attests the hardware and scene setup.
    """

    # Only the automatic session has a sequenced history ledger that
    # prevents re-arming while earlier packets are still outstanding.
    _pipeline_history = False

    def __init__(
        self,
        profile,
        camera,
        *,
        source,
        grid_sha,
        mode,
        confirmed,
        same_support,
        fixed,
        native_crc,
        live_crc
    ):
        need(type(profile) is wire.Profile and profile.peer[0] == "127.0.0.1", "local_only")
        need(
            mode in ("upright", "translation", "extent")
            and confirmed is True
            and same_support is True,
            "witness",
        )
        need(type(fixed) is bool and (mode != "upright" or fixed), "pivot_required")
        self.actor = tp.Book(
            profile,
            camera,
            grid_sha=grid_sha,
            source=source,
            detector="extent" if mode == "extent" else "upright",
        )
        self.native_crc = dict(native_crc)
        self.live_crc = dict(live_crc)
        self.options = dict(
            confirmed=True, **({"fixed": fixed} if mode == "upright" else {"same_support": True})
        )
        self.mode = mode
        self.profile = profile
        self.camera = camera
        self.armed = None
        self.future = None
        self.audit = []
        self.screen = None
        self.report = None
        self.last = None
        self.failure = None
        self.count = 0
        self.retired = []
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="angle")

    def publishable(self, compatible, prior):
        """Final diagnostic gate shared by the canvas and decoded input drivers."""
        return bool(compatible and prior and self.audit and self.audit[-1]["eligible"])

    def cut(self, reason):
        if not self.failure:
            self.failure = str(reason)[:96] or "cut"
            self.screen = None
            self.report = None
            self.armed = None
            if self.future is not None:
                self.future.cancel()
            self.actor.cut(self.failure)

    def close(self):
        self.pool.shutdown(wait=True)
        self.screen = None
        self.actor = None
        self.future = None
        self.armed = None
        self.last = None

    def _run(self, handoff, record):
        t = perf_counter()
        a = record["first"]
        seed = handoff.add(
            self.actor,
            record=record,
            native_crc=[self.native_crc[a + i] for i in range(8)],
            live_crc=[self.live_crc[a + i] for i in range(11)],
        )
        t2 = perf_counter()
        model = seed["model"]
        joint = None
        if record["generation"] == 3:
            joint = self.actor.solve(self.mode, **self.options)
            # Once three attempts exist, never call a refused joint an
            # accepted three-angle observation.
            model = joint["views"][-1] if joint["accepted"] else None
        check = Check.build(model, self.camera) if model is not None else None
        info = dict(
            start=t,
            ready=perf_counter(),
            add_ms=1000 * (t2 - t),
            visit=record["generation"],
            reason=seed["reason"],
            first=record["first"],
            eligible=bool(joint["eligible"] if joint is not None else seed.get("eligible", False)),
            support_ms=seed.get("fit_ms"),
            admission_ms=seed.get("admission_ms"),
            solver_ms=joint.get("solve_ms") if joint is not None else None,
            joint_reason=joint["reason"] if joint is not None else None,
        )
        return check, joint, info

    def _harvest(self):
        if self.future is not None and self.future.done() and not self.failure:
            screen, model, event = self.future.result()
            self.future = None
            if self._pipeline_history:
                need(event.get("visit") == len(self.audit)+1 and
                     event["visit"] in (self.count-1, self.count), "wrong_result_order")
            self.audit.append(event)
            if self._pipeline_history and event["visit"] != self.count:
                # The next exposure is already armed. A previous check must
                # not even run against this frame, irrespective of geometry.
                self.screen = self.report = None
                return
            self.screen, self.report = screen, model

    def still(self, f, receipt):
        if self.failure:
            return
        try:
            need(self.armed is not None and f.full and f.profile == self.profile, "unexpected_still")
            a, marks, tail, burst = self.armed
            need(
                a == receipt["first"]
                and f.seq == a + len(burst)
                and len(marks) == 8
                and len(tail) == 3,
                "invalid_history",
            )
            burst.append(f)
            if len(burst) == 8:
                if self._pipeline_history:
                    # A previous fit can finish between LIVE and the last
                    # history packet. Do not queue another burst behind it.
                    self._harvest()
                    need(len(self.audit) == self.count-1, "previous_fit_pending")
                need("released_s" in receipt and not self.future, "invalid_release")
                self.future = self.pool.submit(
                    self._run, _Handoff((tuple(burst), tuple(marks), tuple(tail))), dict(receipt)
                )
                self.armed = None
        except (ValueError, KeyError, RuntimeError) as e:
            self.cut(e)

    def live(self, f, receipt):
        if self.failure:
            return False, False, False, self.failure
        try:
            need(not f.full and f.profile == self.profile, "not_live")
            need(
                self.last is None or f.follows(self.last, period=(600000, 710526)),
                "discontinuous_live",
            )
            need(-0.002 <= perf_counter() - f.complete_s < 0.120, "expired_live")
            self.last = f
            self._harvest()
            # The ARM receipt announces a fence at the *previous* LIVE.
            if receipt and f.seq == receipt["fence"] + 1:
                need(
                    not self.armed
                    and (self.future is None or (self._pipeline_history and self.count >= 1
                         and len(self.audit) == self.count-1))
                    and self.count < 3
                    and receipt["generation"] == self.count + 1,
                    "overlap",
                )
                self.screen = self.report = None
                self.count += 1
                self.armed = (f.seq, [], [], [])
            if self.armed is not None:
                a, marks, tail, _ = self.armed
                if f.seq < a + 8:
                    marks.append(tp.mark(f))
                elif f.seq < a + 11:
                    tail.append(f)
            if self.screen is None:
                return False, False, False, "no_current_measurement"
            ok, old, reason = self.screen.active(f)
            if not ok:
                self.retired.append(dict(seq=f.seq, reason=reason, visit=self.count))
                self.screen = None
            return bool(ok), bool(ok and self.report and self.report["accepted"]), bool(old), reason
        except (ValueError, KeyError) as e:
            self.cut(e)
            return False, False, False, self.failure
