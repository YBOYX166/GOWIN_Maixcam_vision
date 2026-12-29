"""Opt-in comparison on the registered VGA workstation. The base trigger still
owns the stream, reports, admission checks and the three-visit clock."""
from dataclasses import dataclass, replace
import secrets
from time import perf_counter

from ...panels import need
from ...studio import cadence, exposure_trigger
from . import evaluate, notice, Review


@dataclass(frozen=True)
class Context:
    token: str
    prior: tuple
    until: float
    count: int = 0
    refused: str = ""


class CompareTrigger(exposure_trigger.Trigger):
    modes = (*exposure_trigger.Trigger.modes, "compare", "compare-stop")

    def __init__(self, stream, *, timeout=7.5):
        super().__init__(stream, timeout=timeout)
        self._context = None
        self._pending = None

    def _purge(self):
        self._context = self._pending = None
        self.stream.turn_scope = None

    def status(self):
        with self.guard:
            s = super().status()
            if self._context is not None:
                if self._context.until <= perf_counter() or s["phase"] == "rejected":
                    self._purge()
            return s

    def close(self):
        with self.guard:
            self._purge()
        super().close()

    def start(self, mode, token=None):
        with self.guard:
            if mode == "compare-stop":
                c = self._context
                need(not self.closed and c and c.count and isinstance(token, str) and
                     token.isascii() and secrets.compare_digest(c.token, token), "expired_series")
                self._purge()
                self.series = None
                return {"stopped": True}
            need(not self.closed and self.state["phase"] != "running", "busy")
            now = perf_counter()
            if mode == "compare":
                need(cadence.speed(self.stream.geom) == 42 and not self.reference.active(),
                     "compare_live_only")
                if token == "aimed":
                    self._purge()
                    self.series = None
                    self._context = Context(token, (), now+180.)
                else:
                    c, s = self._context, self.series
                    need(c and s and c.until > now and s.until > now and s.target is not None and
                         c.count == len(s.visits) and c.count in (1, 2) and
                         isinstance(token, str) and token.isascii() and
                         secrets.compare_digest(c.token, token) and
                         secrets.compare_digest(s.token, token), "expired_series")
                self._pending = None
            else:
                self._purge()
            return super().start(mode, token)

    def _evaluate(self, mode, gen, frames, request):
        if mode != "compare":
            return super()._evaluate(mode, gen, frames, request)
        from ...studio import high_exposure
        handoff = []
        result = high_exposure.evaluate(self, "measure", gen, frames, request, comparison=handoff)
        report = result[0]
        with self.guard:
            context = self._context
        if context and report["outcome"] == "solid" and not self.abort.is_set():
            if context.refused:
                check = Review((), notice(context.refused, context.count+1))
            else:
                check = evaluate(context.prior, frames, report, self.stream.geom, gen,
                                 handoff=handoff)
            with self.guard:
                if self._context is context and not self.closed and not self.abort.is_set():
                    self._pending = request, context, check
        return result

    def keep(self, request, token):
        with self.guard:
            context, pending = self._context, self._pending
            if context is None or not pending:
                return super().keep(request, token)
            stored, owner, check = pending
            need(not self.closed and stored == request and owner is context and
                 isinstance(token, str) and token.isascii() and
                 secrets.compare_digest(context.token, token) and
                 context.until > perf_counter(), "expired_series")
            # Do not advance our chain until the original admission, orientation,
            # profile, generation, view novelty and token checks have succeeded.
            receipt = super().keep(request, token)
            self._purge()
            n = receipt["total"]
            if (receipt.get("feedback") is not True or n != context.count+1 or
                    check.decision["count"] != n or receipt.get("accuracy_verified") is not False):
                return receipt
            decision = check.decision
            if n < 3:
                if check.target is not None:
                    # Update the server's admission rule and the user's
                    # instruction together, only after a full admission.
                    self.series = replace(self.series, target=check.target)
                    receipt["next_view"] = check.target.receipt()
                failure = "" if len(check.observations) == n else decision["kind"]
                self._context = Context(receipt["next"], check.observations,
                                        min(context.until, self.series.until), n, failure)
                self.stream.turn_scope = self.series.visits[-1].generation, self._context.until
            else:
                summary = receipt["summary"]
                # Never endorse a diagnostic attached to a different set
                # of spans, even if its three frame identifiers are valid.
                if (not summary.get("ok") or not summary.get("show_model") or
                        (decision["kind"] == "compared" and
                         (decision["method"] != "median" or
                          decision["mm"] != summary["median_mm"]))):
                    decision = notice("base_conflict", n)
            return dict(receipt, turn_comparison=dict(decision, frames=list(receipt["frames"])))
