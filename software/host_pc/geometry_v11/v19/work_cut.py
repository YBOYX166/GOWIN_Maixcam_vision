"""Cooperative cancellation for one immutable cuboid search.

A cut never stands for a failed geometric test.  It must unwind through
all numeric fallback paths.  The owner signals the worker once, never
interrupts native code and never schedules a replacement on a second worker.
"""
from threading import Event
from time import perf_counter


class Retired(Exception):
    """The current capture segment no longer owns this computation."""


def uninterrupted(stage):
    """Standalone geometry calls have no asynchronous owner."""


class StopWork:
    def __init__(self):
        self._event = Event()
        self.requested = self.observed = None
        self.stage = ""

    def request(self):
        # Single writer: the acquisition controller. The worker observes
        # the timestamp only once the event has been set.
        if self._event.is_set():
            return False
        self.requested = perf_counter()
        self._event.set()
        return True

    def __call__(self, stage):
        if self._event.is_set():
            self.observed = perf_counter()
            self.stage = stage
            raise Retired(stage)
