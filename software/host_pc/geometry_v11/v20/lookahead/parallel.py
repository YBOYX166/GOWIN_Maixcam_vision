"""Opt-in OSH4 panel solver. Only one verified 8-exposure burst in flight.

The mailbox's two readers are spawned before capture. There is no retained
scene state. A receiver error is fatal to that measurement. In particular an
IPC failure cannot downgrade the consensus to whichever branch finished.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from multiprocessing import get_context
from time import perf_counter, process_time
from types import SimpleNamespace
import traceback

import numpy as np

from ... import measure
from .. import link, wire
from ..cadence import merge, worker
from ..resection import branch
from . import graph


# Shared observations contain seven HD planes of 8-bit flags/intensities,
# a pair of 8-bit images and three 16-bit medians. No raw image aliases.
LAYOUT = (("med", 3, "<u2"), ("pairs", 3, "?"), ("pool", 3, "u1"),
          ("seen", 1, "?"), ("eyes", 2, "u1"))
DATA_SIZE = wire.COUNT * sum(n*np.dtype(code).itemsize for _, n, code in LAYOUT)


@dataclass(frozen=True)
class _Batch:
    job: int
    epoch: int
    calibration: tuple
    stamps: tuple
    evidence_crc: int


def _stamp(tags, job, epoch, cam, checksum):
    # The packet receiver already checked address, packet and frame CRCs,
    # both timestamp domains, compact-LIVE association, period and order.
    if len(tags) != 8 or any(
        type(f) is not wire.Frame or f.full or f.profile != tags[0].profile
        or any(arr is not None for arr in (f.q, f.conf, f.trusted, f.preview))
        or i and (not f.follows(tags[i-1]) or f.complete_s < tags[i-1].complete_s)
        for i, f in enumerate(tags)
    ):
        raise ValueError("lookahead_input_descriptor")
    identities = tuple((f.profile, f.segment, link.identity(f), f.crc, f.commit_ticks,
                        f.first_s, f.complete_s) for f in tags)
    return _Batch(job, epoch, tuple(sorted(cam.items())), identities, checksum)


def _observations(buffer, frames, *, publish=None):
    """Only the primary process writes the exact, already-reduced observation."""
    offset, columns = 0, {}
    for name, n, code in LAYOUT:
        dest = np.ndarray((n, wire.HEIGHT, wire.WIDTH), code, buffer=buffer, offset=offset)
        if publish is not None:
            if name == "seen":
                dest[0] = publish.observed[1]
            elif name == "eyes":
                for dst, src in zip(dest, publish.eyes, strict=True):
                    dst[:] = src
            else:
                dest[:] = getattr(publish, name)
        dest.flags.writeable = False
        columns[name] = dest
        offset += dest.nbytes
    if offset != DATA_SIZE or len(buffer) != DATA_SIZE:
        raise ValueError("lookahead_observation_layout")
    return SimpleNamespace(med=columns["med"], pool=columns["pool"], pairs=columns["pairs"],
                           observed=(columns["med"][0], columns["seen"][0]),
                           eyes=tuple(columns["eyes"]), items=(frames[7], frames[3], frames[7]))


def _require_unchanged(tags, pixels):
    if any(tag.crc != wire.crc32(image) for tag, image in zip(tags, pixels, strict=True)):
        raise RuntimeError("shared_snapshot_changed")


def _secondary(channel, payload, observations):
    """No selector, endpoint publication, previous pose or reference label here."""
    try:
        import cv2
        cv2.setNumThreads(1)
        pixels = worker._view(payload)
        pixels.flags.writeable = False
        channel.send(("ready", DATA_SIZE))
        previous = 0
        with ThreadPoolExecutor(1, thread_name_prefix="panel-roof") as helpers:
            while True:
                msg = channel.recv()
                if msg is None:
                    return
                ticket, tags, cam, chart, trace = msg
                started = perf_counter()
                cpu = process_time()
                if (type(ticket) is not _Batch or ticket.job <= previous or chart.cam != cam
                        or _stamp(tags, ticket.job, ticket.epoch, cam,
                                  wire.crc32(observations)) != ticket):
                    raise RuntimeError("stale_prepared_evidence")
                previous = ticket.job
                burst = worker._restore(tags, pixels)
                frames = tuple(f.pixels for f in burst)
                ev = _observations(observations, frames)
                p = graph.Prepared(frames, cam, ev, chart, trace)
                surface = helpers.submit(graph._surface, p)
                other = graph._independent(p, graph._Columns(p))
                reply = other, surface.result()
                if wire.crc32(observations) != ticket.evidence_crc:
                    raise RuntimeError("evidence_changed")
                _require_unchanged(tags, pixels)
                channel.send(("branches", ticket, reply,
                              (perf_counter()-started)*1000., (process_time()-cpu)*1000.))
                del reply, other, ev, p, frames, burst, surface, chart, trace, msg
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        channel.send(("error", traceback.format_exc(limit=6)))
    finally:
        channel.close()


def _receive(other, ticket, stats):
    if not other.poll(60.):
        raise TimeoutError("secondary_solver_timeout")
    reply = other.recv()
    if reply[0] == "error":
        raise RuntimeError(reply[1])
    if len(reply) != 5 or reply[0] != "branches" or type(reply[1]) is not _Batch or reply[1] != ticket:
        raise RuntimeError("unrelated_branches")
    stats.update(secondary_ms=reply[3], secondary_cpu_ms=reply[4])
    return reply[2]


def _fit(burst, tags, cam, epoch, job, pool, secondary, observations, stats):
    start = perf_counter()
    frames = tuple(f.pixels for f in burst)
    try:
        p = graph.Prepared.read(frames, cam)
    except measure.NUMERIC:
        # For missing/invalid support keep every original no-floor branch,
        # repeated-eye veto and rejection. No speculative result is used.
        stats["shared"] = False
        base, audit, options = branch.candidates(frames, cam)
    else:
        stats.update(shared=True, prepare_ms=(perf_counter()-start)*1000.)
        # Publish once and discard the temporary copy. All four branches now
        # read the same immutable bytes, checked again before any release.
        p = replace(p, ev=_observations(observations, frames, publish=p.ev))
        ticket = _stamp(tags, job, epoch, p.cam, wire.crc32(observations))
        secondary.send((ticket, tags, p.cam, p.chart, p.trace))
        def drain():
            return _receive(secondary, ticket, stats)
        selected = graph._select(p, pool, remote=drain)
        if wire.crc32(observations) != ticket.evidence_crc:
            raise RuntimeError("corrupt_prepared_evidence")
        base, audit, options = graph._boundary(p, *selected)
        audit = dict(audit, elapsed_ms=(perf_counter()-start)*1000.)
    proof = None if base is None else next(item.probe for item in options if item.box is base)
    return link.Measurement(burst[0].seq, burst[-1].seq, epoch, base, audit,
                            (perf_counter()-start)*1000., proof, burst[-1].tick, options)


def _primary(pipe, payload, secondary, observations):
    try:
        import cv2
        cv2.setNumThreads(1)
        pixels = worker._view(payload)
        pixels.flags.writeable = False
        if not secondary.poll(50.) or secondary.recv() != ("ready", DATA_SIZE):
            raise RuntimeError("secondary_startup")
        pipe.send(("ready", worker.CAPACITY))
        job = 0
        with ThreadPoolExecutor(1, thread_name_prefix="panel-top") as helpers:
            while True:
                command = pipe.recv()
                if command is None:
                    secondary.send(None)
                    return
                if command[0] == "joint":
                    pipe.send(merge.resolve(*command[1:]))
                    continue
                tags, cam, epoch, solver = command
                if solver != "panel":
                    raise ValueError("panel_only")
                job += 1
                started, cpu = perf_counter(), process_time()
                _stamp(tags, job, epoch, cam, 0)
                burst = worker._restore(tags, pixels)
                ready = perf_counter()
                stats = dict(verify_ms=1000.*(ready-started), worker_s=started)
                result = _fit(burst, tags, cam, epoch, job, helpers, secondary, observations, stats)
                stats["fit_ms"] = (perf_counter()-ready)*1000.
                _require_unchanged(tags, pixels)
                stats["worker_cpu_ms"] = (process_time()-cpu)*1000.
                pipe.send(("ok", result, stats))
                del result, burst, command, tags
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send(("error", traceback.format_exc(limit=6)))
    finally:
        secondary.close()
        pipe.close()


class _Mailbox(worker._Mailbox):
    """Keep the original copy, submit, response binding and joint protocols."""
    def __init__(self):
        ctx = get_context("spawn")
        self._buffer = ctx.RawArray("B", worker.CAPACITY)
        self._views = worker._view(self._buffer)
        self._prepared = ctx.RawArray("B", DATA_SIZE)
        self.history = deque(maxlen=64)
        self._pipe, child = ctx.Pipe()
        a, b = ctx.Pipe()
        self._other = ctx.Process(target=_secondary, args=(b, self._buffer, self._prepared),
                                  name="OSH4-independent")
        self._worker = ctx.Process(target=_primary, args=(child, self._buffer, a, self._prepared),
                                   name="OSH4-panel")
        try:
            self._other.start()
            self._worker.start()
            a.close()
            b.close()
            child.close()
            if self._get(60.) != ("ready", worker.CAPACITY):
                raise RuntimeError("solver_startup")
            self._feed = ThreadPoolExecutor(1, thread_name_prefix="OSH4-mailbox")
        except BaseException:
            a.close()
            b.close()
            child.close()
            self._stop()
            raise

    def _stop(self):
        # Neither payload nor observations can be cleared until BOTH readers
        # have terminated, including when a solver has timed out or failed.
        try:
            if self._worker.is_alive():
                self._pipe.send(None)
        except (OSError, EOFError):
            pass
        finally:
            self._pipe.close()
            for p in (self._worker, self._other):
                if p.pid is not None:
                    p.join(3.)
                    if p.is_alive():
                        p.terminate()
                        p.join()
                p.close()
            self._views.view("u1").fill(0)
            np.frombuffer(self._prepared, "u1").fill(0)
            self._buffer = self._views = self._prepared = None


class LookaheadStation(merge.DeferredJoint, link.Station):
    """Drop-in for an already bound panel station. Use only inside guarded main."""
    def __init__(self, *args, solver="panel", defer_joint=True, **kwargs):
        if solver != "panel" or defer_joint is not True:
            raise ValueError("deferred_panel_required")
        self._pending = self._arm_fence = self.last_joint = None
        self._defer = True
        self._series = 0
        self.merge_history = deque(maxlen=64)
        super().__init__(*args, solver=solver, **kwargs)
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pool = _Mailbox()

    def _poll(self):
        try:
            super()._poll()
        except Exception:
            # A pipe or worker failure is a hard integrity failure. Retire the
            # series and let the owner recreate the station after close().
            self.collect.cut("lookahead_failure")
            self.cancel_turns("lookahead_failure")
            self.result = self.last_live_s = None
            raise

    @property
    def fit_history(self):
        return tuple(self.pool.history)
