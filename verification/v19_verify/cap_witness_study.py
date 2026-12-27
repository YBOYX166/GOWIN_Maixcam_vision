"""Simultaneous A/B on real open-face nominations. Private, serial verifier.

Uses only immutable RAM windows. No exposed service, source control action,
model publication, live performance qualification or image serialization.
"""
import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from pathlib import Path
import time
from unittest.mock import patch

import dev_roll as d
import reentry_compare as rc
import cap_hypothesis as option
import motion_audit_study as motion
import remote_eligibility as distant
from geometry_v11 import measure
from geometry_v11.field_lab import panel
from geometry_v11.v19 import flank, calibration_only

METHODS = ("original", "witness")


def files():
    return rc.files(motion) | d.version(*(Path(m.__file__).resolve() for m in (rc, option, distant, distant.groups)),
                                       Path(__file__).resolve())


def capture(ev, frames, report, scan, *args, **kwargs):
    if len(args) != 9 or kwargs or args[6:9] != (1, 1, 12.) or args[0] is not ev.eyes:
        return scan(*args, **kwargs)
    record = []
    real = panel.field_edges.peak_list

    def query(*terms):
        p = real(*terms)
        record.append(p)
        return p

    try:
        with patch.object(panel.field_edges, "peak_list", query):
            return scan(*args)
    except measure.NUMERIC as exc:
        if str(exc) != "ambiguous_border":
            raise
        d.require(len(record) == 1 and not report, "inconsistent scan")
        report["observed"] = True
        try:
            return option.rescue(scan, args, ev, frames, record[0], report)
        except measure.NUMERIC as why:
            report["abstain"] = str(why)[:48]
            raise exc from None


@contextmanager
def observe(report):
    # The local optical challenge is only installed inside contacts(). A
    # completed cuboid can never enter it. Test reruns do not share state.
    solve, contacts, scan = flank.solve, flank.contacts, panel.scan

    def run(ev, cam, frames, *a, **kw):
        def consider(*args, **opts):
            d.require(args[0] is ev and args[1] is cam, "different wall")
            def top(*terms, **keys):
                return capture(ev, frames, report, scan, *terms, **keys)

            with patch.object(panel, "scan", top):
                return contacts(*args, **opts)

        with patch.object(flank, "contacts", consider):
            return solve(ev, cam, frames, *a, **kw)

    with patch.object(flank, "solve", run):
        yield
    d.require((solve, contacts, scan) == (flank.solve, flank.contacts, panel.scan), "hook escaped")


def window(geom, rays, rows, methods, stats, audit=True):
    reference, challenge = rc.score, flank.Probe.challenge
    calls = stats.get("audit.calls", 0)

    def score(name, g, r, sequence, detail):
        extra, remote = {}, {}
        index = 0

        def test(probe, data, frame):
            nonlocal index
            d.require(frame is rows[8+index], "different challenge")
            i, index = index, index+1
            with motion.observe(probe, rows[7], frame, stats, previous=rows[7+i]):
                return challenge(probe, data, frame)

        active = name == "witness"
        with (observe(extra) if active else nullcontext()), \
                (distant.study(remote) if active else nullcontext()), \
                (patch.object(flank.Probe, "challenge", test) if active and audit else nullcontext()):
            result = reference("original", g, r, sequence, detail)
        d.require(result["status"] != "open" or result["protected"], "missing guard")
        if active:
            result["optical"] = extra
            result["distant"] = remote
        return result

    with patch.object(rc, "score", score):
        item = rc.window(geom, rays, rows, None, methods)
    a, b = (item["results"][n] for n in METHODS)
    if b["distant"].get("nominated"):
        d.require(a["status"] == b["distant"]["veto"] and b["status"] == "open",
                  "unexpected original partition")
    elif b["optical"].get("confirmed") and not b["distant"]:
        d.require(a["status"] == "ambiguous_border", "changed accepted or unrelated case")
    else:
        for key in ("status", "votes", "rejected", "min_votes", "wall", "floor"):
            d.require(a.get(key) == b.get(key), "policy leaked into "+key)
    d.require(stats.get("audit.calls", 0)-calls == (16 if audit and b["status"]=="open" else 0),
              "missing motion challenge")
    return item


def checked(stats):
    d.require(stats.get("audit.calls", 0) == stats.get("audit.complete", 0)
              and not any(v for k, v in stats.items() if k.startswith("audit.invalid.")
                          or k == "audit.errors" or k.endswith(".disagreement")), "motion audit error")


def run(proof, count, without_motion=False):
    d.require(1 <= count <= 80 and rc.native.connect(), "requirements")
    rc.current_trial(rc.data(proof))
    binding, geom, grid = rc.session(proof)
    d.require(rc.cadence.speed(geom) == 42 and geom.wire.epoch == 99 and
              binding["transport"] == "OSR3", "unexpected firmware")
    rc.burst_fast.connect()
    stamp = files()
    rays, tap, seen, events = rc.Rays(grid), rc.replay.Window(), set(), []
    d.require(calibration_only.prepare(rays), "rays unavailable")
    stats = Counter()
    with rc.osr3_live.live(geom, grid, reader="iocp", transport=binding["transport"],
                           on_frame=tap) as rx:
        tap.view = rx
        for index in range(count):
            tap.arm()
            end = time.perf_counter()+12.
            while not tap.ready.wait(.04) and not rx.closed and time.perf_counter() < end:
                rx.drain()
            d.require(not rx.closed and tap.ready.is_set(), "no 24-frame window")
            rows = tap.take()
            d.require(all(r["frame_id"] not in seen for r in rows), "overlap")
            seen.update(r["frame_id"] for r in rows)
            methods = METHODS[::-1] if index%2 else METHODS
            events.append(window(geom, rays, rows, methods, stats, not without_motion))
            del rows
            rx.drain()
            if (index+1) % 15 == 0:
                print("completed", index+1, flush=True)
    rc.current_trial(rc.data(proof))
    d.require(not rx.failure and len(seen) == count*24 and files() == stamp, "interrupted")
    checked(stats)
    summary = rc.summarize(events, METHODS)
    optics = Counter()
    for item in events:
        row = item["results"]["witness"]
        entry = row["optical"]
        if entry:
            optics[entry.get("abstain", "confirmed")] += 1
    print(summary, optics)
    d.save("cap_witness", dict(proof=proof, witness=binding["receive_proof"], source=stamp,
           summary=summary, events=events, optical=optics, motion=stats, motion_audit=not without_motion,
           resets=tap.breaks, numeric_only=True, qualifies_rate=False, metric=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof")
    p.add_argument("--count", type=int, default=20)
    p.add_argument("--without-motion", action="store_true", help="omit offline counters only")
    run(**vars(p.parse_args()))
