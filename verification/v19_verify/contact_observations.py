"""Independent checks for projected ground contact, on two distinct sources.

Development uses fixed E97 stereo bursts + leave-one-out empty references.
Live uses a signed 42 Hz source and paired eyes from ONE RAM-only burst.
Neither path can publish a dimension or certify a model.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys
import time

import dev_roll as d
import precision_benchmark as development
import reference_cover_study as cover
import sole_contact_study as sole
from geometry_v11 import measure
from geometry_v11.optics import native
from geometry_v11.v19 import acquire


def sources(*extra):
    directory = Path(__file__).parent
    checks = [cover, cover.registration, sole, sole.base, sole.cb, sole.optical]
    pinned = d.version(Path(__file__).resolve(), *(Path(m.__file__).resolve() for m in checks),
                       *(directory.resolve() / name for name in extra))
    binary = development.source()
    d.require(all(k not in pinned or pinned[k] == v for k, v in binary.items()),
              "source changed while loading")
    return pinned | binary


def references():
    # Only the development reader knows which digests represent empty floors.
    archive = development.studio_archive
    bank = {}
    for name in (archive.EARLY, archive.SESSION):
        for _, frames, cam in archive.bursts(archive.session(name), "empty_ref"):
            key = d.digest(frames)
            d.require(key not in bank, "duplicate reference")
            bank[key] = cover.make_reference(frames, cam)
            d.require(d.digest(frames) == key, "reference modified")
    d.require(len(bank) == 6, "incomplete reference bank")
    return bank


def clean(value):
    if isinstance(value, dict):
        d.require(not set(value).intersection(("dims", "volume", "box", "corners",
                  "pixels", "poses", "paths", "raw", "filename")), "unexpected geometry")
        for item in value.values():
            clean(item)
    elif isinstance(value, (list, tuple)):
        d.require(len(value) <= 96, "unexpected array")
        for item in value:
            clean(item)
    else:
        d.require(value is None or isinstance(value, (str, int, float, bool, d.np.generic)),
                  "diagnostic scalars only")


def evaluate(frames, cam, refs):
    d.require(set(cam) == {"fx", "fy", "cx", "cy", "d_cx", "baseline_mm"}
              and len(frames) == 8 and all(not f.flags.writeable for f in frames), "capture")
    try:
        seed = acquire.cold(frames, dict(cam), trace={}, uprights=False)
    except measure.NUMERIC as exc:
        return dict(reason=str(exc)[:72], seed_rejected=True)
    trace = {}
    report = cover.predict(seed, frames, cam, refs, trace)
    if "reason" not in report:
        d.require(report["diagnostic_only"] and len(report["contact_offset_mm"]) == 2,
                  "non-diagnostic return")
    result = dict(**report, registration=trace.get("registration"), halves=trace.get("halves"),
                  elapsed_ms=trace.get("elapsed_ms"))
    clean(result)
    return result


def corridor():
    before = sources()
    bank = references()
    rows = {}
    for key, frames, cam in development.samples():
        d.require(key == d.digest(frames) and key not in rows, "input identity")
        refs = [ref for digest, ref in bank.items() if digest != key]
        rows[key] = evaluate(frames, cam, refs)
        d.require(key == d.digest(frames), "capture modified")
    d.require(len(rows) == 27 and bank.keys() <= rows.keys(), "incomplete development roll")
    d.require(all("reason" in rows[k] for k in bank), "unexpected empty observation")
    d.require(before == sources() and "grade" not in sys.modules and "joint_score" not in sys.modules,
              "mixed sources")
    print("cover", dict(Counter(r.get("reason", "interval") for r in rows.values())))
    d.save("contact_cover", dict(type="contact_cover", development_only=True, blind=False,
           board=False, metric=False, source=before, references=sorted(bank), rows=rows))


def live(proof, count):
    from selection import current_trial, data
    from prove_live import session
    from light_repeat import Tap
    import cross_seam_study
    from geometry_v11 import burst
    from geometry_v11.quality import scoped_motion
    from geometry_v11.v19 import flank
    from geometry_v11.quality.scoped_motion import Rays
    from geometry_v11.studio import cadence
    from geometry_v11.v19 import osr3_live
    d.require(1 <= count <= 32, "count")
    current_trial(data(proof))
    binding, geom, grid = session(proof)
    d.require(cadence.speed(geom) == 42 and geom.wire.epoch == 99
              and binding["transport"] in ("OSR2", "OSR3"), "profile")
    extra = ("cross_seam_study.py", "light_repeat.py", "prove_live.py", "selection.py")
    before = sources(*extra)
    tap, seen, results = Tap(), set(), []
    cam, rays = measure.camera(geom), Rays(grid)
    with osr3_live.live(geom, grid, reader="iocp", transport=binding["transport"],
                        on_frame=tap) as rx:
        tap.view = rx
        for _ in range(count):
            until = time.perf_counter() + 10.
            tap.arm()
            while not tap.ready.wait(.04) and not rx.closed and time.perf_counter() < until:
                rx.drain()
            d.require(tap.ready.is_set() and not rx.closed, "no camera")
            rows = tap.take()
            ids = {f["frame_id"] for f in rows}
            d.require(len(ids) == 8 and seen.isdisjoint(ids), "reused readings")
            seen.update(ids)
            raw, _ = acquire.verified(geom, rows)
            try:
                # Evaluate contact even if the native face finder declines.
                # No candidate from one branch supplies evidence to another.
                motion = burst.check([(f["raw_left"].copy(), f["raw_right"].copy()) for f in raw])
                zones = scoped_motion.inspect(raw, rays) if motion > 1. else None
                ev = native.Evidence(raw) if zones is None else zones.evidence(raw)
                wall = flank.dominant(ev, cam)
            except measure.NUMERIC as exc:
                result = dict(reason=str(exc)[:72], seed_rejected=True)
            else:
                seam = cross_seam_study.contacts(ev, cam, raw, wall, zones=zones)
                result = dict(seam=seam["methods"]["cross_seam"], axes=seam["audit"])
                try:
                    _, box, _ = flank.solve(ev, cam, raw, zones=zones)
                except measure.NUMERIC as exc:
                    result.update(reason=str(exc)[:72], seed_rejected=True)
                else:
                    observation = sole.open_one(ev, raw, cam, box, zones=zones)
                    result.update(status=observation["methods"]["sole"], audit=observation["audit"])
                    del box, observation
                del wall, ev, zones
            clean(result)
            results.append(dict(first=rows[0]["frame_id"], last=rows[-1]["frame_id"], **result))
            del rows, raw
            rx.drain()
    current_trial(data(proof))
    d.require(len(seen) == count*8 and before == sources(*extra), "changed sources")
    print("sole", dict(Counter(item.get("reason") or item["status"] for item in results)))
    print("seam", dict(Counter(item.get("seam") or item["reason"] for item in results)))
    d.save("contact_sole", dict(type="contact_sole", proof=proof, receiver=binding["receive_proof"],
           source=before, closed=False, metric=False, qualifies_rate=False, numeric_only=True,
           events=results, resets=tap.breaks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--corridor", action="store_true")
    mode.add_argument("--live", metavar="PROOF")
    parser.add_argument("--count", type=int, default=8)
    args = parser.parse_args()
    d.require(native.connect(), "missing verified optics")
    if args.corridor:
        corridor()
    else:
        live(args.live, args.count)
