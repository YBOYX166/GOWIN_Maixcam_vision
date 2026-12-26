"""Account for certified acquisitions skipped by a host under load, without voting."""
from concurrent.futures import Future
from dataclasses import replace
import time

from dev_roll import np, cv2, require
from geometry_v11.optics import native
from geometry_v11.v19 import acquire
from geometry_v11.v19.session import Receipt
from test_flank import make_controller, offer, keep


def delivery(skip):
    # Hold back one completed worker result. A scheduler can poll this future
    # before or after draining the receiver, with no refresh of the worker clock.
    driver, ctrl, p, scene = make_controller()
    try:
        offer(driver, ctrl, p, scene)
        held = ctrl.job
        ctrl.job = Future()

        def send(k, raw=None, **kw):
            snap = driver.emit(p[k] if raw is None else raw, k, **kw)
            driver.ring[-1]["certificate"].update(global_alert=0, sectors=(0,)*5)
            return snap

        require(ctrl.update(*send(8))["state"] == "discovering", "expired")
        ctrl.job = held
        n = 9+skip
        for k in range(9,n):
            send(k)
        ring, meta, data = send(n)
        prev = ctrl.recent[-1]
        key = Receipt(prev.session, n, n*driver.ticks, ring[-1]["crc32"],
                      acquire.eye_keys(ring[-1]))
        now = time.perf_counter()
        tail = list(ring)[-skip-2:]
        for i, f in enumerate(tail):
            f["seconds"] = now-(len(tail)-1-i)*.0238

        def eligible(extent=tail, receipt=key):
            return ctrl._received_between(extent, prev, receipt, skip+1, now)

        require(len(eligible()) == skip, "coalescing not confirmed")
        faults = [
            {"generation": 2}, {"crc32": 0}, {"flags": 0}, {"frame_id": 99},
            {"seconds": now+.1}, {"seconds": now-.5}, {"calib_id": 17},
            {"raw_left": np.zeros((480,640),dtype="u1")}, {"raw": p[11][:-1]}]
        for bad in faults:
            row = tail[:]
            row[1] = dict(row[1], **bad)
            require(not eligible(row), ("accepted bad input", list(bad)))
        for field, value in (("skew_lines",1.02), ("line_l",1275), ("tick",0),
                             ("loc_ok",False), ("loc_error",True),
                             ("global_alert",1), ("sectors",(0,0,0,0,1))):
            row = tail[:]
            row[1] = dict(row[1],certificate=dict(row[1]["certificate"], **{field:value}))
            require(not eligible(row), ("bad certificate",field))
        require(not eligible(tail[1:]), "unobserved ID")
        for eye in range(2):
            rep = list(key.eyes)
            rep[eye] = acquire.eye_keys(tail[1])[eye]
            require(not eligible(receipt=replace(key,eyes=tuple(rep))), "eye replay")
        # Real raw payload changes, with a fresh matching CRC and both eyes.
        for value in (5, 223):
            blob = bytearray(p[9])
            blob[1::7] = bytes([value])*307200
            bad = type(driver)(scene.cam, 42)
            changed = bad.emit(bytes(blob), 9)[0][-1]
            changed["seconds"] = tail[1]["seconds"]
            changed["certificate"].update(global_alert=0, sectors=(0,)*5)
            require(not eligible([tail[0],changed,*tail[2:]]), "eye or light change")
        # Keep arrival timing representative when fault injection is slow.
        delta = time.perf_counter()-now
        for f in tail:
            f["seconds"] += delta
        result = ctrl.update(ring, meta, data)
        require(result["state"] == "checking" and ctrl.stats["facets_verified_skips"] == skip
                and ctrl.stats["accepted_exposures"] == 10
                and not ctrl.stats["published"] and not ctrl.stats["facet_frames"],
                ("no borrowed evidence", result.get("state"), ctrl.stats))
        keep(ctrl.update(*send(n+1)), driver.ring[-1])
        require(ctrl.stats["facet_frames"] == 1 and not ctrl.stats["published"], "count")
        replay = ctrl.update(*send(n+2, p[9]))
        require(replay["state"] == "unavailable" and "facet" not in replay
                and replay["reason"] == "repeated_exposure", "skipped frame replay")
    finally:
        ctrl.close()


if __name__ == "__main__":
    require(native.connect(), "native")
    cv2.setNumThreads(1)
    for count in (1,2,3):
        delivery(count)
        print("PASS verified skips", count, "missing/detached/replayed inputs, two new votes")
