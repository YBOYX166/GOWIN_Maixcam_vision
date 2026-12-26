"""One dark camera must revoke the current pose and prevent an 8-frame seed.

Uses synthetic geometry and real E99 packet validation. No camera, UDP port,
browser, or file containing samples. Raw alarms and Q6 must survive refusal.
"""
import time
from unittest.mock import patch
import zlib

import exercise_chain as chain
from dev_roll import require, np
from geometry_v10.signal_panel import check_signal
from geometry_v11 import measure
from geometry_v11.studio import cadence, tracking
from geometry_v11.v19 import acquire, fast_track


def boundaries():
    for a in (0, 1, 15, 22, 32, 33, 52, 128, 255):
        for b in (0, 1, 15, 22, 32, 33, 52, 128, 255):
            u, v = np.full((480,640), a, "u1"), np.full((480,640), b, "u1")
            dark, dim, _, l, r = check_signal(u, v)
            require(dark == (max(a,b)<33), "historical preview semantics")
            meta = dict(dark=dark, dim=dim, luma=[l, r], loc_ok=True, loc_error=False, dt=0.)
            expected = (1 if a < 33 else 0) | (2 if b < 33 else 0)
            require(cadence.weak_eye(l, r) == expected, "camera mask")
            require(cadence.binocular(meta) == (not expected), "two-eye boundary")
            try:
                tracking.allowed(meta)
            except ValueError as ex:
                require(str(ex) == "poor_signal" and expected, "wrong refusal")
            else:
                require(not expected, "one-eye observation released")
    for x in (float("inf"), float("nan"), -1., 256.):
        require(cadence.weak_eye(x, 99) == 1 and cadence.weak_eye(99, x) == 2, "invalid sample")
    return 81


def check_frame(engine, e, number, expected):
    target = time.perf_counter()+4.
    with e.ready:
        while not e.fault and (not e.output or e.output[1]["frame_id"] != number):
            require(time.perf_counter() < target, "no new measurement decision")
            e.ready.wait(.02)
        require(not e.fault, e.fault)
        _, f, m = e.output
    require(m["weak_eye"] == expected, "frame mask")
    require(m["frame"]["crc"] == zlib.crc32(f["raw"]) and
            m["sectors"] == f["certificate"]["sectors"], "changed wire values")
    require(m["frame"]["id"] == number, "frame alias")
    if expected:
        require(not m["tracking"]["stable"] and m["tracking"]["reason"] == "poor_signal"
                and m["solid"] == dict(state="unavailable", reason="poor_signal")
                and not m["surface"]["available"] and m["surface"]["elapsed_ms"] >= 0.
                and m["surface"]["reason"] == "poor_signal" and not m.get("optical"),
                "stale geometry on a dark eye")
        require(e.auto.live is None and e.auto.geometry is None, "lock not released")
        require(bool(m["dark"]) == (expected == 3), "source bit lost")
    else:
        require(m["tracking"].get("reason") != "poor_signal" and
                m["solid"].get("reason") != "poor_signal", "clear observation blocked")
    return f


def run(split_surface=False):
    count = boundaries()
    scene = chain.rays.Scene()
    engine = chain.Fixture(scene, "OSR2")
    original = engine.left
    weak = np.full((480,640), 3., dtype="f")
    masks = (0, 1, 2, 3, 0, 2, 1, 0)
    generated = []
    for i, mask in enumerate(masks, 1):
        engine.left = (weak if mask & 1 else original[0], weak if mask & 2 else original[1], original[2])
        generated.append(engine.make(i, "place"))
    checked = []
    with patch.object(measure, "planes", wraps=measure.planes) as planes:
        with chain.Stream(engine.view, engine.geom, automatic=True, chart=True, diagnostics=True,
                          registration_grid=engine.grid, refinement="refine",
                          split_surface=split_surface) as e:
            # The split pipeline has an alternate native unpacker. Count
            # completed copies on either path AND reject any attempt at
            # unpacking a weak exposure, even if the fast path returns None.
            attempts = []
            if e.unpack is not None:
                unpack = e.unpack
                def observed(f):
                    attempts.append(f["frame_id"])
                    return unpack(f)
                e.unpack = observed
            for number, (mask, source) in enumerate(zip(masks, generated, strict=True), 1):
                n, fast, calls = planes.call_count, e.rates.totals["planar_copy"], len(attempts)
                engine.send(source)
                checked.append(check_frame(engine, e, number, mask))
                successful = e.rates.totals["planar_copy"]-fast
                require((planes.call_count-n, successful) in
                        (((1, 0), (0, 1)) if not mask else ((0, 0),)), "unexpected geometry copies")
                require(attempts[calls:] == ([number] if not mask and e.unpack else []),
                        "unexpected native unpack request")
            require(not e.fault and e.rates.totals["weak_eye_1"] == 2 and
                    e.rates.totals["weak_eye_2"] == 2 and e.rates.totals["weak_eye_3"] == 1,
                    "unreported low light")
    if split_surface:
        c = e.side.report()["counts"]
        require(c["frames"] == 8 and c["poor_signal"] == 5 and
                c["submitted"] == c["completed"] <= 3, "dark surface queued")
    for check in (lambda: cadence.frames8(checked, engine.geom),
                  lambda: acquire.verified(engine.geom, checked)):
        try:
            check()
        except ValueError as ex:
            require(str(ex) == "poor_signal", str(ex))
        else:
            raise ValueError("mixed-light seed accepted")
    kernels = fast_track.connect()
    if kernels is not None:
        for frame, mask in zip(checked, masks, strict=True):
            native = kernels.scan(frame, measure.planes(frame))
            require(native is not None and cadence.weak_eye(*native.signal[-2:]) == mask, "native eye order")
    print("PASS", count, "light pairs, 8 certified synthetic exposures, 5 refusals,",
          "3 clear passes, 2 burst vetoes, native", kernels is not None, "split",split_surface)


if __name__ == "__main__":
    run()
    run(True)
