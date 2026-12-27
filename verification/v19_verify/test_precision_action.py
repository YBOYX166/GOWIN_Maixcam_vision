"""Exercise the 42-Hz measure request through the real station adapter (no I/O)."""
import json
from types import SimpleNamespace
from unittest.mock import patch
import zlib

import dev_roll as d
from precision_scenes import Scene, CAM, frames
from udp_contest_v9 import DTYPE
from geometry_v11 import dashboard
from geometry_v11.studio import exposure_trigger, high_exposure, repeated


def burst():
    # Simulated timestamps and optical fixture, never a sensor receipt.
    for index, array in enumerate(frames(Scene(1000, "print", 32, "regular", 790033)), 101):
        payload = array.tobytes()
        certificate = dict(tick=index*642512, skew_lines=.05, line_l=1305, line_r=1306,
                           loc_ok=True, loc_error=False, found=False, max_q=0, sectors=[],
                           global_alert=0, commit_ms=1., excluded=0, invalid=0, alert_ms=1., location_ms=2.)
        yield dict(frame_id=index, seconds=index/42., width=640, height=480,
                   cfg_epoch=99, calib_id=8, generation=7, flags=0, certificate=certificate,
                   raw=payload, crc32=zlib.crc32(payload), **{k:array[k] for k in array.dtype.names})


def run():
    def verify(f):
        d.require(f["cfg_epoch"] == 99 and f["calib_id"] == 8 and
                  f["crc32"] == zlib.crc32(f["raw"]), "profile")
    geom = SimpleNamespace(wire=SimpleNamespace(epoch=99), capture_class=42, cam=CAM, identity=verify)
    stream = SimpleNamespace(geom=geom, auto=SimpleNamespace(refinement="refine", temporal_guard=True))
    desk = exposure_trigger.Trigger(stream)
    batch = list(burst())
    try:
        def report():
            r, previous, ref = desk._evaluate("measure", 5, batch, "analytic")
            d.require(ref is previous is None, "new reference")
            return json.loads(dashboard.encode(r))
        r = report()
        d.require(r["outcome"] == "solid" and r["evidence"]["solver"] == "v19_refine"
                  and not r["live"] and not r["accuracy_verified"], "no result or false claim")
        d.require(r["frame"] == r["frames"][-1] and r["frame"]["id"] == 108 and
                  len(r["frames"]) == 8 and r["capture_class"] == 42, "wrong provenance")
        visit = repeated.Visit.from_report(r, 5)
        d.require(d.np.allclose(visit.shape.spans, [315.,137.,166.], rtol=.05), "analytic box")
        print("PASS typed static report, JSON, repeat visit",r["evidence"]["solution"], visit.shape.spans)
        for key in ("raw_left", "raw_right"):
            original = batch[-1]
            a = d.np.frombuffer(original["raw"], dtype=DTYPE).copy()
            a[key] = batch[0][key].ravel()
            raw = a.tobytes()
            batch[-1] = dict(original, raw=raw, crc32=zlib.crc32(raw), **{key:batch[0][key]})
            blocked = report()
            d.require(blocked["box"] is blocked["face"] is None and blocked["outcome"] == "rejected"
                      and blocked["evidence"]["combined"] == "repeated_eye",
                      "duplicate eye accepted")
            batch[-1] = original
        print("PASS frozen left/right refuse cuboid despite changing disparity")
        with patch.object(high_exposure, "reconstruct", return_value="control") as fallback:
            for owner, refs in ((stream, [object()]), (SimpleNamespace(), []),
                                (SimpleNamespace(auto=SimpleNamespace(refinement="refine",
                                                                      temporal_guard=False)), [])):
                d.require(high_exposure.estimate(owner, None, CAM, refs) == "control", "wrong solver")
            d.require(fallback.call_count == 3, "legacy dispatch")
        print("PASS reference and legacy dispatch unchanged")
    finally:
        desk.close()


def local_axes():
    from test_auto_v19 import Scene as Loft, sample
    from geometry_v11.v19 import precision_action
    for source,scene in (("walls_only", Loft(750.,154.,244.,142.)),
                         ("roof_and_wall", Loft(520.,184.,270.,118.,yaw=0.))):
        render = scene.render()
        values = [d.np.frombuffer(sample(render,k),DTYPE).reshape(480,640) for k in range(8)]
        model,proof = precision_action.reconstruct(values,scene.cam)
        d.require(proof["source"] == source and proof["floor_observed"] is False and
                  "contact" not in proof and proof["visibility"] == "checked",
                  "inferred support must not serve as a reference")
        d.require(not model["accuracy_verified"] and
                  d.np.allclose(model["dims"],scene.dims,rtol=.04), "lost alternative")
        print("PASS",source,"without using an inferred floor",model["dims"])
    bad = [d.np.frombuffer(sample(render,k,"no_depth"),DTYPE).reshape(480,640) for k in range(8)]
    d.require(precision_action.reconstruct(bad,scene.cam)[0] is None, "invented depth")


if __name__ == "__main__":
    run()
    local_axes()
