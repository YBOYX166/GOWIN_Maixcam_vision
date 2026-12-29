"""Read-only starting advice from the current verified live cube.

Called on demand by the local viewer. Never registers a stop, extends the
series lifetime, reads a still report or touches the camera/raw payload.
"""
import math
import time

from ...panels import need
from ...quality.replicate import Measurement
from ...studio.tracking import allowed
from . import suggest


def current(stream):
    started = time.perf_counter()
    meta, payload = stream.head(timeout=0.)
    del payload
    need(meta and meta.get("origin") == "hardware" and meta.get("live") is True
         and meta.get("capture_class") == 42 and meta.get("accuracy_verified") is False
         and meta.get("confidence_layout") == "axes_r4_q6_v11"
         and len(meta["luma"]) == 2 and 0. <= meta["age_ms"] < 200., "missing_live")
    allowed(meta)
    t, solid = meta["frame"], meta.get("solid") or {}
    need(t["epoch"] == 99 and solid.get("state") == "live"
         and meta["tracking"].get("volume") is True
         and solid["frame"] == t["id"] and solid["crc"] == t["crc"]
         and solid["support"] >= 2 and not solid.get("pose") and not solid.get("facet"),
         "no_live_cube")
    box, cam = solid["box"], meta["cam"]
    need(box["fresh"] is True and box["hidden_inferred"] is True and "facet" not in box
         and all(type(k) is int and 0 <= k <= 0xffffffff for k in
                 (t["id"], t["crc"], t["generation"], t["cal"], solid["initial"], meta["rx_generation"]))
         and meta["key"] == f'{t["id"]:08x}-{int(t["tick"]):016x}-{t["crc"]:08x}',
         "stale_live_cube")
    shape = Measurement.read(box, cam)
    cue = suggest(box["corners"], cam, shape)
    need(cue is not None, "no_starting_angle")
    age = meta["age_ms"]+1000.*(time.perf_counter()-started)
    need(math.isfinite(age) and age < 200., "expired_advice")
    # Browser must match the same tracked seed, camera and current pose.
    # Send neither a frame payload nor a reusable measurement/session token.
    return dict(phase="position", setup=cue, total=0, frame=t, initial=solid["initial"],
                age_ms=age, rx_generation=meta["rx_generation"], capture_class=42,
                diagnostic_only=True, metric_authorized=False, accuracy_verified=False,
                anchor=dict(dims=box["dims"], corners=box["corners"]))
