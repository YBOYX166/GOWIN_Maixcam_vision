"""VGA development-only comparison. No dimensions, filenames or attitude labels."""

from pathlib import Path
import sys
from time import perf_counter
import zlib

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "optical_core"))
import vga_predict as v
from vga_predict import d, sha, require, baseline, burst, support, native, hd, measure
from geometry_v11.v20 import roof, airspace


def sources():
    files = [Path(__file__), Path(roof.__file__), Path(airspace.__file__)]
    return {**v.sources(), **{f.relative_to(d.ROOT).as_posix(): sha(f) for f in files}}


def solve(frames, calibration, prior, log):
    cam = hd.camera(dict(calibration, width=640, height=480))
    raw = [(f["raw_left"].copy(), f["raw_right"].copy()) for f in frames]
    for eye in (0, 1):
        require(len({zlib.crc32(pair[eye]) for pair in raw}) == 8, "repeated_eye")
    motion = burst.check(raw)
    require(0 <= motion <= 1.0, "moved_surface")
    ev = native.Evidence(frames)
    c, _ = support.fit(ev, cam, motion)
    proposal = roof.fit(c, ev, frames, log)
    log["clearance"] = airspace.verify(cam, proposal, ev)
    log.update(visibility="checked", reason="ok", accuracy_verified=False, used_reference=False)
    airspace.credible(proposal, log, prior if "dims" in prior else None)
    return measure.geometry(proposal["dims"], proposal["corners"], cam, proposal["xyz"])


def run():
    frozen = sources()
    anchors, camera = baseline.control()
    rows = {}
    for key, frames, calibration in d.samples():
        require(key in anchors and calibration == camera, "different_setup")
        prior = anchors[key]
        log = {}
        start = perf_counter()
        try:
            b = solve(frames, calibration, prior, log)
        except measure.NUMERIC as err:
            b = dict(reason=str(err)[:80])
        rows[key] = dict(
            primary=prior,
            surface=b,
            preferred=b if "dims" in b else prior,
            rescue=prior if "dims" in prior else b,
            audit=dict(
                reason=b.get("reason", "ok"),
                rejected=log.get("rejected", []),
                patches=log.get("patch_count", 0),
                ms=round(1000 * (perf_counter() - start), 2),
            ),
        )
    require(len(rows) == 27 and frozen == sources(), "changed_or_incomplete")
    d.save(
        "v20_surface",
        dict(
            scope="e97_dev",
            sources=frozen,
            base=baseline.SOURCE,
            rows=rows,
            blind=False,
            board=False,
            accuracy_verified=False,
        ),
    )


if __name__ == "__main__":
    run()
