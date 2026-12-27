"""E97 static poses, only measured pixels, previous solution and calibration."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "optical_core"))
from vga_predict import d, sha, baseline, require, measure, native, hd, sources as controls
from geometry_v11.v20.resection import ends
from geometry_v11.v20 import airspace


def sources():
    files = (Path(__file__), Path(ends.__file__), Path(airspace.__file__))
    return {**controls(), **{f.relative_to(d.ROOT).as_posix(): sha(f) for f in files}}


def run():
    frozen = sources()
    anchors, camera = baseline.control()
    rows = {}
    for key, frames, cal in d.samples():
        require(cal == camera and key in anchors, "changed camera or pixels")
        base = anchors[key]
        note = {}
        changed = base
        reason = base.get("reason", "no_model")
        if "dims" in base:
            cam = hd.camera(dict(cal, width=640, height=480))
            try:
                candidate = ends.switch(cam, native.Evidence(frames), frames, base, note)
                changed = measure.geometry(
                    candidate["dims"], candidate["corners"], cam, candidate["xyz"]
                )
                reason = "changed"
            except measure.NUMERIC as exc:
                reason = str(exc)[:80]
        rows[key] = dict(primary=base, resection=changed, reason=reason, gates=note.get("kept", []))
    require(len(rows) == 27 and frozen == sources(), "drift")
    d.save(
        "v20_resection",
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
