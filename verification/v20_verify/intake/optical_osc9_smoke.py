"""One in-memory optical smoke control, independent of the registered capture path."""
from pathlib import Path
import json
import sys

import solve_osc9 as cli

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geometry"))
import hd_scene


def data():
    # Uniform rectified focal length and zero d_cx, as required by the E99 projector.
    cam = dict(hd_scene.camera("vga"), fy=623., d_cx=0.)
    clean = {k:cam[k] for k in cli.measure.PARAMS}
    cases = [hd_scene.Scene(1000, 0., "empty", "empty", 21010)]
    cases.extend(hd_scene.Scene(1000, y, "print", "regular", 21011+i)
                 for i, y in enumerate((15.,40.,65.)))
    return tuple(tuple(hd_scene.frames(s, cam)) for s in cases), clean


if __name__ == "__main__":
    cli.cv2.setRNGSeed(0)
    result = cli.geometry.solve(*data())
    print(json.dumps(dict(synthetic=True, hardware=False, real_packets=False,
                          mixed_station=False, result=result), allow_nan=False))
