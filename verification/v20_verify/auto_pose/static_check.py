"""Measure whether stationary releases are detectable from LIVE alone.

Independent 11-exposure examples are too short to certify the subsequent
payload delivery. Check request recognition only, with all negatives.
"""

from hashlib import sha256
import json, sys, time
from pathlib import Path
from zlib import crc32
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "multi_chain"))
import optical_source as op
from geometry_v11.v20.auto_pose import Selector, wire
from geometry_v11.v20 import auto_pose

INPUTS = {
    "material_mid": "2dcd4dabc9f78191a848255eb506a2115505d587f59158707428a37219545194",
    "material_ready": "6495c31d150ed7c5f7d73fc1dac3a9038d131adcdfd67eb5e8069f0ddb819472",
    "shift_walk": "73ab71443440643fe181b8a982e03205b951cb5247ac7fce28cd087685a10025",
}


def test(suite, seal):
    poses = []
    trials = (op.mobile if suite.startswith("shift_") else op.public).load(suite, seal)
    for i, images, camera, token in trials:
        app = Selector(camera)
        states = []
        elapsed = []
        for j, f in enumerate(images):
            checksum = crc32(op.pack_live(f))
            q = f["disp_q"].copy()
            co = f["conf"] & wire.CONF_LIVE
            preview = (f["left"] >> 4) * 17
            t = time.perf_counter()
            log = app.feed(j + 1, preview, q, co, checksum)
            elapsed.append(1000 * (time.perf_counter() - t))
            states.append(log.status)
        poses.append(dict(sequence=i, arm=app.requests, states=states, ms=elapsed))
    op.require(len(poses) == (4 if suite.startswith("shift_") else 12), "truncated")
    # The scene type is evaluated only after all independently generated requests.
    return dict(
        name=suite,
        input=seal,
        templates=len(poses) * 11,
        occupied=sum(i % 4 != 3 for i in range(len(poses))),
        positives=sum(i % 4 != 3 and len(s["arm"]) == 1 for i, s in enumerate(poses)),
        empty=len(poses) // 4,
        false=sum(i % 4 == 3 and len(s["arm"]) > 0 for i, s in enumerate(poses)),
        requests=[p["arm"] for p in poses],
        failures={
            p["sequence"]: p["states"]
            for p in poses
            if (p["sequence"] % 4 != 3) != (len(p["arm"]) == 1)
        },
        median_ms=round(float(np.median([p["ms"][1:] for p in poses])), 4),
        cold_ms=round(float(np.median([p["ms"][0] for p in poses])), 4),
    )


def main():
    cv2.setNumThreads(1)
    studies = [test(n, s) for n, s in INPUTS.items()]
    print(
        json.dumps(
            dict(
                synthetic=True,
                blind=False,
                physical=False,
                metric=False,
                studies=studies,
                code=sha256(Path(auto_pose.__file__).read_bytes()).hexdigest(),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
