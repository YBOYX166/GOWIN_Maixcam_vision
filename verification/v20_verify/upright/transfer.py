"""Strictly eight VGA development frames. Never feed these to the 8+3 HD solver."""

import sys
from pathlib import Path
from argparse import ArgumentParser
from time import perf_counter
import json
from hashlib import sha256
from collections import Counter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "real_rim"))
import memory_guard as guard

if __name__ == "__main__":
    guard.restrict()
from predict_pillar import (
    first,
    d,
    require,
    observations,
    native,
    measure,
    rr,
    initial,
    optional,
    source as previous,
)
from geometry_v11.v20.upright.unfold import Upright
from geometry_v11.panels import need
import numpy as np
import cv2

ARMS = ("refine", "independent", "localized", "candidate")


def version():
    record = {"dependencies": previous()}
    for f in (Path(__file__), d.CORE / "v20/upright/unfold.py"):
        record[f.name] = sha256(f.read_bytes()).hexdigest()
    return sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


class Localized:
    # The previous solver only supplies a rough convex ROI. Keep constant
    # projection error across near/far groups, no dimensions or depth prior.
    def __init__(self, view, mode):
        self.__dict__.update(view.__dict__)
        boundary = np.asarray(mode["left"])
        hull = cv2.convexHull(boundary.astype(np.float32))[:, 0, :]
        footprint = np.zeros((480, 640), "u1")
        cv2.fillConvexPoly(footprint, np.rint(hull * 32).astype("i"), 1, shift=5)
        self.footprint = cv2.dilate(footprint, np.ones((9, 9), "u1"))

    def foreground(self):
        x, y = self.uv.T
        use = (self.footprint[y, x] > 0) & (
            self.code - self.rays @ self.ground.disparity > max(0.38, 5.0 * self.ground.residual)
        )
        need(use.sum() > 80, "no_raised_region")
        return self.rays[use] * (self.fb / self.code[use, None])


def estimate(frames, cam, base):
    obs = dict(refine=base, candidate=base)
    try:
        view = rr.VGA(frames, dict(cam))
    except measure.NUMERIC as e:
        return dict(obs, independent=rr.refused(e), localized=rr.refused(e))
    for branch in ("independent", "localized"):
        try:
            if branch == "localized":
                need("dims" in base, "no_anchor")
                q = Localized(view, base)
            else:
                q = view
            p = Upright(q).start()
            obs[branch] = view.verify(frames, p)
        except measure.NUMERIC as e:
            obs[branch] = rr.refused(e)
    obs["candidate"], _ = optional(view, frames, base, obs["localized"])
    return obs


def replay(name):
    require(
        not sys.flags.no_user_site
        and sys.dont_write_bytecode
        and first.ungraded()
        and d.np.__version__ == "2.0.2",
        "prediction_only",
    )
    require(native.connect() and d.cv2.getNumThreads() == 1, "binding")
    directory = first.output(name)
    require(not directory.exists(), "new_folder")
    baseline = initial()["rows"]
    start = version()
    result = {}
    speed = []
    for k, frames, c in observations.samples():
        guard.free()
        require(
            first.ungraded()
            and k == d.digest(frames)
            and len(frames) == 8
            and k not in result
            and k in baseline,
            "unmodified_dev",
        )
        t = perf_counter()
        result[k] = estimate(frames, c, baseline[k]["refine"])
        speed.append((perf_counter() - t) * 1000)
        del frames
        guard.peak()
    require(first.ungraded() and len(result) == 27 and version() == start, "unaltered")
    directory.mkdir(parents=True, exist_ok=False)
    for key in ARMS:
        print(key, dict(Counter(q[key].get("reason", "returned") for q in result.values())))
    stamp = first.write(
        directory / "prediction.json",
        dict(
            methods=ARMS,
            rows=result,
            version=start,
            accuracy_verified=False,
            development_only=True,
            speed_ms=d.summary(speed),
        ),
    )
    print("SEALED", name, stamp)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("name")
    replay(**vars(parser.parse_args()))
