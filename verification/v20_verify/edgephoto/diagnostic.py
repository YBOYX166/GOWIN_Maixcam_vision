"""Run a single anonymous development stream. No truth or evaluator imported."""
from collections import Counter
import os
import sys
from pathlib import Path
from time import perf_counter

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"material_set"))
import material_predict as stream
import cv2
import numpy as np
from geometry_v11.v20 import edgephoto as ep

cv2.setNumThreads(1)
SEAL = "6495c31d150ed7c5f7d73fc1dac3a9038d131adcdfd67eb5e8069f0ddb819472"
GRID = "60dd49d818ddfdf10eae17a9a96d5b7bb77a9e6aa269fed5ede361ead89d847c"


def chart():
    return ep.Map.read(stream.io.fixture()[1].grid, GRID)


def run(limit):
    grid = chart()
    decisions, edges, elapsed = Counter(), Counter(), []
    for _, frames, cam, _ in stream.frames("material_ready", SEAL):
        anchor = ep.upright.acquire(frames, cam)
        start = perf_counter()
        result = ep.refine(frames, cam, anchor, grid=grid)
        elapsed.append(1000.*(perf_counter()-start))
        decisions[result["reason"]] += 1
        edges.update(result["detail"].get("veto", {}))
        print(anchor["reason"], result["reason"], result["detail"], flush=True)
        del frames
        if len(elapsed) == limit:
            break
    print("attempts", decisions, edges, "time ms", np.percentile(elapsed, [50, 90]))


if __name__ == "__main__":
    run(1 if "--one" in sys.argv else 12)
