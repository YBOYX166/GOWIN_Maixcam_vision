"""Prediction-only diagnostic. No file output, images or scoring imports."""
from collections import Counter
import ctypes
import os
import sys
from time import perf_counter

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

sys.path.insert(0, "verification/v20_verify/material_set")
import material_predict as ms
import cv2
import numpy as np
from geometry_v11.v20 import facet

cv2.setNumThreads(1)
SEAL = "6495c31d150ed7c5f7d73fc1dac3a9038d131adcdfd67eb5e8069f0ddb819472"


def run():
    time = []
    outcome = {"native": Counter(), "polish": Counter()}
    attempts, causes, kinds = Counter(), Counter(), Counter()
    for _, frames, cam, _ in ms.frames("material_ready", SEAL):
        start = perf_counter()
        results = facet.evaluate(frames, cam)
        time.append((perf_counter()-start)*1000.)
        for k, r in results.items():
            assert (r["model"] is not None) == (r["reason"] == "ok")
            outcome[k][r["reason"]] += 1
        info = results["native"]["detail"]
        attempts.update({k: info.get(k, 0) for k in
                         ("planes", "hinges", "directed", "candidates", "supported", "directed_selected")})
        causes.update(info.get("proposal_refusals", {}))
        if "method" in info:
            kinds[info["method"]] += 1
        del frames, results
    print("groups", len(time), "aggregate", dict(attempts), "starts", dict(kinds))
    print("trial vetoes", dict(causes))
    print("decisions", {k: dict(v) for k, v in outcome.items()})
    print("both arms ms P50/P90/max", np.percentile(time, [50, 90, 100]).round(2))
    if os.name == "nt":
        data = (ctypes.c_ulonglong*9)()
        data[0] = ctypes.sizeof(data)
        assert ctypes.windll.kernel32.K32GetProcessMemoryInfo(
            ctypes.c_void_p(-1), data, ctypes.sizeof(data))
        print("peak working+commit MiB", round(data[1]/1024**2, 2), round(data[8]/1024**2, 2))


if __name__ == "__main__":
    run()
