"""Serialized comparison on the verified development roll. Never load grades.

No camera, location, filename, per-view payload or box size is printed.
The result hash covers the full public documents except the elapsed times.
"""

from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

VERIFY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(VERIFY / "real_rim"), str(VERIFY / "registration")]


def summarize(rows, np):
    for label, subset in (
        ("all", rows),
        ("solid", [r for r in rows if r[0]]),
        ("refusal", [r for r in rows if not r[0]]),
    ):
        if not subset:
            continue
        times = np.array([r[1:] for r in subset])
        report = dict(
            n=len(subset),
            faster=int((times[:, 1] < times[:, 0]).sum()),
            p50_ms=np.round(np.median(times, axis=0), 2).tolist(),
            p95_ms=np.round(np.percentile(times, 95, axis=0), 2).tolist(),
            total_ms=np.round(times.sum(axis=0), 2).tolist(),
        )
        print(label, report, flush=True)


def run():
    import memory_guard as budget

    budget.restrict()
    from observations import d, tr, samples, native, ungraded
    from geometry_v11 import dashboard
    from geometry_v11.v19 import precision_action
    from geometry_v11.v20.reentry import stationary

    d.cv2.setNumThreads(1)
    d.require(ungraded() and native.connect(), "independent_fit_required")
    plan, _, camera = tr.setup()
    runs = (precision_action.reconstruct, stationary.reconstruct)
    rows = []
    seal = sha256()
    for i, (key, frames, cam) in enumerate(samples()):
        budget.free()
        d.require(
            camera == cam
            and d.digest(frames) == key
            and all(plan.check(f.tobytes()) == 0 for f in frames),
            "unverified_inputs",
        )
        data, times = [None, None], [None, None]
        for j in (i % 2, 1 - i % 2):
            budget.free()
            t = perf_counter()
            model, state = runs[j](frames, cam)
            times[j] = 1000.0 * (perf_counter() - t)
            state.pop("elapsed_ms")
            data[j] = dashboard.encode((model, state))
            d.require(camera == cam and d.digest(frames) == key and ungraded(), "mutation")
        if data[0] != data[1]:
            import json

            (x, a), (y, b) = map(json.loads, data)
            fields = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
            raise AssertionError(("unequal_result", i + 1, x == y, fields))
        rows.append((model is not None, *times))
        seal.update(bytes.fromhex(key))
        seal.update(len(data[0]).to_bytes(8, "big"))
        seal.update(data[0])
        if len(rows) % 6 == 0:
            print("identical", len(rows), budget.peak(), flush=True)
        del frames, data
    d.require(len(rows) == 27 and ungraded(), "incomplete")
    summarize(rows, d.np)
    print("identical", len(rows), "sha256", seal.hexdigest(), budget.peak())


if __name__ == "__main__":
    run()
