"""Paired wall time on all sealed 720p development stills, no labels or LIVE.

Compare every array before solving, then require identical canonical plan
bytes. Do not retime a selected subset or infer camera/display FPS.
"""
from dataclasses import fields, is_dataclass
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"constrained"))
import predict as ref
from predict import np, require
from geometry_v11.v20 import still_fast as fast


def check(a, b):
    require(type(a) is type(b), "type_changed")
    if isinstance(a, np.ndarray):
        require(a.dtype == b.dtype and a.shape == b.shape and
                a.tobytes() == b.tobytes(),
                "array_changed")
    elif is_dataclass(a):
        for field in fields(a):
            check(getattr(a, field.name), getattr(b, field.name))
    elif isinstance(a, (tuple, list)):
        for u, v in zip(a, b, strict=True):
            check(u, v)
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), "schema_changed")
        for key in a:
            check(a[key], b[key])
    else:
        require(a == b, "scalar_changed")


def report(series):
    times = np.asarray(series)
    return dict(n=len(times), faster=int((times[:, 1] < times[:, 0]).sum()),
                median_ms=np.round(np.median(times, axis=0), 2).tolist(),
                total_ms=np.round(times.sum(0), 2).tolist(),
                saved_pct=round(100*(1-times[:, 1].sum()/times[:, 0].sum()), 2))


def main():
    import cv2
    cv2.setNumThreads(1)
    ref.isolated()
    modules = ref.work, fast
    hashes = sha256()
    controls, visits, fits = [], [], []
    hits = misses = last_bytes = 0
    versions = ref.sources()
    own = ref.digest(Path(__file__))
    for suite in ref.SUITES:
        group = [[], []]
        tags = []
        for j, frames, cam, tag in ref.inputs(suite):
            require(ref.psutil.virtual_memory().available > 3*1024**3, "memory_busy")
            require(j == len(tags) and tag not in tags, "invalid_slot")
            tags.append(tag)
            prepared, times = [None, None], np.zeros(2)
            for i in ((1, 0) if (j+j//4) % 2 else (0, 1)):
                before = perf_counter()
                prepared[i] = modules[i].prepare(frames[:8], cam)
                times[i] = (perf_counter()-before)*1000.
            del frames
            check(*prepared)
            if j % 4 == 3:
                require(not group[0] and not group[1], "missed_fit")
                controls.append(times)
                del prepared
                continue
            visits.append(times)
            for bucket, entry in zip(group, prepared, strict=True):
                bucket.append(entry)
            del bucket, entry, prepared
            if j % 4 == 2:
                plan, elapsed, stats = [None, None], np.zeros(2), {}
                for i in ((1, 0) if len(fits) % 2 else (0, 1)):
                    kw = dict(stats=stats) if i else {}
                    before = perf_counter()
                    plan[i] = modules[i].freeze(group[i], confirmed=True, same_support=True, **kw)
                    elapsed[i] = (perf_counter()-before)*1000.
                require(plan[0].payload == plan[1].payload and plan[0].digest == plan[1].digest,
                        "changed_plan_or_veto")
                hashes.update(bytes.fromhex(plan[0].digest))
                hits += stats["hits"]
                misses += stats["misses"]
                last_bytes = max(last_bytes, stats["retained_at_return"])
                group = [[], []]
                fits.append(elapsed)
                print("pair", len(fits), "joint_ms", elapsed.round(2).tolist(),
                      "peak_MiB", ref.peak(), flush=True)
        require(len(tags) == (4 if suite == "shift_walk" else 12), "incomplete_suite")
    ref.isolated()
    require(len(visits) == 21 and len(controls) == len(fits) == 7, "incomplete")
    require(versions == ref.sources() and own == ref.digest(Path(__file__)), "source_changed")
    print("preparation", report(visits))
    print("empty", report(controls))
    print("joint", report(fits))
    print("3+joint", report(np.asarray(visits).reshape(7, 3, 2).sum(1)+fits))
    print("hits, misses, largest cache at end", hits, misses, last_bytes)
    print("PASS", hashes.hexdigest(), ref.peak())


if __name__ == "__main__":
    main()
