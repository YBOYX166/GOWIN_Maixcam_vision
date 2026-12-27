"""Alternate geometric solvers on the exact same automatically requested views.

The selection process sees only LIVE. This process consumes only the 8+3
payloads at the sealed indices. Never open the generator or use a pose name.
"""

from argparse import ArgumentParser
from pathlib import Path
from types import MappingProxyType
from time import perf_counter
from zlib import crc32
import sys, cv2
from ledger import mr, np, output, path, save, versions, unchanged, ensure, pulses, HERE
from geometry_v11.v20.turn_witness import Track
from ledger import signals
from geometry_v11.v20 import trackproof as tp, wire, extent, upright, hd, constrained

SOLVERS = {
    "pivot": ("upright", "upright"),
    "free": ("upright", "translation"),
    "bounded_pivot": ("extent", "upright"),
    "bounded_free": ("extent", "extent"),
}


def prepare(scan, meta):
    events = scan["session"]["events"]
    witness = Track(meta["cam"])
    counts = []
    spans = [(e["first"], e["last"]) for e in events]
    turn_evidence = None
    timings = []
    selected = {}
    shots = [[] for _ in events]
    for k, e in enumerate(events):
        if e["incomplete"] or not e["stationary"]:
            continue
        for j in range(11):
            seq = e["first"] + j
            ensure(seq not in selected, "duplicated_request")
            selected[seq] = k, j
    # Consume and attest every slot. Do not retain all 605 images or expose
    # any raw bytes for the witnesses. The views may straddle two RTL jobs.
    eyes = set()
    count = 0
    for i, f, c, key in mr.frames(scan["suite"], scan["source"], shard=scan.get("shard")):
        ensure(i == count + meta.get("first_index", 0) and c == meta["cam"], "discontinuity")
        count += 1
        seq = i + 1
        args = signals(f)
        begin = perf_counter()
        status = witness.feed(seq, *args)
        timings.append((perf_counter() - begin) * 1e3)
        counts.append((status["chain"], status["tracks"], status["stereo_links"], status["reason"]))
        if len(spans) == 3 and seq == spans[-1][1]:
            # No later visibility can repair a cut in the requested interval.
            turn_evidence = witness.report(spans)
        if seq not in selected:
            continue
        k, j = selected[seq]
        ensure(len(shots[k]) == j and crc32(f) == meta["native_crc"][count - 1], "slot_order")
        if j < 8:
            for eye in ("raw_left", "raw_right"):
                sig = crc32(np.ascontiguousarray(f[eye]))
                ensure(sig not in eyes, "duplicate_eye")
                eyes.add(sig)
            proof = np.frombuffer(f.tobytes(), wire.DTYPE).reshape(f.shape)
        else:
            co = f["conf"] & wire.CONF_LIVE
            proof = MappingProxyType(
                dict(
                    disp_q=np.frombuffer(f["disp_q"].tobytes(), np.uint16).reshape(f.shape),
                    conf=np.frombuffer(co.tobytes(), np.uint8).reshape(f.shape),
                )
            )
        shots[k].append(proof)
    ensure(
        count == meta["frame_count"]
        and all(len(a) in (0, 11) for a in shots)
        and sum(map(len, shots)) == len(selected),
        "not_all_samples",
    )
    continuity = dict(
        trace=counts,
        result=turn_evidence,
        intervals=spans,
        elapsed_ms=np.percentile(timings, [50, 95, 100]),
    )
    return tuple(map(tuple, shots)), continuity


def compute(shots, c):
    seeds = {}
    for key, method in [("upright", upright), ("extent", extent)]:
        seeds[key] = []
        for pose in shots:
            t = perf_counter()
            ac = (
                method.acquire(pose, c)
                if pose
                else dict(model=None, reason="invalid_sampling_interval")
            )
            seeds[key].append(dict(ac, ms=1000 * (perf_counter() - t)))
    results = {}
    for name, (init, mode) in SOLVERS.items():
        batch = seeds[init]
        t = perf_counter()
        if len(shots) != 3 or any(s["model"] is None for s in batch):
            joint = tp._refusal("missing_independent_seeds")
        else:
            joint = tp._collect(mode, c, batch, shots)
        joint.pop("seeds", None)
        results[name] = dict(joint, initial=init, compute_ms=1000 * (perf_counter() - t))
    return dict(single=seeds, joint=results)


def shared(shots, cam):
    if len(shots) != 3 or not all(len(x) == 11 for x in shots):
        return dict(skipped="incomplete_stops")
    t = perf_counter()
    visits = [constrained.prepare(s[:8], cam) for s in shots]
    plan = constrained.freeze(visits, confirmed=True, same_support=True)
    done = perf_counter()
    tails = [[(a["disp_q"], a["conf"]) for a in s[8:]] for s in shots]
    evidence = constrained.review(plan, tails, independent=True)
    return dict(
        frozen=plan.payload.decode("utf8"),
        review=hd._plain(evidence),
        fit_ms=1000 * (done - t),
        review_ms=1000 * (perf_counter() - done),
    )


def run(label, seal, trial):
    cv2.setNumThreads(1)
    scan, meta = pulses(path(output(label), "scan.json"), seal)
    files = versions(Path(__file__), HERE / "judge.py", HERE / "alt.py")
    scenes, evidence = prepare(scan, meta)
    frozen = shared(scenes, meta["cam"])
    results = compute(scenes, meta["cam"])
    unchanged(files)
    doc = dict(
        scan=label,
        scan_sha=seal,
        source=meta["source"],
        versions=files,
        synthetic=True,
        physical=False,
        blind=False,
        metric_authorized=False,
        same_pivot_is_test_hypothesis=True,
        identity_verified=False,
        counts=[len(a) for a in scenes],
        methods={k: list(v) for k, v in SOLVERS.items()},
        result=hd._plain(results),
        constrained=frozen,
        temporal=hd._plain(evidence),
    )
    dest = output(trial, create=True)
    sig = save(dest, "geometry.json", doc)
    for k, r in results["single"].items():
        print(k, [(s["reason"], round(s["ms"])) for s in r])
    for k, v in results["joint"].items():
        print(k, v["reason"], v["eligibility_reason"], round(v["compute_ms"]))
    print("FIT", trial, sig)


if __name__ == "__main__":
    ap = ArgumentParser()
    for name in ("label", "seal", "trial"):
        ap.add_argument(name)
    run(**vars(ap.parse_args()))
