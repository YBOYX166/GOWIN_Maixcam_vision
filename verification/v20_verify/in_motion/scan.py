"""Stream every 20-bit LIVE sample in order. No labels, file cuts or stop times."""

import cv2
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter
from ledger import mr, np, versions, unchanged, save, output, basis, signals, ensure
from geometry_v11.v20.auto_pose.timeline import Timeline


def index(suite, source, name, shard=None):
    cv2.setNumThreads(1)
    meta = mr.info(suite, source, shard=shard)
    selector = Timeline(meta["cam"])
    files = versions(Path(__file__))
    trace = []
    elapsed = []
    for i, im, c, h in mr.frames(suite, source, shard=shard):
        j = len(trace)
        ensure(i == j + meta["first_index"] and c == meta["cam"], "noncausal_order")
        y, q, co = signals(im)
        t = perf_counter()
        state = selector.feed(i + 1, y, q, co, meta["live_crc"][j])
        elapsed.append((perf_counter() - t) * 1.0e3)
        trace.append(state)
    ensure(len(trace) == meta["frame_count"], "truncated")
    unchanged(files)
    doc = dict(
        suite=suite,
        source=source,
        basis=basis(meta),
        shard=shard,
        timeline=trace,
        session=selector.snapshot(),
        metric_authorized=False,
        versions=files,
        ms_median_p95_peak=np.percentile(elapsed, [50, 95, 100]).tolist(),
    )
    stamp = save(output(name, create=True), "scan.json", doc)
    print(doc["session"], doc["ms_median_p95_peak"])
    print("SCAN", name, stamp)


if __name__ == "__main__":
    ap = ArgumentParser()
    for k in ("suite", "source", "name"):
        ap.add_argument(k)
    ap.add_argument("--shard", type=int)
    index(**vars(ap.parse_args()))
