"""Paired wall-time probe of the recovery kernel only. No speed target.

Same damaged bytes for each method, order alternates, all outputs compared
with the entire original buffer. Generation, erasure and checks are outside
the timer. This does not measure GIL stalls, ingress or frame rate.
"""
import json
from pathlib import Path
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fixture import np, w
from geometry_v11.v20.live_repair import COLUMNS, ROWS, _recover, _spans


SEED = 811
ZERO = bytes(w.PAYLOAD)


def original(data, blocks, holes):
    """Former invocation per missing packet, with the original uint8 view."""
    images = np.frombuffer(data, np.uint8).reshape(ROWS, COLUMNS, w.PAYLOAD)
    for index in holes:
        row, group = divmod(index, COLUMNS)
        check = np.frombuffer(blocks[group], np.uint8)
        images[row, group] = check ^ np.bitwise_xor.reduce(images[:, group], axis=0)


def sample(rng):
    source = rng.bytes(w.LIVE*w.PAYLOAD)
    images = np.frombuffer(source, np.uint8).reshape(ROWS, COLUMNS, w.PAYLOAD)
    blocks = {i: row.tobytes() for i, row in enumerate(np.bitwise_xor.reduce(images, axis=0))}
    return source, blocks


def erase(data, holes):
    view = memoryview(data)
    for index in holes:
        offset = index*w.PAYLOAD
        view[offset:offset+w.PAYLOAD] = ZERO


def cases(rng):
    # Eight placements per width. Reverse the order on alternate rounds
    # so each width sees the two implementations first equally often.
    for turn in range(8):
        for n in rng.permutation(COLUMNS)+1:
            n = int(n)
            first = int(rng.integers(w.LIVE-n+1))
            kind = "1..5" if n <= 5 else "6..15" if n <= 15 else "16..25" if n <= 25 else "26..30"
            yield turn, kind, tuple(range(first, first+n))
        scattered = tuple(sorted(int(rng.integers(ROWS))*COLUMNS + col
                                 for col in range(0, COLUMNS, 2)))
        yield turn, "15_separate", scattered


def compare():
    rng = np.random.default_rng(SEED)
    source, blocks = sample(rng)
    data = bytearray(source)
    methods = (original, _recover)
    results = {}

    def measure(fn, holes):
        erase(data, holes)
        start = perf_counter_ns()
        fn(data, blocks, holes)
        duration = perf_counter_ns()-start
        if data != source:
            raise ValueError((fn.__name__, "payload_mismatch", holes))
        return duration

    for fn in methods:
        measure(fn, tuple(range(15, 45)))
    for turn, kind, holes in cases(rng):
        pair = [0, 0]
        for i in (turn % 2, 1-turn % 2):
            pair[i] = measure(methods[i], holes)
        runs = len(list(_spans(index % COLUMNS for index in holes)))
        results.setdefault(kind, []).append((*pair, len(holes), runs))
    groups = {}
    for kind, rows in sorted(results.items()):
        times = np.array(rows)
        metrics = np.percentile(times[:, :2] / 1000., [50, 95, 100], axis=0)
        groups[kind] = dict(pairs=len(rows), byte_equal=True,
                            old_reductions=int(times[:, 2].sum()),
                            new_reductions=int(times[:, 3].sum()),
                            old_us_p50_p95_max=metrics[:, 0].round(3).tolist(),
                            new_us_p50_p95_max=metrics[:, 1].round(3).tolist())
    return dict(seed=SEED, recovery_only=True, ingress=False, groups=groups)


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
