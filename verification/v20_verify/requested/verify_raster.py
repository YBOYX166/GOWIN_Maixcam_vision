"""Compare LIVE validation and a complete analytic turn, without network access."""
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "turn_witness"))
from laboratory import H, W, create, decoded, np, wire
from geometry_v11.v20 import turn_witness as tw


def reference(y, q, flags, low4):
    """Previous NumPy rules, applied to a known native raster."""
    if low4:
        tw.need(y.max() <= 15, "not_packed_luma")
        y = y * 17
    else:
        tw.need(np.array_equal(y >> 4, y & 15), "not_live_luma")
    tw.need(not np.any(flags & (255 ^ wire.CONF_LIVE)), "not_live_flags")
    tw.need(not np.any((q >= 6144) & (q != 65535)), "illegal_disparity")
    return y


def check(condition, why):
    if not condition:
        raise AssertionError(why)


def planes():
    valid = np.arange(256).reshape(16, 16)
    expanded = np.tile(valid, (45, 80)).astype("u1")
    legal = (expanded >> 4) * 17
    flags = expanded & wire.CONF_LIVE
    q = (np.arange(H * W, dtype="u2").reshape(H, W) % 6144)
    q[0, 0], q[-1, -1] = 0, 65535
    tests = 0

    def attempt(y, d, f, low4=False, why=None):
        nonlocal tests
        for fn in (reference, tw._decode):
            try:
                actual = fn(y, d, f, low4)
            except tw.Lost as exc:
                check(str(exc) == why, (why, exc))
            else:
                check(why is None, why)
                if low4:
                    check(np.array_equal(actual, y * 17), "wrong_expansion")
                else:
                    check(actual is y, "unnecessary_copy")
        tests += 1

    attempt(legal, q, flags)
    attempt(legal[:, ::-1], q[::-1], flags[::-1])
    attempt(legal >> 4, q, flags, True)
    attempt(expanded, q, flags, True, "not_packed_luma")
    for d in (6143, 6144, 6145, 65534, 65535):
        q[-1, -1] = d
        attempt(legal, q, flags, why="illegal_disparity" if 6144 <= d < 65535 else None)
    for bit in range(8):
        flags[-1, -1] = 1 << bit
        attempt(legal, q, flags, why=None if wire.CONF_LIVE & (1 << bit) else "not_live_flags")
    flags[-1, -1] = wire.CONF_LIVE
    for code in (0, 1, 15, 16, 17, 31, 136, 241, 254, 255):
        legal[-1, -1] = code
        attempt(legal, q, flags, why=None if code % 17 == 0 else "not_live_luma")
    flags[0, 1], q[2, 2] = 255, 6144
    attempt(expanded, q, flags, why="not_live_luma")
    attempt(legal, q, flags, why="not_live_flags")
    print("identical raster decisions", tests)


def motion():
    rig, path, spans = create(811, dwell=12)
    watches = [tw.Track(rig.cam) for _ in range(2)]
    readers = (reference, tw._decode)
    elapsed = [[], []]
    for i, key in enumerate(path):
        frame = decoded(i, rig.frame(**key))
        statuses = []
        for j in (i & 1, 1 - (i & 1)):
            # Alternate the first reader. Only a serial, in-process fixture
            # uses the old decoder. No worker or other service is started.
            with patch.object(tw, "_decode", readers[j]):
                t = perf_counter()
                state = watches[j].observe(frame)
                elapsed[j].append((perf_counter() - t) * 1000)
            statuses.append(state)
        check(statuses[0] == statuses[1] and not statuses[0]["terminal"], i)
    verdicts = [w.report(spans) for w in watches]
    check(verdicts[0] == verdicts[1] and verdicts[0]["compatible"], "turn_differs")
    print("identical statuses and history", len(path), verdicts[0]["trace_sha256"])
    print("observe ms, P50/P95/P99", np.percentile(elapsed, (50, 95, 99), axis=1).T.round(3))
    import psutil
    mem = psutil.Process().memory_info()
    print("working set MiB", round(getattr(mem, "peak_wset", mem.rss) / 1048576, 1))


if __name__ == "__main__":
    planes()
    if sys.argv[1:] == ["--motion"]:
        motion()
