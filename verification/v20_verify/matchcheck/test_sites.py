"""Sparse vs dense equality on a synthetic D96 matrix. No physical input."""
from time import perf_counter

from test_local import check, np
from geometry_v11.v20.matchcheck import footprint, sites


def run():
    rng = np.random.default_rng(352)
    h, w = check.HD
    ref = check._seal(rng.integers(1, 6144, (h,w), dtype=np.uint16))
    region = check._seal(rng.random((h,w), dtype=np.float32) > .3)
    snap = footprint.Footprint(ref, region)
    y, x = np.divmod(rng.choice(h*w, 4608, replace=False), w)
    probe = sites.bind(snap, y, x)
    for bad in [([-1], [0]), ([0], [w]), ([1, 1], [2, 2]), (y, x+.2)]:
        try:
            sites.bind(snap, *bad)
            raise AssertionError("invalid address")
        except ValueError:
            pass
    elapsed = []
    for k in range(12):
        q = (ref + rng.integers(-40,41,(h,w), dtype=np.int16)).astype(np.uint16)
        c = rng.integers(0,256,(h,w), dtype=np.uint8) & 0x92
        q.flags.writeable = c.flags.writeable = False
        start = perf_counter()
        selected = probe.inspect(q,c)
        elapsed.append((perf_counter()-start)*1000)
        full = snap.inspect(q,c)
        assert np.array_equal(selected, full[y,x]) and 0 < selected.sum() < len(y)
    bad = c.copy()
    bad[y[0], x[0]] |= 4
    try:
        probe.inspect(q,bad)
        raise AssertionError("unchecked flags")
    except ValueError:
        pass
    print("PASS 12 synthetic LIVE frames, 4608 unique sites each")
    print("sparse ms", np.round(elapsed, 3), "median", np.median(elapsed))


if __name__ == "__main__":
    run()
