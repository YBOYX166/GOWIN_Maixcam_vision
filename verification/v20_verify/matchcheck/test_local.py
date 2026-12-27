"""Tiny independent analytical profiles, no file input or generated image output."""
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software" / "host_pc"))
from geometry_v11.v20 import matchcheck as check
from geometry_v11.v20.matchcheck import np, wire


def pattern(name, x, y):
    if name == "flat":
        return x*0 + 90
    if name == "ramp":
        return 25 + x
    if name == "horizontal":
        return 100 + 60*np.sin(.9*y)
    if name == "periodic":
        return 115 + 55*np.sin(np.pi*x/2)
    if name == "clip":
        return 260. + 45.*np.sin(x)
    return 115. + 30.*np.sin(.8*x+.15*y)+28.*np.cos(.43*x-.55*y)+20.*np.sin(1.4*x+.3*y)


def sample(kind, q=784):
    """Aperture has 12.25 px physical disparity. Q6 is supplied, never searched."""
    rng = np.random.default_rng(350)
    y, x = np.mgrid[:48, :100]
    shots = []
    for i in range(8):
        f = np.zeros(x.shape, wire.DTYPE)
        f["disp_q"] = q
        f["conf"] = 130
        for right, key in enumerate(("left", "right")):
            val = pattern(kind, x+12.25*right, y)
            if kind != "clip" and right:
                val = .9*val + 5.
            f[key] = np.rint(val+rng.normal(0., .7, x.shape)).clip(0, 255)
        f.flags.writeable = False
        shots.append(f)
    return shots


def rate(kind, q):
    still = sample(kind, q)
    snap = check._assess(still)
    part = (slice(6, -6), slice(30, -6))
    live = snap.observe(still[0]["disp_q"], still[0]["conf"])
    assert live["bit7"][part].all()
    ans = live["screen"][part].mean()
    print(kind, q/64., "bit7 1.000 screen %.3f" % ans)
    return ans


def run():
    assert rate("print", 784) > .8
    assert rate("print", 784 + 4*64) < .05
    for mode in ("flat", "ramp", "horizontal", "clip"):
        assert rate(mode, 784) < .05
    # Identically phased periodic signals must be reported as a degeneracy.
    assert rate("periodic", 784+4*64) > .8
    shots = sample("print")
    try:
        check.freeze(shots)
        raise AssertionError("accepted non-native")
    except ValueError:
        pass
    mask = check._assess(shots)
    assert not mask.reference.flags.writeable and not mask.flags.flags.writeable
    before = mask.fingerprint()
    q = shots[0]["disp_q"]
    c = shots[0]["conf"]
    for bad in (c | 4, c.astype(np.int16), c[:-1]):
        try:
            mask.observe(q, bad)
            raise AssertionError("accepted wrong confidence")
        except ValueError:
            pass
    assert not mask.observe(q+25, c)["repeat"].any()
    assert not mask.observe(q, c | 16)["screen"].any()
    assert not mask.observe(q, c & 2)["bit7"].any()
    assert np.array_equal(mask.observe(q, c & 2)["screen"], mask.observe(q, c)["screen"])
    assert mask.fingerprint() == before
    width = np.full((48, 100), 12*64, np.uint16)
    width[:, 51:] += 3*64
    flags = check._support(width)
    assert flags[22, 48] & check.HIDDEN
    assert flags[22, 49] & check.MIXED
    assert flags[22, 46] & check.HALO
    for i, img in enumerate(shots[:4]):
        changed = img.copy()
        changed["disp_q"] += 3*64
        shots[i] = changed
    assert not check._anchor(shots).any()
    print("PASS. Periodic alias intentionally survives; no uniqueness claim.")


if __name__ == "__main__":
    run()
