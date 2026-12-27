"""Independent analytic checks. No optical records, source files or network."""
from itertools import permutations
from time import perf_counter
import ctypes
import json
import os

from analytic import CAM, np, make
from continuity import inspect, borders

elapsed = []


def verify(data, eyes, expected):
    start = perf_counter()
    out = inspect(data, CAM, eyes=eyes)
    elapsed.append((perf_counter()-start)*1000.)
    assert out["status"] == expected, out
    assert out["additional_veto"] == (expected != "compatible")
    assert not out["identity_verified"] and not out["accuracy_verified"]
    assert out["requires_external_witness"] and out["diagnostic_only"]
    assert len(json.dumps(out, allow_nan=False)) < 1500
    return out


def shifted(data, eyes, ids):
    return (dict(data, views=[data["views"][i] for i in ids],
                 seeds=[data["seeds"][i] for i in ids]),
            [eyes[i] for i in ids])


def exercise(title, expected, reorder=False, **opts):
    data, eyes = make(**opts)
    out = verify(data, eyes, expected)
    if reorder:
        for ids in permutations(range(3)):
            check = verify(*shifted(data, eyes, ids), expected)
            assert check["reason"] == out["reason"]
    print(title, out["status"], out["reason"],
          out.get("dual_witness", {}), out.get("pivot_witness", {}))


def independent():
    a, x = make()
    b, y = make(widths=(1., .97, 1.03))
    # Change only the check images, keeping the independent guesses fixed.
    verify(a, y, "conflict")
    verify(b, x, "compatible")
    # Identical manufactured copies present the same optical observations.
    c, z = make()
    assert all(np.array_equal(i, j) for v, w in zip(x, z) for i, j in zip(v, w))
    assert verify(a, x, "compatible") == verify(c, z, "compatible")
    verify(dict(a, accepted=False), x, "unresolved")
    # Reject both a duplicate list and a conflicting forged second source.
    for forged in (a["seeds"], b["seeds"]):
        status = verify(dict(a, detail=dict(seeds=forged)), x, "unresolved")
        assert status["reason"] == "ambiguous_seed_source"
    missing = dict(a)
    missing["detail"] = dict(seeds=missing.pop("seeds"))
    verify(missing, x, "unresolved")
    verify(a, [x[0], x[0], x[2]], "unresolved")
    verify(a, None, "unresolved")
    # Numerical Jacobian and no input arrays in the report.
    pose = borders.Pose.read(a["seeds"][0]["model"], CAM)
    obs = borders.lines_at(pose, CAM, x[0])
    _, jac, _ = borders.system(pose, CAM, obs)
    for v in np.eye(9):
        p = borders.system(pose.modify(1.e-5*v), CAM, obs)[0]
        q = borders.system(pose.modify(-1.e-5*v), CAM, obs)[0]
        np.testing.assert_allclose((p-q)/2.e-5, jac@v, atol=1.e-6)


def main():
    independent()
    exercise("clean", "compatible", True)
    exercise("periodic", "unresolved", True, kind="repeat")
    exercise("plain", "unresolved", kind="plain")
    exercise("different_art", "unresolved", changed="different")
    exercise("almost_grazing", "unresolved", angles=(2., 32., 59.))
    exercise("short+2%", "compatible", scale=1.02)
    exercise("short+3%", "unresolved", scale=1.03)
    exercise("short+5%", "conflict", True, scale=1.05)
    exercise("short+8%", "conflict", scale=1.08)
    exercise("short+12%", "conflict", scale=1.12)
    exercise("height+12%", "conflict", height_scale=1.12)
    exercise("uniform+25%", "conflict", uniform=1.25)
    exercise("pivot+5mm", "unresolved", drift=5.)
    exercise("3m", "compatible", depth_mm=3000.)
    exercise("3m_short+5%", "compatible", depth_mm=3000., scale=1.05)
    exercise("3m_short+8%", "unresolved", depth_mm=3000., scale=1.08)
    print("PASS calls", len(elapsed), "P50/P90/ms", np.round(np.percentile(elapsed, [50, 90]), 2))
    if os.name == "nt":
        data = (ctypes.c_ulonglong*9)()
        data[0] = ctypes.sizeof(data)
        assert ctypes.windll.kernel32.K32GetProcessMemoryInfo(
            ctypes.c_void_p(-1), data, ctypes.sizeof(data))
        assert max(data[1], data[8]) < 250*1024**2
        print("peak working+commit MiB", round(data[1]/1024**2, 2), round(data[8]/1024**2, 2))


if __name__ == "__main__":
    main()
