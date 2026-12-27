"""Same item, three upright poses. No images, device or saved measurements."""
import json
import dev_roll as d
from dev_roll import np, require
from geometry_v11 import measure
from geometry_v11.joint import lines
from geometry_v11.quality import repeat_projection as audit
from geometry_v11.studio import repeated

CAM = dict(fx=615., fy=610., cx=319., cy=241., d_cx=1.1, baseline_mm=30.)
DIMS = [300., 150., 180.]


def pose(yaw=0., *, length=300., swapped=False, x=0., z=950.):
    a = np.deg2rad(yaw)
    R = np.array([[0., -1., 0.], [np.cos(a), 0., np.sin(a)], [-np.sin(a), 0., np.cos(a)]])
    basis = np.array([180., length, 150.])[:, None] * R
    if swapped:
        basis = basis[[0, 2, 1]]
    return [x, 20., z]+(lines.COEFFICIENTS-.5)@basis


def report(n, corners, active=True):
    def identity(t):
        return dict(id=t, tick=str(t*642512), generation=2, epoch=99,
                    capture_class=42, cal=7, crc=t+23)
    frames = [identity(i+160*n) for i in range(8)]
    dims = sorted(lines.basis(corners)[1][1:], reverse=True)+[180.]
    box = dict(measure.geometry(dims, corners, CAM), method="facets", fresh=False)
    return dict(origin="inspection", live=False, mode="measure", outcome="solid",
                rx_generation=1, evidence=dict(solver="v19_refine" if active else "old",
                route="review", used_reference=False, visibility="checked"),
                capture_class=42, frames=frames, frame=frames[-1], box=box, cam=CAM)


def exercise(items, active=True):
    state = None
    for i, corners in enumerate(items, 1):
        request = report(i, corners, active)
        state, receipt = repeated.Series.add(state, "start" if i==1 else state.token,
                                             request, 1, float(i))
        require("corners" not in json.dumps(receipt, allow_nan=False), "geometry exported")
        if i<3:
            require("summary" not in receipt and bool(state.visits[-1].corners)==active, "premature")
            request["box"]["corners"][0][0] += 54.
    require(state is None and not receipt["accuracy_verified"], "session not cleared")
    return receipt["summary"]


def test():
    angles = [pose(-32.), pose(0.), pose(24., swapped=True)]
    a = exercise(angles)
    require(a["ok"] and a["projection"]["compatible"] and
            max(a["projection"]["movement_px"])<1.e-8, "axis order changed")
    b = exercise([angles[0], pose(length=321.), angles[2]])
    require(b["ok"] and np.allclose(b["median_mm"], DIMS) and
            not b["projection"]["compatible"] and b["projection"]["visit"] == 2 and
            b["projection"]["reason"] == "large_shift", "conflict not disclosed")
    require("projection" not in exercise(angles, False), "legacy changed")
    require("projection" not in exercise([pose()]*3), "no pose diversity")
    require("projection" not in exercise([angles[0], pose(length=361.), angles[2]]),
            "bad span should still reject")
    for invalid in (pose(x=-800.), pose()*np.nan):
        report_ = audit.check([invalid, *angles[1:]], DIMS, CAM)
        require(report_["reason"]=="invalid_projection" and report_["visit"]==1 and
                report_["movement_px"][0] is None, "nonfinite/clip")
    print("PASS preserved angles, median and receipts, flagged conflicting, clipped and invalid corners")


if __name__ == "__main__":
    test()
