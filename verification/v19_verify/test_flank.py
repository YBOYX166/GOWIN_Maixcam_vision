"""Low-angle open-face previews with independent stereo rays and negative controls.

No hardware, camera captures or saved images. Only the rendering fixture
knows the intended dimensions. The observer must never receive them.
"""

from dataclasses import replace
import time
from unittest.mock import patch

from dev_roll import np, cv2, require
from geometry_v11 import field_corner, measure
from geometry_v11.optics import native
from geometry_v11.joint import lines
from geometry_v11.v19 import acquire, discover_planes, flank
from geometry_v11.v19.track_session import Automatic
from test_auto_v19 import Scene, Receiver, sample, grid
from udp_contest_v9 import DTYPE

PUBLIC = {
    "frame",
    "left",
    "right",
    "corners",
    "measured",
    "lines",
    "uncertainty_mm",
    "accuracy_verified",
    "method",
}


class LowView(Scene):
    def __init__(
        self,
        z=600.0,
        h=167.0,
        length=283.0,
        width=93.0,
        yaw=30.0,
        down=3.0,
        roll=0.0,
        offset=0.0,
        raised=0.64,
        mirror=False,
    ):
        super().__init__(z=z, h=h, length=length, width=width, yaw=yaw)
        alpha, r, a = np.deg2rad([down, roll, yaw])
        n = np.array([np.sin(r) * np.cos(alpha), -np.cos(r) * np.cos(alpha), -np.sin(alpha)])
        chart = field_corner.Chart((n, h * raised), self.cam)
        edge = -np.cos(a) * chart.u + np.sin(a) * chart.t
        other = np.sin(a) * chart.u + np.cos(a) * chart.t
        self.axes = np.stack([h * n, length * edge, width * other])
        self.center = z * chart.t + (-chart.h + 0.5 * h) * n + (z * offset / chart.F) * chart.u
        self.pixel = self.center[2] / chart.F
        if mirror:
            self.axes[:, 0] *= -1.0
            self.center[0] *= -1.0
        self.truth = np.array([length, width, h])


def generate(scene, fault=None):
    raw = scene.render()
    out = []
    for k in range(8):
        f = sample(raw, k)
        p = np.frombuffer(f, DTYPE).reshape(480, 640)
        if fault is not None:
            p = p.copy()
            fault(p, k)
            p.flags.writeable = False
        out.append(p)
    return out


def denied(fn, *args):
    try:
        fn(*args)
    except measure.NUMERIC as e:
        return str(e)
    raise AssertionError("unexpected acceptance")


def geometry_tests():
    cases = 0
    for yaw, roll, offset in ((22.0, 4.0, -55.0), (30.0, 4.0, 0.0), (38.0, -3.0, -55.0), (48.0, 4.0, 65.0)):
        for mirror in (False, True):
            scene = LowView(yaw=yaw, roll=roll, offset=offset, mirror=mirror)
            frames = generate(scene)
            ev = native.Evidence(frames)
            trace = {}
            chart, box, engine = flank.solve(ev, scene.cam, frames, trace=trace)
            require(not trace["floor_observed"] and trace["side_cells"] >= 10, "unseen side")
            points = np.array(box["corners"])
            a, d = lines.basis(points)
            error = abs(np.r_[np.sort(d[1:])[::-1], d[0]] / scene.truth - 1.0)
            require(max(error) < 0.04, "unbounded nominal fit")
            # Numerical finite difference in each rectified camera independent
            # of the analytic Jacobian used in the real-time view.
            sensitivity = []
            for j, u in enumerate((2, 4), 1):
                target = points[[u, u + 1]]
                q = lines.projection(target, scene.cam)
                dp = lines.projection(target + 1e-4 * a[j], scene.cam)
                sensitivity.append(1e-4 / np.linalg.norm(dp - q, axis=-1).min())
            require(
                np.allclose(sensitivity, flank.sensitivity(points[:6], scene.cam), rtol=1e-5),
                "conditioning",
            )
            cases += 1
    print("PASS physical projections", cases)


def defenses():
    scene = LowView(yaw=30.0, roll=4.0, offset=0.0)
    raw = scene.render()
    for fault in ("flat", "right", "no_depth", "no_confidence"):
        frames = [np.frombuffer(sample(raw, i, fault), DTYPE).reshape(480, 640) for i in range(8)]
        reason = denied(lambda: flank.solve(native.Evidence(frames), scene.cam, frames))
        print("blocked", fault, reason)
    # A fixed printed patch throughout a burst still has two surfaces.
    # A patch arriving halfway through the burst changes the subject.
    from geometry_v11.quality.scoped_motion import Rays

    mask = [
        np.frombuffer(sample(raw, i, "occlusion" if i >= 4 else None), DTYPE).reshape(480, 640)
        for i in range(8)
    ]
    slot = []
    reason = denied(
        lambda: acquire.cold(
            mask, scene.cam, rays=Rays(grid()), uprights=True, temporal_guard=True, facet_slot=slot
        )
    )
    require(not slot, "motion leak")
    print("blocked moving patch", reason)

    # A false side printed on a single plane is not another depth surface.
    def single(p, k):
        y, x = np.nonzero(p["conf"])
        p["disp_q"][y, x] = np.rint((29.0 + 0.025 * (x - 320)) * 64.0).astype("u2")

    frames = generate(scene, single)
    denied(flank.solve, native.Evidence(frames), scene.cam, frames)

    def shift(p, k):
        if k < 4:
            p["disp_q"][p["conf"] != 0] += 90

    frames = generate(scene, shift)
    denied(flank.solve, native.Evidence(frames), scene.cam, frames)
    cropped = LowView(yaw=30.0, roll=4.0, offset=237.0)
    raw = generate(cropped)
    denied(flank.solve, native.Evidence(raw), cropped.cam, raw)
    print("PASS printed plane, half-window conflict and clipped box")


def coverage():
    from geometry_v11.quality.scoped_motion import Rays
    from geometry_v11.v19.tracked_motion import HALO

    rays = Rays(grid(16 * 43, 16 * 57))
    coverage = flank.TapCoverage(rays)
    empty = np.zeros((2, 480, 640), "u1")
    require(not coverage.isolated(empty), "empty evidence")
    for eye in (0, 1):
        for x in (0, 1, 15, 35, 38, 39, 40, 42, 43, 44, 50, 52, 53, 54, 55, 56, 57, 58, 306, 629, 639):
            masks = empty.copy()
            masks[eye, 240, x] = 1
            projected = rays.project(cv2.dilate(masks[eye], HALO), eye)
            require(coverage.isolated(masks) == (not projected.any()), "tap margin")
        masks[:, 2:470, 1:28] = 1
        require(not coverage.isolated(masks), "large unprojected change")
    print("PASS independent raw aperture and all four rectification taps")


def make_controller():
    scene = LowView(yaw=30.0, roll=4.0, offset=0.0)
    driver = Receiver(scene.cam, 42)
    ctrl = Automatic(driver.geom, grid(), refinement="refine", temporal_guard=True, open_faces=True)
    raw = scene.render()
    payloads = [sample(raw, i) for i in range(34)]
    return driver, ctrl, payloads, scene


def offer(driver, ctrl, payloads, scene):
    # Only the upstream floor and upright refusal is forced. All planes,
    # contacts, patches and post-nomination challenges run on new pixels.
    orig = discover_planes.find

    def unresolved(*args, **kwargs):
        try:
            orig(*args, **kwargs)
        except measure.NUMERIC:
            pass
        raise ValueError("unresolved_uprights")

    with patch.object(acquire.support, "fit", side_effect=ValueError("weak_floor_consensus")), patch.object(
        discover_planes, "find", side_effect=unresolved
    ):
        for i, raw in enumerate(payloads[:8]):
            start = ctrl.update(*driver.emit(raw, i))
        require(start["state"] == "discovering", "worker did not start")
        out = ctrl.job.result(timeout=9.0)
        require(out[0] is None and out[1] == "weak_floor_consensus", "certified bypass")
        require(len(ctrl.pending.facets) == 1, "nomination absent")


def keep(result, frame):
    require(result["state"] == "facets" and set(result) == {"state", "initial", "facet"}, "wrong release")
    model = result["facet"]
    require(
        set(model) == PUBLIC
        and model["accuracy_verified"] is False
        and model["frame"] == measure.identity(frame)
        and len(model["corners"]) == 6
        and model["lines"] >= 4
        and min(model["measured"]) > 0,
        "mixed exposure",
    )
    require(model["method"] == "observed_facets", "misleading method")
    require(len(model["left"]) == len(model["right"]) == 6, "hidden face")


def recovery():
    driver, ctrl, p, scene = make_controller()
    try:
        offer(driver, ctrl, p, scene)

        def step(k, **kw):
            return ctrl.update(*driver.emit(p[k], k, **kw))

        require(step(8)["state"] == "checking", "premature release")
        keep(step(9), driver.ring[-1])
        require(step(11)["state"] == "checking", "gap leaked a preview")
        keep(step(12), driver.ring[-1])
        with patch.object(ctrl.preview, "challenge", side_effect=ValueError("motion_at_object")):
            require(step(13)["state"] == "waiting", "motion frame")
        require(step(14)["state"] == "checking", "motion votes")
        keep(step(15), driver.ring[-1])
        require(
            ctrl.stats["facets_recheck_gap"] == 1
            and ctrl.stats["facet_frames"] == 3
            and not ctrl.stats["published"]
            and ctrl.live is None
            and not ctrl.shapes,
            "count leak",
        )
        require(step(16, segment=2)["state"] != "facets" and ctrl.preview is None, "segment leak")
    finally:
        ctrl.close()
    print("PASS independent two votes after a short gap or one isolated veto, reset on new segment")


def faults():
    for case in (
        "pending_gap",
        "reset",
        "old",
        "repeated",
        "wrong_eye",
        "detached",
        "cover",
        "skew",
        "long_gap",
    ):
        driver, ctrl, p, scene = make_controller()
        try:
            offer(driver, ctrl, p, scene)
            if case == "reset":
                ctrl.reset()
            if case == "old":
                ctrl.pending = replace(ctrl.pending, submitted=time.perf_counter() - 1.8)
            if case in ("pending_gap", "reset", "old"):
                k = 9 if case == "pending_gap" else 8
                result = ctrl.update(*driver.emit(p[k], k))
                require(result["state"] != "facets" and ctrl.preview is None, case)
                continue
            ctrl.update(*driver.emit(p[8], 8))
            keep(ctrl.update(*driver.emit(p[9], 9)), driver.ring[-1])
            k = 15 if case == "long_gap" else 10
            packet = p[2] if case == "repeated" else p[k]
            if case == "wrong_eye":
                altered = np.frombuffer(packet, DTYPE).copy()
                old = np.frombuffer(p[1], DTYPE)
                for name in ("left", "raw_left"):
                    altered[name] = old[name]
                packet = altered.tobytes()
            if case == "cover":
                packet = sample(scene.render(), k, "occlusion")
            f, m, d = driver.emit(packet, k, skew=2.0 if case == "skew" else 0.0)
            if case == "detached":
                bad = d[0].copy()
                bad[34, 82] ^= 1
                bad.flags.writeable = False
                d = (bad, *d[1:])
            result = ctrl.update(f, m, d)
            require(result["state"] != "facets" and "facet" not in result and ctrl.live is None, case)
        finally:
            ctrl.close()
    print("PASS 9 stale, retired, mixed, repeated, concealed, skew and gap cases")


if __name__ == "__main__":
    require(native.connect(), "native")
    cv2.setNumThreads(1)
    geometry_tests()
    defenses()
    coverage()
    recovery()
    faults()
