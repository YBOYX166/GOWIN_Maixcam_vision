"""Analytic VGA shapes and arbitrary step responses. No archived data access."""
import sys
from pathlib import Path

import memory_guard

if __name__ == "__main__":
    memory_guard.restrict()

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"registration"))
from observations import d, native
from geometry_v11.joint import lines
from geometry_v11.optics.projective import Pose
from geometry_v11.v20 import real_rim as scene
from geometry_v11.v20.real_rim import contact
from geometry_v11.v20.perimeter import contours

cv2, np = d.cv2, d.np
CAM = dict(fx=615., fy=618., cx=319.5, cy=239.5, baseline_mm=30.4, d_cx=.18)


def toy():
    pitch, yaw = np.deg2rad([15., 29.])
    n = np.array([0., -np.cos(pitch), -np.sin(pitch)])
    across = np.array([1., 0., 0.])
    t = np.cross(n, across)
    u = np.cos(yaw)*across + np.sin(yaw)*t
    center = -n*(325.-82.5)+t*710.
    return Pose(center, np.stack([n, u, np.cross(n, u)]), np.array([165., 252., 118.]), CAM)


def geometry():
    pose = toy()
    _, jac, _ = pose.differential()
    predicted = jac@contact.tangent(pose)
    err = 0.
    for i in np.eye(6):
        a = contact.advance(pose, i*.001).points()
        b = contact.advance(pose, -i*.001).points()
        err = max(err, np.max(abs((a-b)/.002-predicted@i)))
        assert np.max(abs(a[::2]@pose.axes[0]+325.)) < 1.e-8
    assert err < 1.e-6
    p = pose.points()
    original = dict(corners=p)
    order = np.array([0, 1, 4, 5, 2, 3, 6, 7]) ^ 4
    out = scene.correspond(original, dict(corners=p[order]), CAM)
    assert np.allclose(p, out["corners"])
    print("contact derivative maximum mm", round(float(err), 11))


def step():
    edges = np.array([72, 66])
    eyes = tuple(np.broadcast_to(np.where(np.arange(128) < e, 60., 192.),
                                 (192, 128)).copy().astype("f") for e in edges)
    segment = np.array([[[e-3., 16.], [e-3., 179.]] for e in edges])
    fit = contours._trace(eyes, segment, True, radius=5)
    assert fit is not None
    source = contours.Border((0, 1), fit[0], True, fit[1])
    update = contact.recenter(eyes, segment, source)
    def error(edge):
        a, b, c = edge.equations.T
        return np.max(abs(-(c+b*96.)/a-(edges-.5)))
    print("axis step error px", round(float(error(source)), 6), round(float(error(update)), 6))
    assert error(update) < .06 and error(update) < error(source)
    assert contact.recenter((eyes[0], 0*eyes[1]), segment, source) is source


def frames_for(pose):
    y, x = np.indices((480, 640), dtype=np.float32)
    yy, xx = (y-CAM["cy"])/CAM["fy"], (x-CAM["cx"])/CAM["fx"]
    xyz = pose.points()
    facing = lines.facing(xyz, CAM)
    uv = lines.projection(xyz, CAM)
    n = pose.axes[0]
    q = -(xx*n[0]+yy*n[1]+n[2])*(CAM["fx"]*CAM["baseline_mm"]/325.) + CAM["d_cx"]
    eyes = np.full((2, 480, 640), 78, np.uint8)
    for side, axis in zip(*np.nonzero(facing), strict=True):
        start = int(lines.BITS[axis]*side)
        a, b = lines.BITS[lines.BITS != lines.BITS[axis]]
        ids = start + np.array([0, a, a+b, b])
        for eye in (0, 1):
            polygon = np.rint(uv[eye, ids]*16.).astype("i")
            mask = cv2.fillConvexPoly(np.zeros((480, 640), "u1"), polygon, 1, shift=4).astype(bool)
            eyes[eye][mask] = [208, 122, 162][axis]
            if eye == 0:
                normal = pose.axes[axis]
                k = CAM["fx"]*CAM["baseline_mm"]/(xyz[start]@normal)
                q[mask] = k*(xx[mask]*normal[0]+yy[mask]*normal[1]+normal[2]) + CAM["d_cx"]
    reliable = (q > 3.) & (q < 95.) & (x-q >= 5.)
    result = []
    rng = np.random.default_rng(17)
    for _ in range(8):
        frame = np.zeros((480, 640), scene.wire.DTYPE)
        for i, name in enumerate(("left", "right")):
            gray = cv2.GaussianBlur(eyes[i], (5, 5), .8)
            frame[name] = frame["raw_"+name] = gray + rng.integers(-1, 2, gray.shape, dtype="i2")
        frame["disp_q"][reliable] = np.rint(q[reliable]*64.).astype("u2")
        frame["conf"][reliable] = 0xc2
        frame.flags.writeable = False
        result.append(frame)
    return result


def analytic():
    assert native.connect()
    pose = toy()
    frames = frames_for(pose)
    for model in scene.propose(frames[:-1], CAM).values():
        assert model == dict(reason="native_vga_required")
    view = scene.VGA(frames, CAM)
    x, y = view.uv.T
    assert np.array_equal(view.code+CAM["d_cx"], frames[0]["disp_q"][y, x]/64.)
    result = scene.propose(frames, CAM)
    assert set(result) == set(scene.ARMS)
    for key, model in result.items():
        assert "dims" in model, model.get("reason")
        err = np.max(abs(np.array(model["dims"])/pose.side[[1, 2, 0]]-1.))
        print("analytic toy", key, "max side error %", round(float(err)*100., 4))
        assert err < .05
    # All first-half Q6 trust removed. A mean image cannot replace this evidence.
    for f in frames[:4]:
        f.flags.writeable = True
        f["conf"][:] = 0
        f.flags.writeable = False
    veto = scene.propose(frames, CAM)
    assert all("reason" in v for v in veto.values())
    print("veto first-half absent", [v["reason"] for v in veto.values()])


if __name__ == "__main__":
    geometry()
    step()
    analytic()
    print("PASS", memory_guard.peak())
