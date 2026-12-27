"""No fixtures or images needed: analytic blurred lines and physical derivatives."""
from pathlib import Path
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software/host_pc"))
from hashlib import sha256
import numpy as np
import cv2
from scipy.special import ndtr

from geometry_v11.v20 import edgephoto as ep
from geometry_v11.v20.edgephoto import strips, optical, model, Map
from geometry_v11.optics import projective

cv2.setNumThreads(1)


def calibration():
    y, x = np.mgrid[0:46, 0:81]
    nodes = np.stack([x*256+y, y*256-x, x*256-y+30, y*256+x], -1).astype("<i2")
    raw = nodes.tobytes()
    try:
        Map.read(raw, "0"*64)
        raise AssertionError("accepted wrong chart")
    except ValueError as exc:
        assert str(exc) == "warp32_binding"
    grid = Map.read(raw, sha256(raw).hexdigest())
    for i in (0, 1):
        x = np.array([[450.17, 267.94], [485.8, 350.68]])
        sensor, j, inv = grid.forward(i, x)
        rect, _ = grid.inverse(i, sensor, sensor)
        assert abs(j @ inv-np.eye(2)).max() < 1.e-10
        assert abs(rect-x).max() < 1.e-6
    return grid


def episode(grid, dx, flip, kind, *, upright=False):
    # Synthetic edge tilted in both coordinate charts. Independent
    # integration over the pixel aperture uses a 9x9 midpoint rule.
    a = np.array([[458., 246.], [443., 246.]])
    v = np.array([19., 175.])
    n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
    seg = strips.Segment(0, 1, True, np.stack((a, a+v), 1), np.stack([n]*2),
                         np.repeat(np.linalg.norm(v), 2), np.array([1660., 1850.]))
    eyes = {}
    for i in (0, 1):
        val = np.zeros((720, 1280), np.uint8)
        y, x = np.mgrid[211:460, 403:515]
        raw = np.column_stack([x.ravel(), y.ravel()])
        rect, inv = grid.inverse(i, raw, raw)
        coord = (rect-a[i]) @ n
        jac = n @ inv
        z = np.zeros(len(coord))
        fraction = seg.inverse(i, rect)[0]
        phase = dx * seg.depth.mean() / ((1.-fraction)*seg.depth[0] +
                                          fraction*seg.depth[1]) if upright else dx
        if kind in ("step", "print"):
            for r, s in np.ndindex(9, 9):
                offset = ((r-4)*jac[:, 0]+(s-4)*jac[:, 1])/9.
                z += ndtr((coord - phase + offset)/.80)/81.
            if kind == "print":
                z = np.where(np.cos(8.*np.pi*fraction) > 0., z, 1.-z)
        elif kind == "stripe":
            z = ndtr((coord-2.)/.8) - ndtr((coord+2.)/.8)
        elif kind == "shadow":
            z = .5 + coord/140.
        if flip and i:
            z = 1.-z
        intensity = 81. + (101.-i*19.)*z + (raw[:, 1]-310.)*.04
        val[y.ravel(), x.ravel()] = np.rint(intensity).clip(0, 255)
        eyes[("raw_left", "raw_right")[i]] = val
    detector = ep.vertical.trace if upright else optical.locate
    measured = detector([eyes]*8, grid, seg)
    shift = (measured.target-np.stack([seg.location(i, measured.fraction)
                                      for i in (0, 1)])) @ n
    return np.median(shift, axis=1)


def derivatives():
    a = .40
    n = np.array([0., -np.cos(a), -np.sin(a)])
    v = np.cross(n, np.array([1., 0., 0.]))
    axes = np.array([n, -np.eye(3)[0]*.8+v*.6, v*.8+np.eye(3)[0]*.6])
    size = np.array([210., 320., 176.])
    cam = dict(fx=1100., fy=1092., cx=620., cy=364., baseline_mm=29., d_cx=.34)
    base = -380.*n+1820.*v
    seed = projective.Pose(base+.5*size@axes, axes, size, cam)
    g = model.Ground(dict(corners=seed.points()), cam)
    x = np.array([.14, -.26, .73, -.32, .12, -.50])
    obs = model.Wall(1, np.array([[.05, -.1, 1.], [.2, .01, 1.]]), np.array([16., 18.]),
                     np.ones(2))
    pose, pt, j, turn = g.pose(x)
    assert abs((pt[::2]-base) @ n).max() < 1.e-7
    assert abs(pose.axes @ pose.axes.T-np.eye(3)).max() < 1.e-8
    differential = obs.evaluate(cam, pose, pt, j, turn)[1]
    for k, step in enumerate(np.eye(6)*1.e-5):
        a, b = [g.pose(t) for t in (x-step, x+step)]
        assert abs((b[1]-a[1])/2.e-5-j[..., k]).max() < 1.e-6
        e, f = [obs.evaluate(cam, *arg)[0] for arg in (a, b)]
        assert abs((f-e)/2.e-5-differential[:, k]).max() < 1.e-6


def run():
    grid = calibration()
    derivatives()
    offsets = [-2.65, -.41, .18, 1.74]
    successes = [episode(grid, dx, False, "step") for dx in offsets]
    err = np.asarray(successes)-np.array(offsets)[:, None]
    print("raw step maximum absolute error", abs(err).max())
    assert abs(err).max() < .06
    printed = [episode(grid, dx, False, "print", upright=True) for dx in offsets]
    err = np.asarray(printed) - np.array(offsets)[:, None]
    print("upright polarity changes, maximum absolute error", abs(err).max())
    assert abs(err).max() < .10
    for wall in (False, True):
        for flip, option in [(True, "step"), (False, "stripe"), (False, "shadow")]:
            try:
                episode(grid, .2, flip, option, upright=wall)
                raise AssertionError(option)
            except ValueError as e:
                print("rejected", option, str(e))
    print("PASS grid, projection, derivative, light, sign and ambiguity")


if __name__ == "__main__":
    run()
