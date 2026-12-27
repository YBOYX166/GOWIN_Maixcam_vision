"""Small analytic VGA examples only. No station, archive or data reader."""
from pathlib import Path
import os
import sys
from types import SimpleNamespace as Record

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))

import cv2
import numpy as np
from geometry_v11.joint import lines, bundle
from geometry_v11.optics.projective import Pose
from geometry_v11.optics.edgels import Edges
from geometry_v11.v20 import real_joint
from geometry_v11.v20.registration import photometry as photo
from geometry_v11.v20.real_joint.bundle import Model, transfer
from geometry_v11.v20.real_joint.contact import Contact, profile

cv2.setNumThreads(1)
CAM = dict(fx=618., fy=604., cx=303., cy=241., baseline_mm=31.7, d_cx=.28)
SIZES = np.array([158., 237., 106.])


def visit(turn, pitch, roll, z, swap):
    axes = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    for vector in ([0., turn, 0.], [pitch, 0., 0.], [0., 0., roll]):
        axes = axes @ cv2.Rodrigues(np.radians(vector))[0].T
    order = np.array([0, 2, 1]) if swap else np.arange(3)
    p = Pose(np.array([25., 10., z]), axes[order], SIZES[order], CAM)
    xyz = p.points()
    uv = lines.projection(xyz, CAM)
    seg = np.array(lines.visible(xyz, CAM))[:, :2]
    ix = np.repeat(seg, 5, axis=0)
    w = np.tile(np.linspace(.1, .9, 5), len(seg))[:, None]
    target = uv[:, ix[:, 0]] * (1. - w) + uv[:, ix[:, 1]] * w
    pairs = np.arange(len(seg)*2).reshape(-1, 2)
    stroke = Edges(np.repeat(pairs, 5, axis=0), np.tile(seg.reshape(-1, 1), 2), target,
                   np.ones(len(w)), np.ones(len(seg)), 0)
    front = lines.facing(xyz, CAM)
    anchors = np.where(front[1], lines.BITS, 0)
    rays, codes = [], []
    for i in range(3):
        base = xyz[(np.arange(8) & (1 << i)) == anchors[i]].mean(axis=0)
        x, y = p.axes[np.arange(3) != i]
        sample = np.stack([base + (a-1)*25.*x + (b-1)*20.*y for a, b in np.ndindex(3, 3)])
        codes.extend(CAM["fx"] * CAM["baseline_mm"] / sample[:, 2])
        rays.extend(np.c_[sample/sample[:, 2:], np.full(9, i)])
    obs = bundle.Interior(anchors, np.array(rays), np.array(codes), np.full(27, 4.), (9, 9, 9))
    elevation = .5 * SIZES[0] - p.center @ p.axes[0]
    packet = Record(stroke=stroke, samples=obs, chart=Record(n=p.axes[0], h=elevation))
    return Record(pose=p, packet=packet), order


def synthetic():
    poses = [visit(18., 23., -4., 800., False), visit(-45., 15., 2., 1230., True),
             visit(63., 8., -1., 2060., False)]
    visits, order = zip(*poses, strict=True)
    return Record(visits=visits, order=order, seed=lambda: tuple(v.pose for v in visits))


def refusal(fn, text):
    try:
        fn()
    except ValueError as ex:
        assert str(ex) == text, str(ex)
        return
    raise AssertionError(text)


def differential(problem):
    model = Model.build(problem)
    states, spans = model.start()
    for v, s, m in zip(model.views, states, spans, strict=True):
        p = v.pose(s, m)
        assert np.max(abs(p.points() - v.visit.pose.points())) < 1.e-9
        assert np.max(abs(p.points()[::2] @ v.up + s[3])) < 1.e-9
        jac = p.differential()[1] @ v.basis(p)
        for j, d in enumerate(np.eye(7)*1.e-6):
            a, b = (v.pose(s+k*d[:4], m+k*d[4:]).points() for k in (-1, 1))
            assert np.max(abs((b-a)/2.e-6 - jac[..., j])) < 1.e-6
    # Inclined floor and swapped physical labels. The calibration has a
    # nonzero principal point difference. Perturb both location and shape.
    states += np.array([.23, -.7, .002, -.24])
    spans += np.array([.22, -.18, .19])
    fit = model.solve(states, spans, texture=False)
    assert np.max(abs(fit.spans-SIZES)) < 1.e-4
    # Build one synthetic left-to-right channel and one cross-visit
    # channel to check the tied metric Jacobian in the normalized tiles.
    y, x = np.ogrid[:480, :640]
    field = np.float32(100. + 20.*np.sin(y*.12 + x*.25) + 32.*np.cos(x*.04 - y*.1))
    sensors = tuple(photo.Sensor(i, j, (1, 3, 2, 0), np.zeros(2), field)
                    for i, j in [(0, 0), (0, 1), (2, 0)])
    net = photo.Network(sensors, tuple(photo.Channel(0, k, np.ones(576), .3, .12, k == 1)
                                       for k in (1, 2)))
    _, matrix = model.normal(states, spans, net)
    for i, step in enumerate(np.eye(15)*1.e-7):
        low, high = (model.normal(states + a*step[:-3].reshape(-1, 4),
                                  spans + a*step[-3:], net)[0].cost for a in (-1, 1))
        actual, pred = (high-low) / 2.e-7, matrix[0, i+1]
        assert abs(actual-pred) < .001 * (1. + abs(pred)), (actual, pred, i)


def checks():
    probe = synthetic()
    differential(probe)
    # A global shift saturates at the nuisance floor. Opposite signs are
    # observable in the binocular difference and retain full information.
    shape = np.ones(20)
    def info(column):
        return profile(np.zeros(20), column[:, None], np.zeros(20, int), shape, .65, .5)[1, 1]
    assert info(shape) < 4. and abs(info(shape * (-1.)**np.arange(20))-20.) < 1.e-10
    # Equal and weaker views supply no extra precision in a given direction.
    data = np.tile(SIZES, (3, 1))
    one = np.eye(3)
    target = SIZES + 1.
    projected = transfer(data, target, [one, one, np.diag([1., 4., 1.])])
    assert np.allclose(projected[:, [0, 2]], data[:, [0, 2]])
    assert projected[0, 1] > data[0, 1] and np.allclose(projected[2], SIZES)
    v, order = probe.visits[0], probe.order[0]
    v.packet.samples.code += 2.
    v.packet.samples.code[1::3] += 3.
    v.packet.samples.code[2::3] -= 3.
    refusal(lambda: Contact.build(v, order), "no_measurable_plane")
    v.packet.chart.n = -v.packet.chart.n
    refusal(lambda: Contact.build(v, order), "support_disagrees")
    rows, pairs = real_joint.diagnose((None, None, None))
    assert not pairs and all(t.proposal["reason"] == "no_direct_cycle"
                             for row in rows for t in row.values())
    print("PASS contact projection, independent floors, axis mapping, print & geometry Jacobian,",
          "correlation, extra information, native disparity, empty scenes")


if __name__ == "__main__":
    checks()
