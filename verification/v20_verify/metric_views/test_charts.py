"""Pure analytic geometry and nuisance tests. No scene or labels required."""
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
from geometry_v11.v20 import metric_views as mv
from geometry_v11.v20.metric_views import angular, metre

cv2.setNumThreads(1)
CAM = dict(fx=626., fy=614., cx=320., cy=240., baseline_mm=29.6, d_cx=.14)


def visit(turn, z, swap=False):
    axes = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    order = [0, 2, 1] if swap else [0, 1, 2]
    axes = (axes @ cv2.Rodrigues(np.array([0., np.deg2rad(turn), 0.]))[0].T
            @ cv2.Rodrigues(np.array([.24, 0., 0.]))[0].T)
    pose = Pose(np.array([55., -12., z]), axes[order], np.array([151., 264., 105.])[order], CAM)
    xyz = pose.points()
    uv = lines.projection(xyz, CAM)
    segments = np.asarray(lines.visible(xyz, CAM))[:, :2]
    edge_idx = np.repeat(segments, 6, axis=0)
    weight = np.tile(np.linspace(.1, .9, 6), len(segments))[:, None]
    samples = uv[:, edge_idx[:, 0]] * (1.-weight) + uv[:, edge_idx[:, 1]] * weight
    count = np.arange(len(segments)*2)
    edge = Edges(np.repeat(count.reshape(-1, 2), 6, axis=0),
                 np.tile(segments.reshape(-1, 1), 2), samples,
                 np.ones(len(weight)), np.ones(len(segments)), 0)
    ids = np.where(lines.facing(xyz, CAM)[1], lines.BITS, 0)
    rays, d = [], []
    for i in range(3):
        a = pose.axes[i]
        b, c = pose.axes[np.arange(3) != i]
        centroid = xyz[(np.arange(8)&(1 << i)) == ids[i]].mean(0)
        assert abs(a @ centroid) > 1.
        pts = np.array([centroid + (j - 1)*b*25. + (k - 1)*c*25. for j, k in np.ndindex(3, 3)])
        d.extend(CAM["fx"]*CAM["baseline_mm"] / pts[:, 2])
        rays.extend(np.c_[pts/pts[:, 2:], np.full(9, i)])
    obs = bundle.Interior(ids, np.array(rays), np.array(d), np.full(len(d), 5.), (9, 9, 9))
    packet = Record(stroke=edge, samples=obs, chart=Record(n=pose.axes[0]))
    return Record(pose=pose, packet=packet)


def refusal(fn, message):
    try:
        fn()
    except ValueError as err:
        assert str(err) == message, err
        return
    raise AssertionError(message)


def test():
    visits = [visit(17., 780.), visit(40., 1260., True), visit(66., 1950.)]
    for v in visits:
        p = angular.Chart.build(v.pose)
        shape = angular.normalized(v.pose)
        u, jac = p.image(shape)
        assert np.max(abs(u - lines.projection(v.pose.points(), CAM))) < 1.e-8
        assert np.max(abs(metre.pose(p, shape, np.log(151.)).points() - v.pose.points())) < 1.e-8
        obs = v.packet.samples
        for k, step in enumerate(np.eye(9)*1.e-6):
            duo = [(p.step(s * step), shape + s*step[-2:]) for s in (-1, 1)]
            a, b = [chart.image(dims)[0] for chart, dims in duo]
            assert np.max(abs(jac[..., k] - (b-a)/2.e-6)) < 1.e-6
            for face in range(3):
                a, b = [metre.ruler(chart, dims, face, obs).value for chart, dims in duo]
                fit = metre.ruler(p, shape, face, obs)
                assert abs(fit.value - np.log(151.)) < 1.e-8
                assert abs(fit.gradient[k] - (b-a)/2.e-6) < 1.e-6
    for use_edges in (False, True):
        poses, aspect, cov = angular.adjust(visits, use_edges)
        h, shared = metre.absolute(visits, poses, aspect, cov)
        assert np.max(abs(h - np.log(151.))) < 1.e-8 and abs(np.exp(shared)-151.) < 1.e-7
        assert np.max(abs(np.exp(aspect+shared)-[264., 105.])) < 1.e-6
    # Make the frozen angular initialization imperfect, not the observed lines.
    perturbed = [visit(17., 780.), visit(40., 1260., True), visit(66., 1950.)]
    for i, v in enumerate(perturbed):
        v.pose.side[1] *= 1. + [.013, -.012, -.003][i]
    charts, aspect, cov = angular.adjust(perturbed, True)
    _, h0 = metre.absolute(perturbed, charts, aspect, cov)
    assert max(abs(np.exp(aspect+h0)/[264., 105.]-1.)) < .005
    # A bad physical scale must not be disguised by a free inter-eye shift.
    visits[0].packet.samples.code += 3.
    refusal(lambda: metre.calibrate(visits[0], poses[0], aspect), "optical_parallax_conflict")
    refusal(lambda: angular.adjust(visits[:2], True), "no_direct_cycle")
    refusal(lambda: mv.checked_problem(visits, ((0, 1, 2), (), ())), "no_direct_cycle")
    print("PASS angular and native Jacobians, axis swap, two optical arms, "
          "perturbed seed, disparity conflict, absent direct cycle")


if __name__ == "__main__":
    test()
