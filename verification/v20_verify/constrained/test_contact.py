"""Small analytic checks. Never opens a data directory."""
from itertools import combinations
from pathlib import Path
import os
import sys

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "software/host_pc"))
import cv2
import numpy as np
from geometry_v11.joint import lines
from geometry_v11.v20 import constrained as api, rigid, hd_probe as hd, upright
from geometry_v11.v20.constrained import ground, readout

cv2.setNumThreads(1)
CAM = dict(width=1280, height=720, fx=1120., fy=1130., cx=631., cy=372.,
           baseline_mm=30., d_cx=.31)
D = np.array([410., 222., 187.])


def shape(k, offsets):
    theta = np.radians(12.)
    a = np.radians([15., 42., 69.][k])
    up = np.r_[0., -np.cos(theta), -np.sin(theta)]
    r = np.eye(3)[0]
    f = np.cross(up, r)
    u = -np.cos(a)*r + np.sin(a)*f
    v = np.sin(a)*r + np.cos(a)*f
    l, w, h = D + offsets
    ctr = (.5*h - 490.)*up + r*(k-1)*55 + f*(2510.+k*30.)
    return ctr + rigid.BITS @ np.stack([up*h, u*l, v*w])


def observation(k):
    xyz = shape(k, np.zeros(3))
    provisional = shape(k, [(-1.)**k*4., 3.-k, -2.5])
    seed = dict(hd.geometry(dict(corners=provisional), CAM), method="walls")
    edges = np.array([e[:2] for e in lines.visible(xyz, CAM)])
    axis = np.arange(len(edges)) % 2 == k % 2
    edges = edges[axis]
    edges = np.repeat(edges, 4, axis=0)
    t = np.tile(np.array([.15,.38,.62,.85]), len(edges)//4)[:,None]
    points = xyz[edges[:,0]]*(1.-t)+xyz[edges[:,1]]*t
    contour = lines.Lines(edges, lines.projection(points, CAM), np.ones(len(edges))*.50,
                          None, None, None)
    planes = []
    for a in (1, 2):
        if (a == 1 and k == 0) or (a == 2 and k == 2):
            continue
        # Neither a top plane nor a complete wall pair is needed in every view.
        x,y = np.mgrid[.2:.9:.2,.2:.9:.2].reshape(2,-1)
        pt = (xyz[0]+x[:,None]*(xyz[1]-xyz[0])+y[:,None]*(xyz[6-2*a]-xyz[0]))
        r = pt / pt[:,2,None]
        planes.append(readout.Plane(a, 0, r, CAM["fx"]*CAM["baseline_mm"]/pt[:,2],
                                    np.ones(len(r)), 16))
    return readout.Visit(CAM, tuple(range(16*k,16*k+16)), seed, True, "ok",
                         planes, contour, None, None)


def live_check():
    model = dict(hd.geometry(dict(corners=shape(1, np.zeros(3))), CAM), method="walls")
    q = np.zeros(hd.HD, np.uint16)
    f = np.zeros(hd.HD, np.uint8)
    for scope in (hd.prepare_q6(CAM, model), upright.window.support(model, CAM)[0]):
        for face in scope.faces:
            q[face.y, face.x] = np.rint(face.expected*64).astype(np.uint16)
            f[face.y, face.x] = 2
    shots = [dict(disp_q=q.copy(), conf=f.copy()) for _ in range(3)]
    assert api._one(model, CAM, shots)["strict"]
    shots[0]["disp_q"] += 192
    check = api._one(model, CAM, shots)
    assert not check["strict"] and check["frames"][0]["full"] == "q6_plane_conflict"
    assert len(check["frames"]) == 3 and check["frames"][2]["full"] == "ok"
    try:
        api._fields([(q, f | 4)], 1)
        raise AssertionError("accepted hidden bits")
    except ValueError:
        pass


def run():
    parts = [observation(k) for k in range(3)]
    for visits in [parts, *combinations(parts, 2)]:
        plan = ground.Ground.make(visits)
        res, _ = ground.fit(plan, visits, CAM, plan.start)
        print(len(visits), "views, analytic maximum mm", abs(res[:3]-D).max())
        assert abs(res[:3]-D).max() < .005
        pts = plan.vertices(res)
        assert np.max(abs(pts[:, ::2]@plan.layout.vertical+res[3])) < 1.e-6
        if len(visits) == 3:
            box = ground.translation.Ground(plan.layout, plan.tangent, plan.above)
            assert np.max(abs(pts-box.vertices(plan.print_state(res)))) < 1.e-6
    for group, confirm in ((parts,False), (parts[:2],True), (parts[:2]+[parts[1]],True)):
        try:
            api.freeze(group, confirmed=confirm, same_support=True)
            raise AssertionError("incorrect witness")
        except ValueError:
            pass
    live_check()
    print("PASS partial constraints, independent omissions, contact, veto and witness")


if __name__ == "__main__":
    run()
