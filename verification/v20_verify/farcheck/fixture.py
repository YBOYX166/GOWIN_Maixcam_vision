"""Independent, transient 720p pinhole fixture. No stored calibration or pictures."""
from math import sin, cos, radians
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software"/"host_pc"))

import cv2
import numpy as np
cv2.setNumThreads(1)

from geometry_v11.v20.calibration import observations as obs, warp
from geometry_v11.v20.farcheck import Tape, diagnose

F = 1143.
B = 30.4
K = np.array([[F, 0., 640.], [0., F, 360.], [0., 0., 1.]])
A3 = obs.Card(340., 238.)
ORIGIN = (B/2., 0., 7.)  # Mechanical point specified independently of the model under test.


def model(ratio):
    eye = np.eye(3).tolist()
    base = B/ratio
    cal = dict(size=[1280, 720], train=16, K1=K.tolist(), K2=K.tolist(), D1=[0.]*5, D2=[0.]*5,
               R=eye, R1=eye, R2=eye, T=[[-base], [0.], [0.]], baseline_mm=base,
               **warp.matrices(F, 640., 360., base))
    y, x = np.mgrid[:46, :81]
    grid = (np.stack((x, y, x, y), axis=-1)*256).astype("<i2").tobytes()
    return cal, grid


def scene(r=3000., *, cx_error=0., vertical_error=0., ratio=1., pitch=0., off_axis=0.,
          board_tilt=(0., 0., 0.), height=435., native_bias=0., confidence="all",
          card=A3, noise=.009):
    # Ground radius includes lateral displacement. Rotate into the camera
    # frame; the tool receives neither pitch, target yaw nor geometric truth.
    p, a = radians(pitch), radians(off_axis)
    dy, dz = 435.-height, r*cos(a)
    centre = np.array(ORIGIN)+[r*sin(a), dy*cos(p)-dz*sin(p), dy*sin(p)+dz*cos(p)]
    rot = cv2.Rodrigues(np.radians(board_tilt))[0]
    offsets = card.object().astype(float)
    xyz = (offsets-offsets.mean(0)) @ rot.T + centre
    points = []
    for i in range(2):
        uv = (xyz - [i*B, 0., 0.]) @ K.T
        points.append(uv[:, :2]/uv[:, 2:] + [i*cx_error, i*vertical_error])
    rng = np.random.default_rng(24000+int(r))
    raw = np.stack(points)[None, ...] + rng.normal(0., noise, (8, 2, 54, 2))
    # Analytic ray-plane intersection. Synthesize native D96 only to check
    # the host geometry/decision logic, not the stereo matcher.
    n = rot[:, 2]
    u = (np.arange(1280)-640.)/F
    v = (np.arange(720)-360.)/F
    d = (F*B/(n@centre))*(n[0]*u + n[1]*v[:, None] + n[2]) - cx_error + native_bias
    q = np.empty((8, 720, 1280), np.uint16)
    for dest, dt in zip(q, np.linspace(-.005, .005, 8), strict=True):
        dest[:] = np.rint((d+dt)*64.)
    flags = np.full_like(q, 0x82, dtype=np.uint8)
    if confidence == "lrc_rejected":
        flags[:] = 0x92
    elif confidence == "unrefined":
        flags[:] = 2
    elif confidence == "hole":
        flags[2, :, :620] = 0
    elif confidence != "all":
        raise ValueError("fixture_confidence")
    tape = Tape(r, 435., height, ORIGIN, independent=True, horizontal_bound_mm=1.,
                each_height_bound_mm=1., origin_bound_mm=1.25, target_bound_mm=.50, ray_bound_mrad=.25)
    cal, grid = model(ratio)
    return dict(card=card, raw_corners=raw, calibration=cal, grid=grid,
                tape=tape, q6=q, confidence=flags), centre


def run(**kwargs):
    data, centre = scene(**kwargs)
    result = diagnose(**data)
    ref = result["reference"]
    if not (abs(ref["axial_mm"]-centre[2]) < .2 and
            ref["axial_interval_mm"][0] <= centre[2] <= ref["axial_interval_mm"][1]):
        raise AssertionError("independent_geometry")
    return result
