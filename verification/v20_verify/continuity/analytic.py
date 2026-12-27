"""Small analytic 720p fixtures. No files or captures are loaded."""
import os
from pathlib import Path
import sys

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import cv2
import numpy as np

cv2.setNumThreads(1)
CAM = dict(width=1280, height=720, fx=1120., fy=1126., cx=636., cy=362.,
           baseline_mm=32., d_cx=.23)
SIZE = np.array([386., 183., 216.])
ANGLES = (23., 44., 63.)
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/"software/host_pc/geometry_v11/v20"))


def texture(kind, side):
    v, u = np.indices((256, 320))
    interior = (u > 26) & (u < 294) & (v > 20) & (v < 236)
    base = (191, 99, 146)[side]
    if side == 2 or kind == "plain":
        return np.full(v.shape, base, np.uint8)
    if kind == "repeat":
        signal = 28*np.cos(2*np.pi*u/32.)*np.cos(2*np.pi*v/32.)
    else:
        code = 781 if kind == "unique" else 148
        rng = np.random.default_rng(code+side)
        marks = rng.uniform(-1., 1., (20, 26))
        signal = 46.*cv2.resize(marks, (320, 256), interpolation=cv2.INTER_LINEAR)
    return np.rint(base+signal*interior).astype("u1")


def turn(angle, dims, kind, offset, drift, depth_mm):
    # Construct independently in the H,L,W order exposed by a faceprint seed.
    yaw, tilt = np.deg2rad([angle, 19.])
    vertical = np.array([0., -np.cos(tilt), -np.sin(tilt)])
    right = np.array([1., 0., 0.])
    depth = np.array([0., -np.sin(tilt), np.cos(tilt)])
    long = np.cos(yaw)*right+np.sin(yaw)*depth
    short = np.cos(yaw)*depth-np.sin(yaw)*right
    local = np.array([vertical*dims[2], long*dims[0], short*dims[1]])
    center = np.array([6.+drift, 43., depth_mm])
    bits = np.array([[i%2, (i//2)%2, i//4] for i in range(8)])
    corners = center+(bits-.5)@local
    eyes = []
    for eye in (0, 1):
        p = corners.copy()
        p[:, 0] -= eye*CAM["baseline_mm"]
        uv = p[:, :2]/p[:, 2, None]*[CAM["fx"], CAM["fy"]]
        uv += [CAM["cx"]-eye*CAM["d_cx"], CAM["cy"]]
        image = np.full((CAM["height"], CAM["width"]), 37, "u1")
        x, y = np.floor(uv.min(0)).astype(int)-2
        w, h = np.ceil(uv.max(0)).astype(int)-[x,y]+3
        raster = np.full((4*h, 4*w), 37, "u1")
        for face, ids in enumerate(([1, 3, 2, 0], [5, 1, 0, 4], [1, 3, 7, 5])):
            quad = (4.*(uv[ids]-[x,y]+.5)-.5).astype("f")
            pic = texture(kind, face)
            src = np.array([[0., 0.], [319., 0.], [319., 255.], [0., 255.]], "f")
            T = cv2.getPerspectiveTransform(src, quad)
            warped = cv2.warpPerspective(pic, T, (4*w, 4*h),
                                         borderMode=cv2.BORDER_REPLICATE)
            mask = cv2.fillConvexPoly(np.zeros_like(raster), np.rint(quad*16.).astype("i"),
                                      255, shift=4)
            cv2.copyTo(warped, mask, raster)
        image[y:y+h, x:x+w] = cv2.resize(raster, (w, h), interpolation=cv2.INTER_AREA)
        image = cv2.GaussianBlur(image, (7, 7), .9)
        image.flags.writeable = False
        eyes.append(image)
    # The nominal projection only starts each local fit.
    seed = dict(corners=(corners+offset).tolist())
    return seed, eyes


def make(*, scale=1., kind="unique", changed=None, offset=0., angles=ANGLES,
         drift=0., height_scale=1., uniform=1., widths=(1., 1., 1.), depth_mm=1280.):
    visits, eyes = [], []
    for i, angle in enumerate(angles):
        size = SIZE.copy()
        size[1] *= widths[i]
        if i == 2:
            size[1] *= scale
            size[2] *= height_scale
            size *= uniform
        stamp = changed if i == 2 and changed is not None else kind
        initial, pair = turn(angle, size, stamp, offset, drift if i == 2 else 0., depth_mm)
        visits.append(dict(model=initial, reason="ok"))
        eyes.append(pair)
    # Deliberately no fused dimensions. A solver that uses this as its ruler
    # would lose the ability to find the changed independent panel.
    return dict(accepted=True, reason="ok", detail={}, seeds=visits, views=[{}, {}, {}],
                diagnostic_only=True, repeat_only=True, accuracy_verified=False), eyes
