"""Independent analytic RAW_ONLY source. In-memory frames never reach disk."""
from pathlib import Path
import sys
from zlib import crc32

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "software" / "host_pc"))
from geometry_v11.v20 import wire
from geometry_v11.v20.calibration import observations as obs

W, H = 1280, 720
K1 = np.array([[1152., 0., 637.], [0., 1156., 361.], [0., 0., 1.]])
K2 = np.array([[1158., 0., 643.], [0., 1153., 357.], [0., 0., 1.]])
D1 = np.array([-.037, .008, .00035, -.0002, 0.])
D2 = np.array([-.034, .010, -.00015, .0003, 0.])
ROT = cv2.Rodrigues(np.array([.002, -.003, .0012]))[0]
T = np.array([-30.4, .08, .07])
CARD = obs.Card(240., 168.)
# Image target, depth, camera-axis tilt in degrees. Holdouts are the last
# element of each block of five. None of these are passed to fitting.
ANGLES = [
    (310, 215, 770, -15, 17, 3), (680, 375, 545, 4, -15, -4),
    (990, 500, 800, 17, 11, 4), (675, 196, 830, -10, -22, 4),
    (450, 328, 720, 11, 21, 7),
    (1030, 214, 900, -17, -14, 4), (340, 508, 804, 15, -16, 6),
    (680, 505, 770, 19, 9, -6), (300, 371, 715, 5, 18, 5),
    (820, 255, 765, -13, -17, 1),
    (944, 372, 630, -12, 16, 8), (706, 325, 912, -18, -15, 0),
    (380, 203, 922, 11, -17, 5), (915, 511, 720, -10, 21, 1),
    (512, 460, 910, 17, -12, -4),
    (1010, 220, 795, 18, -10, -6), (345, 509, 718, -16, 24, 4),
    (635, 355, 650, -5, 27, 8), (710, 484, 843, 15, -25, 0),
    (896, 422, 660, 7, 14, 0)]


def render(position, eye, *, marked=True):
    cx, cy, z, rx, ry, rz = ANGLES[position-1]
    r = cv2.Rodrigues(np.deg2rad([rx, ry, rz]))[0]
    origin = np.array([(cx - K1[0, 2]) / K1[0, 0] * z, (cy - K1[1, 2]) / K1[1, 1] * z, z])
    t = origin - r @ np.array([4., 2.5, 0.]) * 24.
    if eye:
        r, t = ROT @ r, ROT @ t + T
    camera, distortion = (K2, D2) if eye else (K1, D1)
    y, x = np.mgrid[:H, :W].astype("f")
    rays = cv2.undistortPoints(np.dstack((x, y)).reshape(-1, 1, 2),
                               camera, distortion).reshape(H, W, 2)
    uv = cv2.perspectiveTransform(rays, np.linalg.inv(np.column_stack((r[:, :2], t))))
    grid = uv / 24. + 1.
    # Integrate twenty-five sub-pixel sample points in each pixel using
    # a local differential. This avoids aliasing and projected vertex labels.
    dx, dy = cv2.Sobel(grid, -1, 1, 0, scale=.125), cv2.Sobel(grid, -1, 0, 1, scale=.125)
    possible = ((grid[:, :, 0] > -.2) & (grid[:, :, 0] < 10.2) &
                (grid[:, :, 1] > -.9) & (grid[:, :, 1] < 7.2))
    g, dx, dy = grid[possible], dx[possible], dy[possible]
    darkness = np.zeros(len(g), "f")
    for a in np.linspace(-.4, .4, 5, dtype="f"):
        for b in np.linspace(-.4, .4, 5, dtype="f"):
            u, v = (g + dx*a + dy*b).T
            black = ((u >= 0) & (u < 10.) & (v >= 0) & (v < 7.)
                     & ((np.floor(u) + np.floor(v)) % 2 == 0))
            if marked:
                black |= ((u-.5)**2 + (v+.46)**2) <= .175**2
            darkness += black
    image = np.full((H, W), 220., "f")
    image[possible] -= 190. * darkness / 25.
    return cv2.GaussianBlur(image, (7, 7), .86)


def binding(position):
    return wire.RawProfile(0, 1, 0x7F200100 + position, False, ("192.0.2.1", 52010))


def packets(pixels, profile, seq, tick):
    check = crc32(pixels)
    for n in range(wire.STILL):
        last = n == wire.STILL-1
        tail = (check, wire.COUNT, wire.COUNT, 886969) if last else (0, 0, 0, 0)
        header = wire.HEAD.pack(b"OSH4", seq, n, wire.STILL, W, H, 0,
            profile.cfg_epoch, tick, profile.session_id, -94, 1182, 1183, 10+last, 6, 56, 1, *tail)
        packet = header + pixels[n*wire.PAYLOAD:(n+1)*wire.PAYLOAD]
        yield packet + wire.CRC.pack(crc32(packet))


def raw_arrays(position, *, marked=True):
    pair = tuple(render(position, eye, marked=marked) for eye in (0, 1))
    rng = np.random.default_rng(490001 + position)
    for _ in range(8):
        frame = np.zeros((H, W), wire.DTYPE)
        frame["disp_q"] = 65535
        for name, image in zip(("raw_left", "raw_right"), pair, strict=True):
            value = image + 1.6 * rng.standard_normal(image.shape, "f")
            frame[name] = np.clip(np.rint(value), 0, 255).astype("u1")
        yield frame


def stream(position, *, marked=True):
    profile = binding(position)
    t0 = (position+1)*10000000
    for i, frame in enumerate(raw_arrays(position, marked=marked)):
        seq = (0xfffffffc + i) & 0xffffffff
        for p in packets(frame.tobytes(), profile, seq, t0 + 886875*i):
            yield p


def burst(position, **opts):
    profile = binding(position)
    dec = wire.Decoder(profile)
    frames = []
    for i, packet in enumerate(stream(position, **opts)):
        pair = dec.push(packet, profile.peer, 1. + i * 1.3e-5)
        if pair is not None:
            frames.append(pair)
    assert len(frames) == 8 and dec.counts == {"raw": 8}
    return tuple(frames), profile
