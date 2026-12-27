"""Procedural stereo packets only. No files, real evidence, captures, sockets or serial ports."""
from pathlib import Path
import sys
from types import SimpleNamespace
import zlib

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"verification/teammate_field_kit/v20/osc9"))
from osc9_registry import Station, np, digest, qualify
from osc9_native import M32, M64, wire, xyz
from geometry_v10.metric_scene_v10 import FrameGeometry, sectors


class SyntheticCamera:
    identity = FrameGeometry.identity
    check = xyz.Geometry.check
    capture_class = 42
    cam = dict(fx=630., fy=630., cx=319.5, cy=239.5, baseline_mm=30., d_cx=0.)
    p = dict(FB_MM_Q4=630*30*64, CX_INT=320, CY_INT=240, FX_INT=630, FY_INT=630)
    wire = xyz.CloudWire(epoch=99, calib_id=0xFADE0001, constants=xyz.coefficients(cam))


DT = 642512
NATIVE = 640*480
CODE = 18*64
CRC = wire.CERT
FORM = dict(fit_sha256="4"*64, baseline_mm=30.,
            P1=[[630,0,319.5,0], [0,630,239.5,0], [0,0,1,0]],
            P2=[[630,0,319.5,-18900], [0,630,239.5,0], [0,0,1,0]])


def grid():
    y, x = np.indices((31, 41))
    # Left eye shifts by +1/2 px horizontally. Right eye shifts by +1/2 vertically.
    return np.stack((256*x+8, 256*y, 256*x, 256*y+8), axis=-1).astype("<i2").tobytes()


def inputs():
    g = grid()
    cam = SyntheticCamera()
    b = dict(epoch=99, wire_id=cam.wire.calib_id, grid=digest(g), bit="1"*64,
             calibration="2"*64, run="guard42_20300101_150000_000000_s1", accuracy_verified=False)
    proof = dict(binding=b, hardware_matches=True, matched=120, validated=120, hardware_errors={},
                 accuracy_verified=False, sensor=dict(capture_class=42), rate=dict(sensor_hz=42.023))
    return cam, g, b, proof


def fixture():
    cam, g, _, _ = inputs()
    stamp = dict(scope="synthetic_fixture", camera=cam.cam, grid=digest(g), fit=FORM["fit_sha256"])
    return Station(stamp, cam, g, lambda: None, None)


def eyes(i, j):
    rng = np.random.default_rng(130+i)
    ref = rng.integers(53, 189, (480, 640), dtype=np.uint8)
    out = np.zeros(ref.shape, dtype=wire.DTYPE)
    n = np.random.default_rng(i*10+j)
    left = ref+n.integers(0, 3, ref.shape, dtype=np.uint8)
    right = np.roll(ref, -18, axis=1)+n.integers(0, 3, ref.shape, dtype=np.uint8)
    out["raw_left"], out["raw_right"] = left, right
    out["left"][:-1, :-1] = (left[:-1, :-1].astype(int)+left[:-1, 1:]+1)//2
    out["right"][:-1, :-1] = (right[:-1, :-1].astype(int)+right[1:, :-1]+1)//2
    out["disp_q"] = CODE
    out["conf"] = 2
    out["disp_q"][0, :2] = (65535, 0)
    out["conf"][0, :3] = (0, 0, 18)
    return out


def packets(cam, i, j):
    pixels = eyes(i, j)
    q, c = pixels["disp_q"], pixels["conf"]
    side = xyz.reference(q, c, cam.wire.constants).tobytes()
    severity, alerts = sectors(q, c, cam.p)
    status = 0xC000 | (severity << 10) | sum(int(a) << (2*s) for s, a in enumerate(alerts))
    raw = pixels.tobytes()
    k = 76*i+j
    seq = (M32-4+k) & M32
    tick = (M64-3*DT+DT*k) & M64
    terminal = CRC.pack(tick, 23, 1306, 1306, 345678, 325678, 2, 3, CODE, 3, 0,
                        status, 0, 0, 0, 0, 0, 0, 0, 591234)
    p = cam.wire
    for n in range(1600):
        tail = n == 1599
        header = wire.HEAD.pack(b"OSC9", seq, n, p.count, 640, 480, p.calib_id, 99, 0,
                                zlib.crc32(raw) if tail else 0, p.flags | tail, 6, 7, 2)
        yield (header + (terminal if tail else side[64*n:64*(n+1)]) + raw[1344*n:1344*(n+1)])


def decode(d, data, arrival):
    f = None
    for b in data:
        f = d.push(b, wire.SOURCE, arrival)
    if f is None:
        raise ValueError("incomplete synthetic packet stream " + str(d.counts))
    f.update(relay=(0, 0), xyz_crc=zlib.crc32(f["xyz8"]),
             xyz_count=int(np.count_nonzero(np.frombuffer(f["xyz8"], xyz.POINT)["slot"] != 255)))
    return f


def group(station, i):
    decoder = xyz.TrialDecoder(station.geom.wire)
    return [decode(decoder, packets(station.geom, i, j), 10+(76*i+j)*DT/wire.CLOCK) for j in range(8)]
