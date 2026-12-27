"""PG200 warp32 absolute-grid generation and exact Q4 aperture checks."""
from binascii import crc_hqx
from hashlib import sha256
from struct import unpack_from
from zlib import crc32

import cv2
import numpy as np

from .observations import H, SIZE, W, need

COLS, ROWS = 81, 46
NODE_BYTES = ROWS * COLS * 8
Y, X = np.mgrid[0:H+1:16, 0:W+1:16]
LOOKAHEAD = LOOKBACK = 12
BUF_ROWS = 32


def _eyes(cal):
    for eye in ("1", "2"):
        yield tuple(np.asarray(cal[k+eye], float) for k in ("K", "D", "R"))


def _native_y(rays, k, d, rotation):
    """Zero skew, five coefficients. Exact optical maps are checked separately."""
    q = rays @ rotation
    need(q[..., 2].min() > .1 and d.size == 5, "rectification_rotation")
    x, y = (q[..., :2] / q[..., 2:]).transpose(2, 0, 1)
    r2 = x*x + y*y
    a, b, p, t, c = d.ravel()
    scale = 1. + (a + (b + c*r2)*r2)*r2
    return k[1, 1] * (y*scale + p*(r2+2.*y*y) + 2.*t*x*y) + k[1, 2]


def choose_camera(cal):
    """Choose common *integer* parameters before opening validation poses.

    A free vertical principal point centres the two signed displacement
    extrema. Search the focal length for their smallest worst magnitude.
    Never clamp, wrap, or discard a troublesome node.
    """
    eyes = tuple(_eyes(cal))
    f0 = np.mean([k[1, 1] for k, _, _ in eyes])
    x0, y0 = (int(round(np.mean([k[i, 2] for k, _, _ in eyes]))) for i in range(2))
    best = None
    for step in (8, 1):
        lo, hi = ((round(.88*f0), round(1.10*f0)) if best is None
                  else (best[2]-8, best[2]+8))
        for focal in range(lo, hi+1, step):
            cy = y0
            for _ in range(3):
                rays = np.stack(((X-x0)/focal, (Y-cy)/focal, np.ones_like(X)), axis=2)
                relative = np.stack([_native_y(rays, *eye)-Y for eye in eyes])
                top, bottom = relative.min(), relative.max()
                score = max(-top, bottom+1./16.)
                option = (score, abs(focal-f0), focal, x0, cy)
                if best is None or option < best:
                    best = option
                delta = round((top+bottom+1./16.) * focal / (2.*f0))
                if not delta:
                    break
                cy += delta
    _, _, f, cx, cy = best
    need(0 <= cx < W and 0 <= cy < H, "principal_point")
    return f, cx, cy


def matrices(f, cx, cy, base):
    p = np.array([[f, 0., cx, 0.], [0., f, cy, 0.], [0., 0., 1., 0.]])
    other = p.copy()
    other[0, 3] = -base*f
    q = np.array([[1., 0., 0., -cx], [0., 1., 0., -cy],
                  [0., 0., 0., f], [0., 0., 1./base, 0.]])
    return dict(P1=p.tolist(), P2=other.tolist(), Q=q.tolist())


def parse(payload):
    need(type(payload) is bytes and len(payload) == NODE_BYTES, "wrong_grid_bytes")
    grid = np.frombuffer(payload, "<i2").reshape(ROWS, COLS, 2, 2)
    delta = grid[..., 1].astype("i4") - Y[:, :, None]*16
    need(delta.min() >= -16*LOOKBACK and delta.max() < 16*LOOKAHEAD, "warp32_vertical_range")
    need(LOOKBACK+LOOKAHEAD+3 <= BUF_ROWS, "profile_row_capacity")
    return grid, [int(delta.min()), int(delta.max())]


def expand(payload):
    grid, _ = parse(payload)
    x = np.arange(W, dtype="i4")
    a, b = x // 16, (x % 16)[:, None, None]
    row = (16-b) * grid[:, a] + b * grid[:, a+1]
    out = np.empty((H, W, 2, 2), dtype="<i2")
    t = np.arange(16, dtype="i4")[:, None, None, None]
    for block in range(ROWS-1):
        out[block*16:(block+1)*16] = ((16-t)*row[block] + t*row[block+1] + 128) >> 8
    return out


def raster(raw, xy):
    """RTL pixel interpolation. Outside 2x2 support is zero in both eyes."""
    need(raw.shape == (H, W) and raw.dtype == np.uint8 and
         xy.shape == (H, W, 2) and xy.dtype == "<i2", "remap_shape")
    result = np.zeros_like(raw)
    for start in range(0, H, 32):
        tile = slice(start, start+32)
        x, y = (xy[tile].astype("i4") >> 4).transpose(2, 0, 1)
        inside = (x >= 0) & (y >= 0) & (x < W-1) & (y < H-1)
        a, b = (xy[tile][inside].astype("i4") & 15).T
        x, y = x[inside], y[inside]
        line = lambda j: raw[j, x]*(16-a) + raw[j, x+1]*a
        result[tile][inside] = ((16-b)*line(y) + b*line(y+1) + 128) >> 8
    return result


def build(cal):
    surfaces = []
    for i, (k, d, r) in enumerate(_eyes(cal), 1):
        p = np.asarray(cal["P"+str(i)])
        # Request the actual boundary coordinates x=1280, y=720.
        # Repeating the last pixel would shift the final cell.
        surfaces.append(cv2.initUndistortRectifyMap(k, d, r, p, (W+1, H+1), cv2.CV_32FC2)[0])
    nodes = np.stack([surface[::16, ::16] for surface in surfaces], axis=2)
    q = np.rint(16.*nodes)
    need(np.isfinite(q).all() and q.min() >= -32768 and q.max() <= 32767, "q4_overflow")
    payload = q.astype("<i2").tobytes()
    _, offsets = parse(payload)
    maps = expand(payload)
    ix, iy = (maps >> 4).transpose(3, 0, 1, 2)
    valid = (ix >= 0) & (iy >= 0) & (ix < W-1) & (iy < H-1)
    joint = int(valid.all(2).sum())
    need(joint >= .93 * W*H, "insufficient_common_fov")
    line = (iy - np.arange(H, dtype="i4")[:, None, None])[valid]
    before, after = max(0, -int(line.min())), max(1, int(line.max())+1)
    need(after <= LOOKAHEAD and before <= LOOKBACK, "warp32_dense_range")
    peaks = []
    for i, full in enumerate(surfaces):
        delta = np.max(abs(full[:H, :W] - maps[:, :, i].astype("f") / 16.), axis=2)
        p99, worst = float(np.percentile(delta, 99)), float(delta.max())
        need(p99 <= .10 and worst <= .20, "q4_interpolation_error")
        peaks.append(dict(axis_p99_px=p99, axis_max_px=worst))
    info = dict(grid_crc32=crc32(payload), grid_sha256=sha256(payload).hexdigest(),
                node_range_q4=offsets, jointly_valid=joint, lookahead=after, lookback=before,
                required_remap_rows=after+before+3, compile_rows=BUF_ROWS,
                common_coverage=joint/(W*H), bounds=peaks, rtl_verified=False)
    return payload, maps, info


def datagrams(payload, epoch):
    """Offline packing only. Byte-level framing reused from the approved V9 utility."""
    from calibration_pack_v9 import grid_datagrams
    parse(payload)
    need(type(epoch) is int and 1 <= epoch <= 255, "epoch_alias")
    chunks = tuple(grid_datagrams(payload, epoch))
    need(len(chunks) == 30, "chunk_count")
    for n, packet in enumerate(chunks):
        size = 112 if n == 29 else 1024
        need(unpack_from("<HBBHH", packet) == (0x55aa, 0x10, epoch, n, size) and
             len(packet) == size+10 and crc_hqx(packet[:-2], 0xffff) ==
             int.from_bytes(packet[-2:], "little"), "grid_chunk")
    need(b"".join(c[8:-2] for c in chunks) == payload, "grid_roundtrip")
    return chunks
