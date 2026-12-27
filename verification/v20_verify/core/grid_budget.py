"""Screen a 720p Q12.4 stereo warp before changing the HD build.

assess() consumes only an interleaved grid byte string, never source images.
Q4 bounds are exact. The resource and blanking figures are projections from
the tested LA=1 traces, NOT a substitute for re-running the candidate RTL.
"""
from zlib import crc32
import numpy as np

W, H, TILE = 1280, 720, 16
NX, NY = W // TILE + 1, H // TILE + 1
RAW_DEPTH = 32768
REMAP_LINES = 64
DENSE_RAW = 18002
DRAIN = 20567


def assess(payload):
    if len(payload) != NX*NY*8:
        raise ValueError("expected 81x46 nodes, four little-endian int16 Q4 per node")
    field = np.frombuffer(payload, "<i2").reshape(NY, NX, 2, 2).astype(np.int32)
    node_offsets = field[..., 1] - 256*np.arange(NY, dtype=np.int32)[:, None, None]
    x = np.arange(W, dtype=np.int32)
    gx = x // TILE
    fx = (x % TILE)[:, None, None]
    # Keep the full signed intermediate and round once, as in grid_lut_interp.
    horizontal = (16-fx)*field[:, gx] + fx*field[:, gx+1]
    ahead = back = valid = 0
    fy = np.arange(TILE, dtype=np.int32)[:, None, None, None]
    valid_eyes = np.zeros(2, np.int64)
    for gy in range(NY-1):
        pixels = ((16-fy)*horizontal[gy] + fy*horizontal[gy+1] + 128) >> 8
        ix, iy = pixels[..., 0] >> 4, pixels[..., 1] >> 4
        inside = (ix >= 0) & (ix < W-1) & (iy >= 0) & (iy < H-1)
        valid += int(inside.all(axis=2).sum())
        valid_eyes += inside.sum(axis=(0, 1))
        if inside.any():
            offset = (iy - (gy*TILE + fy[..., 0]))[inside]
            ahead = max(ahead, int(offset.max())+1)
            back = max(back, -int(offset.min()))
    if valid == 0:
        raise ValueError("no stereo pixels with both bilinear neighborhoods")
    # Global LOOKAHEAD_Y uses the largest positive y, including y+1.
    # Keep one row for zero/negative-only displacements.
    ahead = max(1, ahead)
    horizon = ahead+back+3
    # Measured at 54 MHz. For real grids, test the candidate at worst case
    # traffic before changing the current FIFO or assigning a calibration ID.
    extra = (ahead-1)*W
    raw = DENSE_RAW+extra
    # Joint fixture row 727 is the final data line. Budget one row of skew,
    # data through byte 2687, the readout burst and 256 core cycles of margin.
    blanking = 750*1728 - (728*1728 + (2688*4+6)//7 + W + 256)
    node_min, node_max = int(node_offsets.min()), int(node_offsets.max())
    return dict(crc=f"{crc32(payload):08x}", jointly_valid=valid,
                valid_per_eye=valid_eyes.tolist(), lookahead=ahead, lookback=back,
                node_range_q4=[node_min, node_max],
                fits_warp32_nodes=(-192 <= node_min and node_max <= 191),
                required_remap_rows=horizon, row_window_fits=horizon <= REMAP_LINES,
                projected_raw_high_water=raw, projected_raw_margin=RAW_DEPTH-raw,
                projected_tail_margin=blanking-DRAIN-extra, needs_profile_rebuild=True,
                metric_verified=False, rtl_verified=False)


def _test_grid(left_y=0, right_y=0, extra_x=16):
    # left_y and right_y are offsets in signed Q4, not whole pixels.
    x, y = np.meshgrid(np.arange(NX)*256, np.arange(NY)*256)
    return np.stack([x, y+left_y, x+extra_x, y+right_y], -1).astype("<i2").tobytes()


def test():
    identity = assess(_test_grid(extra_x=0))
    joint = assess(_test_grid())
    shape = 176-8*np.arange(NY)[:, None]
    warp = assess(_test_grid(shape, shape))
    if (warp["lookahead"], warp["lookback"], warp["fits_warp32_nodes"],
        warp["crc"]) != (12, 12, True, "3fdd0e2f"):
        raise AssertionError(warp)
    if (identity["crc"], joint["crc"], joint["jointly_valid"]) != (
            "5a0a959d", "16742aa7", (W-2)*(H-1)):
        raise AssertionError("wrong interleaving or coordinate bounds")
    if joint["lookahead"] != 1 or joint["lookback"] != 0:
        raise AssertionError("identity guard")
    # Relative offsets, non-integral signed shifts and opposite vertical
    # scales exercise both halves of the interpolation and row envelope.
    tilt = (np.arange(NX)-40)*4
    swept = assess(_test_grid(left_y=tilt, right_y=-tilt))
    if (swept["lookahead"], swept["lookback"]) != (11, 10):
        raise AssertionError(swept)
    stress = assess(_test_grid(left_y=-105, right_y=188))
    if (stress["lookahead"], stress["lookback"], stress["projected_raw_margin"]) != (12, 7, 686):
        raise AssertionError(stress)
    limit = assess(_test_grid(right_y=192))
    if limit["projected_raw_margin"] >= 0 or not limit["row_window_fits"] or limit["fits_warp32_nodes"]:
        raise AssertionError("unguarded raw FIFO")
    old = assess(_test_grid(left_y=-16*62))
    if old["row_window_fits"]:
        raise AssertionError("unbounded lookback")
    for bad in (bytes(41*31*8), _test_grid(left_y=-20000)):
        try:
            assess(bad)
        except ValueError:
            continue
        raise AssertionError("invalid grid not rejected")
    for name, row in (("joint", joint), ("warp32", warp), ("swept", swept),
                      ("stress", stress), ("limit", limit)):
        print(name, row)
    print("PASS grid geometry and estimated headroom, synthetic only")


if __name__ == "__main__":
    test()
