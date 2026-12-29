"""OSV8 L/R arrays -> local E98 stock Verilator -> read-only geometry arrays.

The executable consumes anonymous raw pixels. Its 3-byte result is simulated
Q6 and confidence. Neither the 7-byte ndarray layout nor the internal test
sequence numbers establish transport, camera timing, registration or authority.
No capture paths, external model selectors, physical devices or result files.
"""
import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import site
import subprocess
import sys
from time import perf_counter
import zlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HOST = ROOT / "software/host_pc"
RIG = ROOT / "verification/teammate_field_kit/same_rig"
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
sys.path[:0] = [str(HOST), str(ROOT / "verification/sim_python")]
sys.path.append(site.getusersitepackages())
import calibration_pack_v9 as cp
import calib_and_lut as lut
from calibration_pack_v9 import cv2, np
import udp_contest_v9 as wire
from geometry_v11 import support_profile

H, W, N = 480, 640, 8
CODE = np.dtype([("disp_q", "<u2"), ("conf", "u1")])
CAMERA = ("fx", "fy", "cx", "cy", "d_cx", "baseline_mm")
STAGE = "axial_20261222_113228_017996_s1"
SOURCES = f".sim_out/pds_v10/{STAGE}/pin_trial/src/"
# Only the following two unmodified pre-migration builds are admissible.
LOCKS = {
    "grid": ("lens_stock_20261223_142505_973413",
             "0dfb0dbc1559cb33e943a8b8ff718b955d93dae780406424f891968bc7fa86c3",
             ("tb_grid_replay.sv", "grid_core.cpp", "build_grid.ps1")),
    "metric": ("metric_20261223_025546_003880",
               "57c071d3d448c0b28268423dd52701b4c38ff795229c37e4a1424747cdb9916d",
               ("tb_metric_core.sv", "metric_core.cpp", "build_metric.ps1")),
}
ENGINE = ROOT / ".sim_out/v11" / LOCKS["grid"][0] / "obj/grid.exe"
GRID_SHA = "de11f9d8e58bc74c124f582e7d95cc528e060aebf8681fda652e60bc16f29695"
CALIB_SHA = "2d1fad7a900ccaef92dee87d21f67fcb3d74aab326fcd0f9e8c2bd2e94f1601e"
FIT_SHA = "5362d60a841cd2634ab592927bb4df616387697732d25e995c214cc5058dcf01"
GRID_CRC = 0x89BD83FB


def _need(condition, reason):
    if not condition:
        raise ValueError(reason)


def _fixed(path):
    _need(path.is_relative_to(ROOT) and path.resolve() == path and path.is_file(),
          "missing_or_redirected_source")
    return path


def _file(path):
    h = sha256()
    with _fixed(path).open("rb") as f:
        for block in iter(lambda: f.read(131072), b""):
            h.update(block)
    return h.hexdigest()


def _canonical(obj):
    return json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def _location(kind, name):
    directory, _, moved = LOCKS[kind]
    key = name.replace(chr(92), "/")
    # No prefix-wide rewrite, fuzzy filename search or permission to use a
    # new source in place of an old lock entry with a different digest.
    if key in {"docs/v11_verify/"+f for f in moved}:
        return ROOT / "verification/v11_verify" / key.rsplit("/", 1)[1]
    lib = key.startswith(SOURCES) and re.fullmatch(r"[A-Za-z0-9_]+[.]v[h]?", key[len(SOURCES):])
    _need(lib or key == f".sim_out/v11/{directory}/obj/{kind}.exe", "unexpected_lock_path")
    return ROOT / key


def _locks():
    shared, result = None, {}
    for kind, (directory, digest, moved) in LOCKS.items():
        parent = ROOT / ".sim_out/v11" / directory
        content = _fixed(parent/"lock.json").read_bytes()
        _need(sha256(content).hexdigest() == digest, "modified_build_lock")
        record = json.loads(content)
        _need(record["stage"] == STAGE and len(record["entries"]) == 62, "wrong_stage")
        if kind == "grid":
            _need(record["route"] == "stock" and int(record["crc"], 16) == GRID_CRC,
                  "noncanonical_grid")
        entries = {}
        for item in record["entries"]:
            path = _location(kind, item["file"])
            _need(path not in entries and _file(path) == item["sha"].lower(), "locked_input_changed")
            entries[path] = item["sha"].lower()
        executable = parent / "obj" / (kind+".exe")
        seal = _fixed(parent/"signed.txt").read_text("ascii").strip().lower()
        _need(entries.pop(executable, None) == seal, "unsigned_model")
        for leaf in moved:
            _need(entries.pop(ROOT/"verification/v11_verify"/leaf, None), "missing_wrapper")
        _need(len(entries) == 58 and (shared is None or entries == shared), "different_rtl_sources")
        shared = entries
        result[kind] = {"lock_sha256": digest, "exe_sha256": seal}
    return result


def _camera():
    name = "calib_640x480.json"
    source = _fixed(RIG/name).read_bytes().replace(b"\r\n", b"\n")
    spec = json.loads(_fixed(RIG/"binding.json").read_bytes())
    _need(sha256(source).hexdigest() == CALIB_SHA
          == spec["files"]["verification/teammate_field_kit/same_rig/"+name]
          and spec["fit_sha256"] == FIT_SHA and spec["protocol"] == "OSV8"
          and spec["images"] == 0, "calibration_binding")
    cal = json.loads(source)
    _need(cal["size"] == [W, H] and cal["source_mode"] == "pg200_osc9_raw_corners"
          and cal["valid"] is True and cal["fit_sha256"] == FIT_SHA, "wrong_rig")
    return cal


def _grid(cal):
    """Same node creation as cp.build. Avoid full-frame int64 scratch planes."""
    camera = cp.validated_camera(cal)
    nodes = np.empty((31, 41, 4), dtype="<i2")
    for eye, key in enumerate(("1", "2")):
        params = [np.asarray(cal[k+key], float) for k in "KDRP"]
        x, y = cv2.initUndistortRectifyMap(*params, (W, H), cv2.CV_32FC1)
        nodes[..., 2*eye:2*eye+2] = lut.generate_compressed_lut(x, y)
        del x, y
    grid = nodes.tobytes()
    _need(len(grid) == 10168 and zlib.crc32(grid) == GRID_CRC
          and sha256(grid).hexdigest() == GRID_SHA, "wrong_grid_or_eye_order")
    return grid, {k: float(camera[k]) for k in CAMERA}


def _sample(src, u, v):
    """Signed Q4 node/pixel interpolation with one final rounding operation."""
    u, v = np.asarray(u, np.int32), np.asarray(v, np.int32)
    h, w = src.shape
    x, y = u >> 4, v >> 4
    valid = (x >= 0) & (x < w-1) & (y >= 0) & (y < h-1)
    x, y = x.clip(0, w-2), y.clip(0, h-2)
    i, j = u & 15, v & 15
    a = src[y, x]*(16-i) + src[y, x+1]*i
    b = src[y+1, x]*(16-i) + src[y+1, x+1]*i
    return np.where(valid, (a*(16-j) + b*j + 128) >> 8, 0)


def _maps(grid):
    table = np.frombuffer(grid, "<i2").reshape(31, 41, 4)
    out = np.empty((2, 2, H, W), dtype="<i2")
    for row in range(0, H, 32):
        y, x = np.ogrid[row:row+32, :W]
        for k in range(4):
            out[k//2, k%2, row:row+32] = _sample(table[..., k], x, y)
    return np.frombuffer(out.tobytes(), "<i2").reshape(out.shape)


def _validate(raw):
    _need(type(raw) is np.ndarray and raw.dtype == np.uint8
          and raw.shape == (N, 2, H, W) and not raw.flags.writeable, "readonly_8x2x480x640_required")


def _pack(raw, grid, maps):
    _validate(raw)
    parts = list(cp.grid_datagrams(grid, 98))
    _need([len(d) for d in parts] == [1034]*9+[962], "control_packet_count")
    stream = bytearray(10268 + N*4*H*W)
    stream[:10268] = b"".join(parts)
    data = np.frombuffer(stream, "u1", offset=10268).reshape(N, 2, H, W, 2)
    ids = set()
    for i in range(N):
        for eye in range(2):
            data[i, 0, :, :, eye] = raw[i, eye]
            src = data[i, 0, :, :, eye]
            ids.add(sha256(src.tobytes()).digest())
            for row in range(0, H, 32):
                sl = slice(row, row+32)
                data[i, 1, sl, :, eye] = _sample(src, *maps[eye, :, sl])
    _need(len(ids) == 2*N, "identical_exposure_or_eyes")
    data.flags.writeable = False
    return stream, data


def _trace(log):
    lines = log.splitlines()
    _need(len(lines) == N+1 and lines[0] == b"GRID installed ack=10", "grid_not_acknowledged")
    cycles, locator = [], []
    for index, line in enumerate(lines[1:], 1):
        m = re.fullmatch(rb"PASS frame=(\d+) tx=307200 rx=307200 cycles=(\d+) loc_bad_cycles=(\d+)", line)
        _need(m and int(m[1]) == index, "missing_or_incomplete_frame")
        elapsed, bad = int(m[2]), int(m[3])
        _need(H*W <= elapsed <= 1500200 and bad <= elapsed, "invalid_cycle_trace")
        cycles.append(elapsed)
        locator.append(bad)
    return cycles, locator


def _outputs(data, body):
    _need(len(body) == N*H*W*CODE.itemsize, "short_or_extra_depth_output")
    rows = np.frombuffer(body, CODE).reshape(N, H, W)
    frames, counts = [], []
    frame = np.empty((H, W), wire.DTYPE)
    for ((raw, rect), codes) in zip(data, rows, strict=True):
        q, c = codes["disp_q"], codes["conf"]
        counts.append(support_profile.verify_support(q, c))
        frame["raw_left"], frame["raw_right"] = raw[..., 0], raw[..., 1]
        frame["left"], frame["right"] = rect[..., 0], rect[..., 1]
        frame["disp_q"], frame["conf"] = q, c
        frames.append(np.frombuffer(frame.tobytes(), wire.DTYPE).reshape(H, W))
    return tuple(frames), counts


def _execute(stream):
    _need(os.name == "nt", "windows_model_only")
    env = dict(os.environ)
    env["PATH"] = env.get("PG200_MINGW", "D:/computer/mingw64/bin")+";"+env.get("PATH", "")
    try:
        job = subprocess.run([str(ENGINE)], cwd=ENGINE.parents[1], env=env,
                             input=stream, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                             timeout=2400, check=False)
    except (subprocess.TimeoutExpired, OSError):
        raise ValueError("grid_model_start_or_timeout") from None
    _need(job.returncode == 0, "grid_model_rejected_input")
    return job.stdout, job.stderr


def _binding(grid, maps, cam):
    modules = (Path(__file__), Path(cp.__file__), Path(lut.__file__), Path(wire.__file__),
               Path(support_profile.__file__), RIG/"binding.json")
    return _canonical(dict(schema="osv8_e98_grid_replay_v1", locks=_locks(), fit_sha256=FIT_SHA,
                           camera_sha256=CALIB_SHA, camera=cam, grid_sha256=sha256(grid).hexdigest(),
                           map_sha256=sha256(maps).hexdigest(), epoch=98, swap=False,
                           numpy=np.__version__, opencv=cv2.__version__,
                           sources={p.name:_file(p.absolute()) for p in modules}))


@dataclass(frozen=True, repr=False)
class Context:
    grid: bytes
    maps: np.ndarray
    _source: bytes

    @property
    def binding(self):
        return json.loads(self._source)

    @property
    def cam(self):
        return self.binding["camera"]

    @property
    def seal(self):
        return sha256(self._source).hexdigest()

    def _check(self):
        _camera()
        _need(self.maps.shape == (2, 2, H, W) and self.maps.dtype == np.dtype("<i2")
              and self.maps.flags.c_contiguous and not self.maps.flags.writeable
              and sha256(self.grid).hexdigest() == GRID_SHA
              and self._source == _binding(self.grid, self.maps, self.cam), "changed_replay_binding")

    def run(self, raw):
        """One independent, read-only burst. No writes and no frame certificates."""
        _validate(raw)
        self._check()
        stream, data = _pack(raw, self.grid, self.maps)
        source = sha256(stream).hexdigest()
        start = perf_counter()
        body, log = _execute(stream)
        wall = perf_counter()-start
        cycles, locator = _trace(log)
        _need(sha256(stream).hexdigest() == source and np.array_equal(
            raw, data[:, 0].transpose(0, 3, 1, 2)), "changed_in_memory")
        frames, support = _outputs(data, body)
        self._check()
        return frames, dict(depth_source="E98_STOCK_VERILATOR", hardware_depth=False,
                            transport_verified=False, accuracy_verified=False, offline=True,
                            binding_sha256=self.seal, input_sha256=source, result_sha256=sha256(body).hexdigest(),
                            trace_sha256=sha256(log).hexdigest(), frames=N, pixels=N*W*H, grid_ack=10,
                            cycles=cycles, loc_bad_cycles=locator, axial_pixels=support,
                            simulation_seconds=round(wall, 3))


def bind():
    """Only the published same-rig calibration and the two checked local locks."""
    grid, cam = _grid(_camera())
    maps = _maps(grid)
    return Context(grid, maps, _binding(grid, maps, cam))


def _synthetic(cal, disparity):
    """Generate two distorted raw eyes of a printed plane. No measured image."""
    rng = np.random.default_rng(20098)
    texture = cv2.GaussianBlur(rng.integers(12, 244, (H, W), dtype="u1"), (3, 3), .7)
    raw = np.empty((N, 2, H, W), "u1")
    for eye, key in enumerate(("1", "2")):
        k, d, r, p = [np.asarray(cal[n+key], float) for n in "KDRP"]
        for row in range(0, H, 32):
            y, x = np.mgrid[row:row+32, :W]
            sensor = np.stack((x, y), -1).astype("f")
            uv = cv2.undistortPoints(sensor.reshape(-1, 1, 2), k, d, R=r, P=p[:, :3]).reshape(sensor.shape)
            uv[..., 0] += eye*disparity
            image = cv2.remap(texture, uv, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            noise = rng.integers(-1, 2, (N, 32, W), dtype=np.int16)
            raw[:, eye, row:row+32] = image+noise
    raw.flags.writeable = False
    return raw


def _smoke(ctx):
    expected = 22
    frames, receipt = ctx.run(_synthetic(_camera(), expected))
    counts = []
    for frame in frames:
        roi = frame[48:-48, 120:-48]
        valid = wire.reliable(roi["disp_q"], roi["conf"])
        q = roi["disp_q"][valid].astype(np.int32)
        _need(q.size > roi.size//2 and (abs(q-64*expected) <= 64).mean() > .95,
              "synthetic_plane_geometry")
        counts.append(int(q.size))
    return dict(synthetic_input=True, expected_px=expected, reliable_roi=counts, **receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="verify only, never launch the model")
    modes.add_argument("--smoke", action="store_true", help="one generated eight-pair printed plane")
    args = parser.parse_args()
    context = bind()
    summary = _smoke(context) if args.smoke else dict(binding=context.binding, seal=context.seal)
    print(json.dumps(summary, sort_keys=True, allow_nan=False))
