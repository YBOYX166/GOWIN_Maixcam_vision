"""Integrity checks shared by the local live tap and the offline, label-free replay."""
from dataclasses import dataclass
import math
import zlib

from osc9_registry import canonical, digest, need, np
import udp_contest_v9 as wire
from contest_record_v9 import receipt
from geometry_v11 import burst, measure
from geometry_v11.quality import cloud_profile as xyz
from geometry_v11.studio import cadence

SIZE = 640*480*7
N = 8
M32 = (1 << 32)-1
M64 = (1 << 64)-1


def interpolate(a, u, v):
    """Two Q4 fractions, a single final integer rounding, never cv2.remap."""
    x, y = u >> 4, v >> 4
    i, j = u & 15, v & 15
    first = a[y, x]*(16-i) + a[y, x+1]*i
    last = a[y+1, x]*(16-i) + a[y+1, x+1]*i
    return ((16-j)*first + j*last + 128) >> 8


def maps(grid):
    t = np.frombuffer(grid, "<i2").reshape(31, 41, 4).astype(np.int32)
    y, x = np.ogrid[:480, :640]
    xy = x.astype(np.int32), y.astype(np.int32)
    out = []
    for k in (0, 2):
        u, v = [interpolate(t[..., i], *xy) for i in (k, k+1)]
        valid = (u >= 0) & (v >= 0) & (u < 16*639) & (v < 16*479)
        out.append((np.where(valid, u, 0), np.where(valid, v, 0), valid))
    return out


def unsigned(x, width):
    return type(x) is int and 0 <= x < (1 << width)


def chronology(frames, geom):
    need(len(frames) == N and getattr(geom, "capture_class", None) == 42, "需连续 8 对已注册 42 档曝光")
    for f in frames:
        need(unsigned(f["frame_id"], 32) and unsigned(f["generation"], 64)
             and unsigned(f["certificate"]["tick"], 64) and unsigned(f["crc32"], 32)
             and type(f["seconds"]) in (int, float) and math.isfinite(f["seconds"]) and f["seconds"] >= 0
             and len(f["relay"]) == 2 and all(unsigned(v, 64) for v in f["relay"]),
             "帧号、计时或接收序号无效")
    cadence.order(frames, geom)
    need(all(f["relay"] == frames[0]["relay"] for f in frames)
         and all(b["seconds"] >= a["seconds"] for a, b in zip(frames, frames[1:])),
         "接收器已重启或发生队列丢帧")
    t = (frames[-1]["certificate"]["tick"] - frames[0]["certificate"]["tick"]) & M64
    need(41.8 <= (N-1)*wire.CLOCK/t <= 42.25, "实测曝光时钟不符合 42 档")


def stamp(f):
    return dict(seq=f["frame_id"], tick=f["certificate"]["tick"], generation=f["generation"],
                relay=tuple(f["relay"]), host=f["seconds"])


def follows(last, first):
    """Losses between poses are allowed. Camera resets and clock changes are not."""
    n = (first["seq"] - last["seq"]) & M32
    ticks = (first["tick"] - last["tick"]) & M64
    dt = first["host"] - last["host"]
    need(first["generation"] >= last["generation"]
         and all(b >= a for a, b in zip(last["relay"], first["relay"], strict=True))
         and cadence.interval(ticks, n, 42) and dt > 0
         and abs(dt-ticks/wire.CLOCK) <= .4 + .001*dt,
         "相邻姿态不属于同一曝光时间轴，请重新开始完整一套")


def eye_hashes(f):
    return tuple(digest(f[eye].tobytes()) for eye in ("raw_left", "raw_right"))


@dataclass(frozen=True)
class Burst:
    rows: list
    images: list
    motion: float
    keys: frozenset
    first: dict
    last: dict


def report(f, geom, mapping):
    raw = f["raw"]
    need(type(raw) is bytes and len(raw) == SIZE and zlib.crc32(raw) == f["crc32"], "原生七字节帧 CRC 不符")
    geom.identity(f)
    pixels = np.frombuffer(raw, wire.DTYPE).reshape(480, 640)
    c = f["certificate"]
    header = wire.CERT.pack(*(c[k] for k in wire.KEYS))
    check = wire.certificate(header, pixels, f["calib_id"], f["dline"])
    need(canonical(c) == canonical(check) and c["loc_ok"] and not c["loc_error"]
         and abs(c["skew_lines"]) <= 1, "OSC9 末包证书不匹配")
    for eye, (u, v, valid) in zip(("left", "right"), mapping, strict=True):
        rectified = np.where(valid, interpolate(pixels["raw_"+eye], u, v), 0)
        need(np.array_equal(rectified, pixels[eye]), "校正结果与原生格网不匹配")
    need(cadence.binocular(measure.describe(f)), "至少一只相机的亮度不足")
    # E99 checks support, XYZ8, CCL and five alert regions against these same native pixels.
    checked = geom.check(f)
    need(type(f["xyz8"]) is bytes and len(f["xyz8"]) == xyz.SIZE
         and checked["points"] == f["xyz_count"] and zlib.crc32(f["xyz8"]) == f["xyz_crc"],
         "原生点云传输见证不符")
    return dict(packet=receipt(f), relay=list(f["relay"]), raw_sha256=digest(raw),
                side_sha256=digest(f["xyz8"]), side_crc=f["xyz_crc"], points=checked["points"])


def quality(frames):
    for eye in ("raw_left", "raw_right"):
        a = np.stack([f[eye] for f in frames])
        avg = np.rint(a.mean(axis=0))
        need(33 <= avg.mean() <= 225 and (avg >= 250).mean() <= .15, "原图过暗或过曝")
        d = np.abs(a[1:].astype("i2") - a[0])
        need(d.mean(axis=(1, 2)).max() <= 2.5 and d.reshape(7, 6, 80, 8, 80).mean((2, 4)).max() <= 10,
             "画面不稳定，确认人手已移开")
    motion = burst.check([(f["raw_left"], f["raw_right"]) for f in frames])
    need(motion <= 1., "局部移动，请等静止后再拍")
    return motion


def restore(row, raw):
    """XYZ8 is not saved. Reconstruct, then compare to its observed digest AND CRC."""
    need(len(raw) == SIZE and row["raw_sha256"] == digest(raw), "原生帧缺失或摘要错误")
    p = np.frombuffer(raw, wire.DTYPE).reshape(480, 640)
    return dict(row["packet"], relay=tuple(row["relay"]), raw=raw, xyz_crc=row["side_crc"],
                xyz_count=row["points"], **{k:p[k] for k in wire.DTYPE.names})


class Validator:
    def __init__(self, station):
        self.station = station
        need(digest(station.grid) == station.tag["grid"], "校正摘要不匹配")
        self.mapping = maps(station.grid)
        self.previous = None
        self.seen = set()

    def inspect(self, frames):
        geom = self.station.geom
        chronology(frames, geom)
        if self.previous is not None:
            follows(self.previous, stamp(frames[0]))
        keys = frozenset(v for f in frames for v in eye_hashes(f))
        need(len(keys) == 2*N and keys.isdisjoint(self.seen)
             and len({f["crc32"] for f in frames}) == N, "重复使用单眼或整帧曝光")
        motion = quality(frames)
        rows = [report(f, geom, self.mapping) for f in frames]
        images = [f["raw"] for f in frames]
        return Burst(rows, images, motion, keys, stamp(frames[0]), stamp(frames[-1]))

    def accept(self, group):
        need(group.keys.isdisjoint(self.seen), "已保存过该曝光")
        if self.previous is not None:
            follows(self.previous, group.first)
        self.previous = group.last
        self.seen.update(group.keys)

    def replay(self, rows, images):
        need(len(rows) == len(images) == N, "每个姿态必须有 8 对图像")
        frames = []
        for row, raw in zip(rows, images, strict=True):
            f = restore(row, raw)
            f["xyz8"] = xyz.reference(f["disp_q"], f["conf"], self.station.geom.wire.constants).tobytes()
            frames.append(f)
        group = self.inspect(frames)
        need(canonical(group.rows) == canonical(rows), "曝光回执或 XYZ8 摘要与原件不符")
        self.accept(group)
        return group
