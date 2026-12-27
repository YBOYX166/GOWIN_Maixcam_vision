"""Write only approved, complete raw groups. Keep labels outside estimator inputs."""
from pathlib import Path
import json
import re
import struct
from uuid import uuid4

from osc9_registry import DATA, LIVE, SCHEMA, canonical, digest, form, local, need, np
from osc9_native import N, SIZE, Validator, wire

STEPS = form.STEPS
PATTERN = re.compile(r"set_[0-9a-f]{32}")
FILES = tuple(f"{i:02d}.osc9" for i in range(N))


def config(item, tier, h, r, first, second, light, material, fit):
    return dict(form.setup(item, tier, h, r, first, second, light, material, fit), schema=SCHEMA)


def validate(p, fit):
    expected = config(p["item"], p["tier_mm"], p["h_mm"], p["r_mm"], p["first"], p["second"],
                      p["light"], p["material"], fit)
    need(canonical(expected) == canonical(p), "尺量、光照、采集类型或标定记录不匹配")


def write(path, data):
    need(path.resolve() == path and path.parent.resolve(strict=True) == path.parent, "写入目录异常")
    with path.open("xb") as f:
        f.write(data)
    return digest(data)


def read(path, size=None):
    path = local(path)
    actual = path.stat().st_size
    need((actual == size if size else 0 < actual <= 131072), "文件长度异常 " + path.name)
    return path.read_bytes()


def get(path):
    raw = read(path)
    obj = json.loads(raw)
    need(canonical(obj) == raw, "不是采集程序保存的原始 JSON")
    return obj


def names(folder, expected):
    need(folder.resolve(strict=True) == folder and folder.is_dir()
         and sorted(p.name for p in folder.iterdir()) == sorted(expected),
         "文件不全、目录被重定向或混入其他数据 " + folder.name)


def location(station, root):
    need(root.is_absolute() and root.resolve() == root and PATTERN.fullmatch(root.name), "不符合组目录规范")
    if station.tag["scope"] == LIVE:
        need(root.parent == DATA, "本机采集不可写入或读取其他位置")
    else:
        need(station.tag["scope"] == "synthetic_fixture" and not root.is_relative_to(DATA),
             "非实测数据不能进入现场目录")


def manifest(tag, name, p):
    validate(p, tag["fit"])
    return dict(station=tag, session=name, setup=p, split="development", empty=STEPS[0],
                operator_confirmed=True, live_accuracy_verified=False, xyz8_saved=False)


def group_record(root, index, previous, yaw, rows):
    return dict(session=root.name, step=STEPS[index], previous=previous,
                yaw_degrees=yaw, operator_confirmed=True, rows=rows)


def seal(root, last):
    return dict(session=root.name, steps=list(STEPS), images_per_eye=4*N,
                native_bytes=4*N*SIZE, chain_sha256=last, schema=SCHEMA)


def angles(i, yaw, previous):
    if i == 0:
        need(yaw is None, "空场不接受箱体姿态")
    else:
        form.angle_ok(yaw, previous)


class Writer:
    def __init__(self, parent, station, p):
        self.root = parent/("set_"+uuid4().hex)
        self.station = station
        self.angles = []
        self.index = 0
        self.validator = Validator(station)
        station.watch()
        location(station, self.root)
        data = canonical(manifest(station.tag, self.root.name, p))
        self.root.mkdir(parents=True)
        self.last = write(self.root/"plan.json", data)

    def candidate(self, frames):
        need(self.index < len(STEPS), "该套已完成")
        return self.validator.inspect(frames)

    def save(self, candidate, yaw):
        i = self.index
        self.station.watch()
        location(self.station, self.root)
        need(i < len(STEPS), "禁止追加已完成的套组")
        angles(i, yaw, self.angles)
        self.validator.accept(candidate)
        group = self.root/STEPS[i]
        group.mkdir()
        for name, blob in zip(FILES, candidate.images, strict=True):
            write(group/name, blob)
        item = group_record(self.root, i, self.last, yaw, candidate.rows)
        self.last = write(group/"frames.json", canonical(item))
        if i:
            self.angles.append(yaw)
        self.index += 1

    def finish(self):
        need(self.index == len(STEPS), "空场或三个姿态没有拍齐，不能结算")
        self.station.watch()
        # Read back all 32 original frames before the final marker can exist.
        report, _ = audit(self.root, self.station, pending=self.last)
        self.station.watch()
        write(self.root/"complete.json", canonical(seal(self.root, self.last)))
        return report


def audit(root: Path, station, *, pending=None, retain=False):
    """Only a fully sealed, same-station set can deliver images to a consumer."""
    location(station, root)
    station.watch()
    need(pending is None or not retain, "未封存套组不可供算法使用")
    names(root, [*STEPS, "plan.json"] + ([] if pending else ["complete.json"]))
    doc = get(root/"plan.json")
    p = doc["setup"]
    need(canonical(doc) == canonical(manifest(station.tag, root.name, p)),
         "本机注册、开发集或采集方案不符")
    previous = digest(canonical(doc))
    verifier, yaws, data = Validator(station), [], []
    for i, step in enumerate(STEPS):
        d = root/step
        names(d, ["frames.json", *FILES])
        value = get(d/"frames.json")
        yaw = value["yaw_degrees"]
        angles(i, yaw, yaws)
        if i:
            yaws.append(yaw)
        rows = value["rows"]
        need(canonical(value) == canonical(group_record(root, i, previous, yaw, rows)),
             "组名或前一组完整性摘要不符")
        previous = digest(canonical(value))
        blobs = [read(d/f, SIZE) for f in FILES]
        verifier.replay(rows, blobs)
        if retain:
            data.append(tuple(np.frombuffer(b, wire.DTYPE).reshape(480, 640) for b in blobs))
        del blobs
    if pending is not None:
        need(previous == pending, "采集后回读摘要不匹配")
    else:
        need(canonical(get(root/"complete.json")) == canonical(seal(root, previous)), "套组封存摘要错误")
    station.watch()
    return dict(item=p["item"], tier=p["tier_mm"], seen=verifier.seen, chain=previous), tuple(data)


def native_views(root, station):
    """Immutable 4 x 8 VGA arrays, [empty, pose1, pose2, pose3]. No labels, yaws or receipt."""
    return audit(root, station, retain=True)[1]


def review(parent, station):
    need(parent == DATA and parent.resolve() == parent and station.tag["scope"] == LIVE,
         "只复核当前机器 OSC9 目录")
    totals = {k: 0 for k in form.TIERS}
    seen, ids = set(), set()
    failures = 0
    for path in sorted(parent.glob("set_*")):
        try:
            report, _ = audit(path, station)
            need(seen.isdisjoint(report["seen"]), "与其他拍摄套组重复使用曝光")
            seen.update(report["seen"])
            ids.add((report["tier"], report["item"].casefold()))
            totals[report["tier"]] += 1
        except (ValueError, OSError, TypeError, IndexError, KeyError, OverflowError,
                RuntimeError, struct.error) as exc:
            print("待复核", path.name, exc)
            failures += 1
    for k, n in totals.items():
        print(f"{k/1000:g} m　{n} 套　{sum(t == k for t, _ in ids)} 个不同实物代号")
    print(f"有效 {sum(totals.values())} 套，每套 1 空场 + 3 姿态，待复核 {failures} 套。")
    need(sum(totals.values()), "尚无已通过完整性复核的本机原生套组")
    need(not failures, "仍有未完整或不属于当前注册的套组，请保留原件单独检查")
