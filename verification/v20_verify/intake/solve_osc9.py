"""Read-only local CLI. A captured set is never a station, credential or camera."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"verification/teammate_field_kit/v20/osc9"))
import osc9_registry as registry
from osc9_native import eye_hashes
from osc9_store import native_views, PATTERN
from osc9_registry import LIVE, need, measure, cv2
import osc9_geometry as geometry

FAILURES = (ValueError, KeyError, IndexError, TypeError, RuntimeError, OSError, OverflowError,
            ImportError, struct.error, subprocess.SubprocessError, cv2.error)


def packages(name):
    base = registry.DATA
    need(base.resolve(strict=True) == base and base.is_dir(), "no_local_collections")
    if name is not None:
        need(PATTERN.fullmatch(name), "bad_set_identifier")
        candidates = [base/name]
    else:
        candidates = sorted(p for p in base.glob("set_*") if PATTERN.fullmatch(p.name))
    need(len(candidates) > 0, "no_local_collections")
    return candidates


def predict(path, station, seen):
    """VGA image planes and six certified camera numbers are the only solver inputs."""
    tag = station.tag
    need(tag["scope"] == LIVE and tag["transport"] == "OSC9" and tag["epoch"] == 99
         and tag["capture_class"] == 42 and tag["frac"] == 6, "unverified_station")
    cam = measure.camera(station.geom)
    need(cam == tag["camera"], "different_camera")
    views = native_views(path, station)
    keys = {k for group in views for f in group for k in eye_hashes(f)}
    need(len(keys) == 64 and keys.isdisjoint(seen), "repeated_exposure")
    seen.update(keys)
    cv2.setRNGSeed(0)
    result = geometry.solve(views, cam)
    station.watch()
    return result


def evaluate(paths, station):
    results, seen = [], set()
    for i, path in enumerate(paths, 1):
        try:
            result = predict(path, station, seen)
        except FAILURES as exc:
            token = geometry.failure(exc)
            reason = token if token in HINTS else "invalid_collection"
            result = dict(reason=reason, poses=[], common=None, accuracy_verified=False)
        # Local ordinal and a short reference belong only to presentation.
        results.append(dict(result, number=i, ref=path.name[:12]))
    station.watch()
    return results


HINTS = {
    "invalid_collection": "未通过原件、时序或依赖复核。先用 09 检查，不拼接或改名。",
    "different_camera": "相机不符，停止测量。",
    "unverified_station": "本机未通过 E99 OSC9 42 档验证。",
    "repeated_exposure": "检测到被重复使用的单眼曝光。",
    "invalid_camera": "本机标定参数不完整。",
    "no_verified_reference": "空场未通过，三组暂停。",
    "carton_in_empty_reference": "空场中也识别到立体物体，核对空场。",
    "other_view": "支撑面与空场不符。",
    "no_compatible_background": "双眼背景匹配不足或机位改变。",
    "no_new_native_object": "两眼与原生视差未能共同确认新增目标。",
    "camera_moved": "机位与空场偏移过大。",
    "few_observations": "可用原生深度点过少。",
    "missing_views": "表面或轮廓证据不足，无法测全三边。",
    "occluding_layer": "有更近的物体遮挡箱体。",
    "side_reaches_border": "物体延伸到画面边缘。",
    "unconfirmed_planes": "有效原生深度未覆盖可见面。",
    "depth_conflict": "可见面与当前原生视差冲突。",
    "incomplete_views": "有姿态未通过，只保留通过的独立测量。",
    "different_shapes": "不同姿态三边差异过大。",
    "repeat_bearing": "独立观察角不足，未获得三个不同视角。",
    "different_vertical": "竖直方向变化过大。",
    "competing_models": "独立外廓解和初次测量的形状或视向不符。",
    "pivot_moved": "旋转中心可能挪位。",
    "inconsistent_reprojection": "合并尺寸与原始双眼几何冲突。"
}


def explain(reason):
    return HINTS.get(reason, "几何证据不足，保留诊断。")+" ["+reason+"]"


def size(row):
    return " × ".join(f"{x:.1f}" for x in row["dims_mm"])+f" mm，体积 {row['volume_cm3']:.1f} cm³"


def human(report):
    print("本机开发组 · OSC9 原生 Q6 · 离线几何复核")
    print("距离为双目中点到箱心的直线距离。三边为底长、底宽、竖高。角度为光学估计的绝对观察角。")
    for row in report:
        print(f"\n第 {row['number']} 套　{row['ref']}…")
        if not row.get("reference_ok"):
            print("整套不可测　"+explain(row["reason"]))
            continue
        if "first_pass" in row:
            print("首轮三次读数不能共同重投影。以下为三组独立外廓重建，原读数可用 --json 核查。")
        for i, p in enumerate(row["poses"], 1):
            if not p["ok"]:
                print(f"  姿态 {i} 不可测　"+explain(p["reason"]))
                continue
            print(f"  姿态 {i}　距离 {p['range_mm']:.1f} mm，观察角 {p['bearing_deg']:.1f}°，"
                  +size(p)+f"　{p['method']} / {p['route']}")
        common = row["common"]
        if common is None:
            print("无法合并　"+explain(row["reason"]))
            if "independent_rejection" in row:
                print("独立外廓重建也未通过　"+explain(row["independent_rejection"]))
        else:
            spread = " / ".join(f"{a:.2f}%" for a in common["spread_pct"])
            print("三次共同尺寸　"+size(common))
            print(f"三边相对跨度　{spread}，最大重投影移动 {max(common['reprojection_px']):.2f} px")
    print("\n共同尺寸只反映同一实物三次复测。跨度不代表真值误差，不提供合并距离。")


def main(argv=None):
    parser = argparse.ArgumentParser(description="已注册工位的 OSC9 本地开发包离线三视角复核，无拍摄或写入")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--set", metavar="set_…", help="只读一套，填完整目录名，不填路径")
    mode.add_argument("--all", action="store_true", help="按套复核本机 OSC9 开发采集目录")
    parser.add_argument("--json", action="store_true", help="将数值和诊断仅输出到终端")
    args = parser.parse_args(argv)
    try:
        paths = packages(args.set)
        station = registry.registered()
        report = evaluate(paths, station)
    except FAILURES as exc:
        error = dict(reason="registration_or_collection_unavailable", exception=type(exc).__name__,
                     common=None, accuracy_verified=False)
        if args.json:
            print(json.dumps(error, ensure_ascii=False))
        else:
            print("无法确认已注册的本机 OSC9 42 档或本地开发目录。请在同一工位运行 09。", error["exception"])
        return 2
    if args.json:
        print(json.dumps(report, allow_nan=False, ensure_ascii=False))
    else:
        human(report)
    if any(not r["poses"] for r in report):
        return 2
    return 0 if all(r["common"] is not None for r in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
