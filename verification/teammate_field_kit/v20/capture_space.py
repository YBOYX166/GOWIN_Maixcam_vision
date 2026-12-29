"""Read-only storage estimate before field capture. No camera or test imports."""
from pathlib import Path
from shutil import disk_usage
import sys


MIB = 1 << 20
# Per set: 4 stations x (16 images, 2 means, 1 double-width preview)
# or 4 stations x (8 raw frames at 7 bytes/pixel) plus small records.
# Allow for PNG overhead and file allocation. OSV8 can resume a partial set.
BUDGET = {"osv8": (32, "v20"), "osc9": (72, "v20_osc9")}


def estimate(mode, kit, usage=disk_usage):
    budget, folder = BUDGET[mode]
    target = kit/"handoff_logs"/folder
    if target.resolve() != target:
        raise ValueError("采集目录发生重定向，请核对原目录。")
    # Resolve the existing parent without creating an empty logs tree.
    parent = next(x for x in (target, *target.parents) if x.exists())
    free = usage(parent).free//MIB
    if free < 0:
        raise ValueError("磁盘可用量异常。")
    summary = f"{mode.upper()} 采集盘可用 {free:,} MiB，一套含空场和三次停稳，预计需预留 {budget} MiB。"
    if free < budget:
        return summary + " 空间偏少，建议先腾出空间并保留已有原件。"
    if free < 1024+budget:
        return summary + " 拍完后可能不足 1 GiB，留意其他程序同时写盘。"
    return summary


if __name__ == "__main__":
    try:
        print(estimate(sys.argv[1], Path(__file__).resolve().parents[1]))
    except (OSError, ValueError) as error:
        print("未能确认采集盘余量。", error)
