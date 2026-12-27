"""All hardware operations require the collect verb and an explicit per-pose prompt."""
import argparse
import json
import sys

from . import binding, bound_review, field
from .observations import Card


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest="op", required=True)
    for name in ("progress", "collect", "fit", "check"):
        p = operations.add_parser(name)
        p.add_argument("run")
        if name != "check":
            p.add_argument("--width-mm", required=True, type=float)
            p.add_argument("--height-mm", required=True, type=float)
        if name == "collect":
            p.add_argument("--nic", required=True)
            p.add_argument("--board", default="192.168.77.2")
            p.add_argument("--port", required=True)
            p.add_argument("--sensor-mode", choices=range(4), required=True, type=int)
            p.add_argument("--raw-recipe-sha256", required=True)
            p.add_argument("--swap", action="store_true")
            p.add_argument("--count", type=int, default=1)
        if name == "check":
            p.add_argument("--training-sha256", required=True)
    args = parser.parse_args()
    if args.op == "check":
        receipt = bound_review.evaluate(args.run, args.training_sha256, simulated=False)
        data = json.loads(receipt.body)
        print(json.dumps(data["validation"], ensure_ascii=False))
        print("候选参数尚未取得实板审核。review_sha256", receipt.digest)
        return
    card = Card(args.width_mm, args.height_mm)
    if args.op == "collect":
        pin = binding.Pin(args.sensor_mode, args.raw_recipe_sha256)
        print(f"本次核验 MODE {pin.mode} {pin.format}，RAW 构建 {pin.recipe_sha256[:8]}。")
        field.collect(args.run, card, local_ip=args.nic, board_ip=args.board, swap=args.swap,
                      port_name=args.port.upper(), count=args.count, pin=pin)
    if args.op == "progress":
        poses, proof = binding.records(args.run, card, simulated=False)
        if proof:
            print(f"已绑定 MODE {proof.pin.mode} {proof.pin.format}，RAW 构建 {proof.pin.recipe_sha256[:8]}。")
        print(f"仅校验本地记录。已保存 {len(poses)}/20 个独立姿态。")
        print(field.survey(poses))
    if args.op == "fit":
        print("training_sha256", bound_review.train(args.run, card, simulated=False))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, EOFError, KeyboardInterrupt) as exc:
        print("本次已停止，不会自动重试。", str(exc), file=sys.stderr)
        sys.exit(1)
