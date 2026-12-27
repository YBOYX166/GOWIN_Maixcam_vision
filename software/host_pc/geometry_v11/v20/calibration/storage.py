"""Local, append-only corner receipts for one fixed 20-pose protocol."""
from pathlib import Path
import re

from .observations import SLOTS, decode, encode, need, unique


ROOT = Path(__file__).resolve().parents[5]
BASE = ROOT / ".sim_out" / "v20" / "geometry" / "calibration"


def folder(run):
    need(type(run) is str and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}", run),
         "invalid_run_name")
    directory = BASE / run
    need(directory == directory.resolve(), "redirected_run")
    return directory


def load(run, card, *, simulated):
    directory = folder(run)
    files = sorted(directory.glob("pose*.json"))
    need(len(files) <= SLOTS, "extra_records")
    rows = []
    for index, path in enumerate(files, 1):
        need(path == directory / f"pose{index:02d}.json" and path == path.resolve() and
             path.is_file() and path.stat().st_size < 32000, "missing_or_redirected_pose")
        row = decode(path.read_bytes(), card, run, index, simulated=simulated)
        unique(rows, row)
        rows.append(row)
    return tuple(rows)


def append(run, card, row, *, simulated):
    directory = folder(run)
    old = load(run, card, simulated=simulated)
    need(len(old) < SLOTS, "protocol_complete")
    unique(old, row)
    slot = len(old) + 1
    data = encode(row, card, run, slot, simulated=simulated)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"pose{slot:02d}.json").open("xb") as output:
        output.write(data)
    return slot
