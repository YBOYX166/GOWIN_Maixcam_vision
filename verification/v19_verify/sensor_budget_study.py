"""Guard42 DVP timing sensitivity and packet cadence, arithmetic only.

No RTL loads or edits. Optional --placed reads two digest-pinned PDS text
reports. Reported setup and hold are requirements at pins, never IO slack.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import json
import re

SENSOR, MAIN, TX = 78_400_000, 27_000_000, 125_000_000
HTS, VTS, HEIGHT = 1896, 984, 480
PACKETS, INTERVAL, BYTES = 1067, 2592, 1490
FIXED = {
    "osr3_guard42_20261226_203545_327245_s1":
        "627a1e80843c1ed4b19c32859b800c628c0a1a148715c62f614803c83bf57a2f",
    "osr3_guard42_20261227_032309_436737_s1":
        "8e70b18034bf056365d0be4156dc86b1144773517396243bdfc69da7dd8c966a",
}


def mode(goal):
    """Current ratio: one active HREF period spans two HTS counts."""
    if type(goal) is not int or goal not in (42, 44, 45, 46):
        raise ValueError("unknown study point")
    hts = HTS if goal == 42 else SENSOR // (VTS * goal)
    row = F(2 * hts, SENSOR)
    frame = F(hts * VTS, SENSOR)
    active = HEIGHT * row
    stream = F(PACKETS * INTERVAL, TX)
    return dict(
        target=goal, hts=hts, vts=VTS, fps=float(1 / frame),
        max_vts_at_original_hts=SENSOR // (HTS * goal),
        max_hts_zero_vertical_blank=SENSOR // (2 * HEIGHT * goal),
        line_ticks27=float(row * MAIN), half_frame_ticks27=float(frame * MAIN / 2),
        wait_limit_in_rows=float(18500 / (row * MAIN)),
        shutter_ms=float(F(hts * (VTS - 4) * 1000, SENSOR)),
        mains50_codes=float(F(SENSOR, hts * 100)),
        mains60_codes=float(F(SENSOR, hts * 120)),
        wire_mbps=float(F(PACKETS * BYTES * 8, 1_000_000) / frame),
        tx_ticks_per_packet_frame=(frame * TX) // PACKETS,
        tx_ticks_per_packet_active=(active * TX) // PACKETS,
        tx_mean_reserve_us=float((frame - stream) * 1_000_000),
        # Hypothesis of uniform arrivals over 480 HREF intervals. This
        # deliberately excludes pipeline drain and tail release variability.
        active_excess_packets=float(max(0, PACKETS - active * TX / INTERVAL)),
    )


def headroom(setup, hold, *, hz=SENSOR, low=F(1, 2)):
    """Signed residual budgets (ns) for hypothetical falling launch.

    Setup: residual must cover tCO_max + route_max + Usetup.
    Hold: residual must cover Uhold - tCO_min - route_min.
    A duty sweep is sensitivity only; use separate worst high/low for STA.
    """
    if hz <= 0 or not 0 < low < 1:
        raise ValueError("clock")
    cycle = F(10**9, hz)
    return (float(cycle * low - setup), float(cycle * (1 - low) - hold))


def pads(lines):
    """Parse both eyes × 10 ports × both corners of the specific PDS layout."""
    entries = {}
    for line in lines:
        tokens = line.split()
        if len(tokens) < 2 or tokens[0] not in ("cam1_pclk", "cam2_pclk"):
            continue
        if not re.match(r"cam[12]_(?:data|href|vsync)", tokens[1]):
            continue
        if len(tokens) != 8:
            raise ValueError("unexpected pad report layout")
        clock, port, setup, edge1, corner, hold, edge2, other = tokens
        if (edge1 != "(r)" or edge2 != "(r)" or corner != other
                or clock[:4] != port[:4] or corner not in ("SLOW", "FAST")
                or not re.fullmatch(r"cam[12]_(?:data\[[0-7]\]|href|vsync)", port)):
            raise ValueError("unexpected pad identity, corner or edge")
        key = port, corner
        if key in entries:
            raise ValueError("duplicate pad")
        entries[key] = F(setup), F(hold)
    if len(entries) != 40:
        raise ValueError("incomplete pad report")
    return entries


def limits(entries):
    out = {}
    for eye in ("cam1", "cam2"):
        for corner in ("SLOW", "FAST"):
            for kind in ("data", "href", "vsync"):
                selected = [(p, v) for (p, c), v in entries.items()
                            if c == corner and p.startswith(eye + "_" + kind)]
                s, h = (max(selected, key=lambda item: item[1][i]) for i in range(2))
                setup, hold = s[1][0], h[1][1]
                out[f"{eye}_{kind}_{corner}"] = dict(
                    setup_port=s[0], setup_ns=float(setup),
                    hold_port=h[0], hold_ns=float(hold),
                    assumed_half_cycle_budgets_ns=headroom(setup, hold))
    return out


def placed():
    root = Path(__file__).resolve().parents[2] / ".sim_out/v19"
    reports = {}
    for build, digest in FIXED.items():
        path = root / build / "prj_tasks/pnr_1/report_timing/contest_board_v9.rtr"
        if path.stat().st_size > 2_000_000:
            raise ValueError("unexpected report size")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"report changed: {build}")
        entries = pads(raw.decode("utf-8", errors="replace").splitlines())
        reports[build] = dict(sha256=digest, limits=limits(entries))
    return reports


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--placed", action="store_true", help="both local historical .rtr files required")
    args = parser.parse_args()
    result = dict(external_timing_verified=False, sensor_setting_qualified=False,
                  arithmetic_only=True, modes=[mode(g) for g in (42, 44, 45, 46)])
    if args.placed:
        result["reports"] = placed()
    print(json.dumps(result, indent=2, allow_nan=False))
