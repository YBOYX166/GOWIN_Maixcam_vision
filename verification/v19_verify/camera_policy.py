"""MIX42 camera dispatch and *additional* live checks after bringup.check.

The camera packet alone never selects a mode. Only a qualified MIX42 trial
with its OSR3 receiver witness may opt into the existing, single DIM42 rung.
The OSR2 verifier and all earlier sensor identities stay byte-for-byte intact.
"""
from collections import Counter
import math
from pathlib import Path
import re

from dev_roll import path, require
from dev_pixels import sha
import dim_receiver as legacy
from dim_receiver import decode, permitted  # Same C1 decoder and single extra pair.
from geometry_v11.studio import cadence
from udp_contest_v9 import CLOCK


PATTERN = r"mix42_[0-9]{8}_[0-9]{6}_[0-9]{6}_s1"
BRIDGE = r"osr3_host_[0-9]{8}_[0-9]{6}_[0-9]{6}\.json"
FIRMWARE = "OSR3_DIM42"
_INGRESS = dict(committed=1, received=1067, fcs=1098, mac_frames=1098, checked_fast=1065,
                raw_bytes=2150400, xyz_slots=12792, rejected_partial=2, checked_partial=2,
                skipped_frame_ids=1, payload_bytes=1519408, physical=False, synthetic=True,
                reversed_complete=True, missing_one_refused=True, different_map_refused=True)


def mix_identity():
    base = legacy.identity()
    require(base["firmware"] == "OSR2_DIM42" and base["extra_step"] == [15680, 372],
            "unexpected source camera policy")
    return dict(base, firmware=FIRMWARE, policy=sha(Path(__file__)))


def host_proof(run, bridge, *, replay):
    """Validate a real OSR3 handoff without aliasing a Guard42 run.

    The witness is a transport proof only. The MIX42 gate and its camera
    evidence must independently bind the particular bitstream and station.
    """
    require(type(run) is str and re.fullmatch(PATTERN, run) and type(replay) is bool
            and type(bridge) is str and re.fullmatch(BRIDGE, bridge), "MIX42 receiver names")
    from osr3_handoff import inspect
    from geometry_v11.v19 import osr3_live
    witness = sha(path(bridge))
    rtl, signed = inspect(bridge, replay=replay)
    require(all(type(rtl.get(k)) is type(v) and rtl[k] == v for k, v in _INGRESS.items())
            and rtl.get("program") == sha(Path(__file__).with_name("osr3_bridge.py")),
            "MIX42 OSR3 ingress evidence")
    current = osr3_live.versions("iocp", "OSR3")
    receiver = sha(Path(osr3_live.__file__))
    require(signed == current and current["transport"] == "OSR3"
            and current["native"]["mode"] == "iocp" and current["native"]["variant"] == "ready3"
            and current["worker"] == receiver and sha(path(bridge)) == witness,
            "MIX42 receiver or witness changed")
    return dict(bridge=bridge, witness=witness, reader=current, receiver=receiver,
                gate=sha(Path(__file__).with_name("qualification.py")))


def _is_mix(binding):
    run = (binding or {}).get("run", "")
    require(type(run) is str, "invalid camera run")
    if re.fullmatch(PATTERN, run):
        return True
    require("mix42" not in run.lower(), "malformed MIX42 identity")
    return False


def _bound_host(binding):
    witness = binding.get("witness")
    require(binding.get("transport") == "OSR3" and binding.get("capture_class") == 42
            and binding.get("epoch") == 99 and binding.get("dim_camera") == mix_identity()
            and type(witness) is str and re.fullmatch(r"[0-9a-f]{64}", witness),
            "MIX42 camera is not bound to this OSR3 station")
    host = host_proof(binding["run"], binding.get("host_bridge"), replay=False)
    require(host["bridge"] == binding["host_bridge"] and witness == host["witness"],
            "MIX42 receiver does not match the qualified witness")
    return host


def enabled(binding):
    if not _is_mix(binding):
        return legacy.enabled(binding)
    _bound_host(binding)
    return True


def identity(binding=None):
    """Keep the original parser descriptor for legacy illumination reports."""
    if _is_mix(binding):
        _bound_host(binding)
        return mix_identity()
    legacy.enabled(binding)
    return legacy.identity()


def parser_for(binding):
    if not _is_mix(binding):
        return legacy.parser_for(binding)
    _bound_host(binding)
    return legacy.Parser()


# Do not count faults twice. bringup.check already owns CRC, metadata,
# point CRC/geometry, phase, CCL and time ordering errors. These additional
# decoder vetoes can occur in discarded frames outside the matched subset.
_ADDITIONAL = ("tail_padding", "reserved_symbol", "invalid_clock", "size",
               "no_metric_profile", "stale_ccl")


def osr3_issues(rows, timing, summary):
    """Pure E99 / class-42 supplement. Does not establish wire eligibility."""
    issues = Counter()
    counts = timing["counts"]
    for key in _ADDITIONAL:
        value = counts.get(key, 0)
        if type(value) is not int or value < 0:
            issues["invalid_decoder_counts"] += 1
        elif value:
            issues[key] = value
    if not rows or any(r.get("cfg_epoch") != 99 for r in rows):
        issues["osr3_epoch"] += 1
    if not rows or not all(cadence.line_ok(r["certificate"]) for r in rows):
        issues["swift_line_period"] += 1
    frames = ticks = 0
    for a, b in zip(rows, rows[1:]):
        # Hardware counters wrap independently. Gaps are measured in exposures,
        # not accepted rows. A stationary or reversed counter is never a gap.
        gap = (b["frame_id"]-a["frame_id"]) & 0xffffffff
        dt = (b["certificate"]["tick"]-a["certificate"]["tick"]) & 0xffffffffffffffff
        if not cadence.interval(dt, gap, 42):
            issues["swift_frame_period"] += 1
        frames += gap
        ticks += dt
    sensor = summary["rate"].get("sensor_hz")
    measured = frames*CLOCK/ticks if ticks else 0.
    if (type(sensor) not in (float, int) or not math.isfinite(sensor)
            or not 41.8 <= sensor <= 42.25 or not 41.8 <= measured <= 42.25):
        issues["swift_sensor_rate"] += 1
    return dict(issues)


def audit(binding, rows, timing, summary):
    """Tighten, never replace, the original proof. Call before sealing it."""
    if not _is_mix(binding):
        return summary
    host = _bound_host(binding)
    require(summary["binding"] == binding, "MIX42 summary binding changed")
    issues = osr3_issues(rows, timing, summary)
    spool = timing["spool"]
    if (spool.get("readers") != host["reader"] or spool.get("format") != "OSR3"
            or spool.get("bytes_per_packet") != 1424):
        issues["osr3_reader"] = 1
    from live_binding import stats
    summary["sensor"].update(capture_class=42, line_r=stats(
        [r["certificate"]["line_r"] for r in rows if "line_r" in r["certificate"]]))
    errors = summary["hardware_errors"]
    for key, value in issues.items():
        errors[key] = max(value, errors.get(key, 0))
    summary["hardware_matches"] = summary["hardware_matches"] is True and not errors
    return summary
