"""Opt-in DIM42 telemetry. There is no auto-detection from a serial packet.

The original 248 ceiling remains in the normal parser. Accept the additional
single operating point only in a station tied to a qualified Dim42 binding.
A C0 record remains a diagnostic, regardless of what gain it carries.
"""
from pathlib import Path
import re
import struct

from dev_roll import require
from dev_pixels import sha
from geometry_v10 import camera_status as camera, region_status as regions

PATTERN = r"dim42_[0-9]{8}_[0-9]{6}_[0-9]{6}_s1"
STEP = (15680, 372)


def identity():
    return dict(firmware="OSR2_DIM42", extra_step=list(STEP),
                parser=sha(Path(__file__)), camera=sha(Path(camera.__file__)),
                regions=sha(Path(regions.__file__)))


def enabled(binding):
    """Check an already authenticated trial or a sealed station header."""
    if not binding:
        return False
    selected = re.fullmatch(PATTERN, binding.get("run", "")) is not None
    if selected:
        require(binding.get("transport") == "OSR2" and binding.get("capture_class") == 42
                and binding.get("epoch") == 99 and binding.get("dim_camera") == identity()
                and not any(k in binding for k in ("host_bridge", "witness")),
                "Dim42 camera not bound to this OSR2 build")
    else:
        require("dim_camera" not in binding and not binding.get("run", "").startswith("dim42"),
                "unexpected extended gain policy")
    return selected


def permitted(e, g, extended):
    return 16 <= e <= 15680 and (16 <= g <= 248 or (extended and (e, g) == STEP))


def decode(raw):
    if len(raw) != 24 or raw[:2] != b"\xa5\x4d" or not camera.crc_ok(raw):
        raise ValueError("invalid camera packet")
    fid, word = struct.unpack_from("<II", raw, 2)
    e, g = word & 0xfffff, (word >> 20) & 1023
    if raw[21] != 0xc1 or (e, g) != STEP:
        return camera.decode(raw)
    if word >> 30 != 3:
        raise ValueError("extended gain without optical verification and VTS lock")
    l, r, sl, sr = struct.unpack_from("<HHBB", raw, 10)
    fg = int.from_bytes(raw[16:19], "little")
    if max(l, r)>255*192 or max(sl, sr)>192 or (fg & 0xfffff)>640*480:
        raise ValueError("implausible exposure counters")
    # Do not repair errors, invent saturation, or edit the reported decision.
    # A valid C1 with a locator error is counted by the original audit.
    return dict(pair=fid, exposure_q4=e, gain_code=g, exposure_lines=e/16,
                verified=True, vts_lock=True, kind="commit", y_l=l/192, y_r=r/192,
                saturated_l=sl/192, saturated_r=sr/192, fg_pixels=fg & 0xfffff,
                loc_errors=fg >> 20, changes=raw[19], decision=raw[20])


class Parser(regions.Parser):
    """Keep A539/A53B, D1, record resynchronization and counters identical."""
    def push(self, data):
        self.buf.extend(data)
        rows = []
        while len(self.buf) >= 2:
            kind = self.buf[1]
            if self.buf[0] != 0xa5 or kind not in (0x39, 0x3b, 0x4d, 0x4e):
                self.counters["discard"] += 1
                del self.buf[0]
                continue
            size = 20 if kind == 0x39 else 24
            if len(self.buf) < size:
                break
            raw = bytes(self.buf[:size])
            if size == 24 and not camera.crc_ok(raw):
                self.counters["crc_error"] += 1
                del self.buf[0]
                continue
            try:
                if kind == 0x39:
                    row = dict(camera.legacy(raw), kind="status")
                elif kind == 0x4d:
                    row = decode(raw)
                elif kind == 0x4e:
                    row = regions.decode(raw)
                else:
                    self.counters["echo"] += 1
                    del self.buf[:size]
                    continue
            except ValueError:
                self.counters["malformed"] += 1
                del self.buf[0]
                continue
            self.counters[row["kind"]] += 1
            del self.buf[:size]
            rows.append(row)
        return rows


def parser_for(binding):
    return Parser() if enabled(binding) else regions.Parser()
