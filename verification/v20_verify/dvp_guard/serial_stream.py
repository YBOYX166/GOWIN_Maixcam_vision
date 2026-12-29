"""Offline UART framing. Feed arbitrary bytes with push(), then call finish().

No port, query, command, log or file API. Output consists of aggregate integer
counters and optional per-C2 scalar rows from events(). A539 lacks a CRC.
An observed counter change corroborates an event, never qualifies a frame.
Use the existing station-selected camera decoder for extended-gain C1.

Counts exclude ambiguous edges across corruption, resets, stale16 changes
and conflicting A539 values. A sticky overrun means event coverage is unknown.
In events(), lost_delta is -1 for a missing neighbor, -2 for an ambiguous
edge and -3 for a step above two. For delayed new_pair the following edge
accounts for both losses. Ignore conflicted rows for causal analysis.
"""
from collections import Counter
from pathlib import Path
import sys

if __package__:
    from .decode import decode as decode_c2
else:
    from decode import decode as decode_c2

# These legacy protocol modules use only the standard library. Do not import
# panel_watch or selection here, as those pull in the live workstation.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
try:
    from software.host_pc.geometry_v10 import camera_status, region_status
    from verification.v11_verify import hdmi_guard_port
finally:
    sys.path.pop(0)

MASK = 0xffffffff
PROTECTED = (0x3b, 0x4d, 0x4e, 0x5f)


class SerialStream:
    def __init__(self, camera_decoder=camera_status.decode, *, max_ids=32768):
        if type(max_ids) is not int or not 1 <= max_ids <= 65536:
            raise ValueError("ID capacity")
        self._camera = camera_decoder
        self._limit = max_ids
        self._buf = bytearray()
        self._shield = self._segment = 0
        self._count = Counter(dict.fromkeys((
            "a539", "c1", "d1", "c2", "panel_status", "overrun_seen", "observed_lost",
            "matched_lost", "matched_c2", "unmatched_c2", "conflicted_c2", "uncertain_edges",
            "bad_crc", "bad_payload", "discarded_bytes",
        ), 0))
        self._records = {name: {} for name in ("a539", "c1", "d1", "c2")}
        self._conflict = set()
        self._done = False

    def push(self, block):
        if self._done:
            raise ValueError("stream already finished")
        data = memoryview(block).cast("B")
        for start in range(0, len(data), 4096):
            self._buf.extend(data[start:start + 4096])
            self._drain(False)

    def _note(self, kind, fid, value):
        records = self._records[kind]
        self._count[kind] += 1
        if fid in records:
            if records[fid][1] == value:
                self._count[kind + "_duplicate"] += 1
            else:
                self._count[kind + "_conflict"] += 1
                self._conflict.add((kind, fid))
            return
        if len(records) >= self._limit:
            raise OverflowError("ID capacity exceeded")
        if records and ((fid - next(reversed(records))) & MASK) > MASK // 2:
            self._count[kind + "_reversed"] += 1
            self._segment += 1
        records[fid] = self._segment, value

    def _accept(self, kind, raw):
        if kind == 0x39:
            s = camera_status.legacy(raw)
            self._note("a539", s["pair"], (s["lost32"], s["stale16"], s["dt_cyc"],
                                            s["dline"], s["led"], raw[3]))
        elif kind == 0x3b:
            self._count["echo"] += 1
        elif kind == 0x5f:
            # Offline recognition only. No outstanding ticket can be verified.
            hdmi_guard_port.decode(raw, 0, int.from_bytes(raw[3:5], "little"))
            self._count["panel_status"] += 1
        elif kind == 0x4e:
            r = region_status.decode(raw)
            if not r["ok"] or r["epoch"] != 99:
                raise ValueError("unusable D1")
            self._note("d1", r["pair"], int.from_bytes(raw[22:], "little"))
        elif raw[21] == 0xc2:
            event = decode_c2(raw)
            fields = int.from_bytes(raw[:22], "little")
            cause, core = (fields >> 132) & 65535, (fields >> 148) & 65535
            left, right = (fields >> 48) & MASK, (fields >> 80) & MASK
            if not (cause & 31) or (not (cause & 32) and left) or (not (cause & 64) and right):
                raise ValueError("inconsistent C2 cause or vacant-eye tag")
            self._note("c2", event["id"], (event["x"], event["y"], cause, core,
                                            left, right, int(event["overrun"])))
            self._count["overrun_seen"] |= int(event["overrun"])
        elif raw[21] in (0xc0, 0xc1):
            r = self._camera(raw)
            if r["kind"] == "waiting":
                self._count["waiting"] += 1
            elif r["kind"] == "commit" and not r["loc_errors"]:
                self._note("c1", r["pair"], int.from_bytes(raw[22:], "little"))
            else:
                raise ValueError("unusable C1")
        else:
            raise ValueError("unknown camera subtype")

    def _drain(self, final):
        data = self._buf
        pos = 0
        while pos < len(data):
            if data[pos] == 0xa5 and len(data) == pos + 1:
                break
            k = data[pos + 1] if data[pos] == 0xa5 else None
            if k in PROTECTED:
                if len(data) - pos < 24:
                    break
                raw = bytes(data[pos:pos + 24])
                if not camera_status.crc_ok(raw):
                    self._count["bad_crc"] += 1
                    # Rescan for protected frames after a torn packet, but
                    # never invent an unprotected A539 inside its bad body.
                    self._shield = 23
                    self._segment += 1
                    pos += 1
                    continue
                try:
                    self._accept(k, raw)
                except ValueError:
                    self._count["bad_payload"] += 1
                    self._segment += 1
                pos += 24  # Valid CRC seals the whole record, even for unknown revisions.
                self._shield = 0
                continue
            if k == 0x39 and not self._shield:
                if len(data) - pos < 20:
                    break
                # Prefer a protected record overlapping a truncated A539.
                # Delay the decision across chunks, even for a split A5 prefix.
                nested = False
                for j in range(pos + 2, pos + 20):
                    if data[j] != 0xa5:
                        continue
                    if j + 1 < len(data) and data[j + 1] not in PROTECTED:
                        continue
                    if j + 24 > len(data):
                        if not final:
                            del data[:pos]
                            return
                    elif camera_status.crc_ok(data[j:j + 24]):
                        nested = True
                        break
                if not nested:
                    try:
                        self._accept(k, bytes(data[pos:pos + 20]))
                    except ValueError:
                        self._count["bad_a539"] += 1
                    else:
                        pos += 20
                        continue
            self._count["discarded_bytes"] += 1
            self._segment += 1
            self._shield = max(0, self._shield - 1)
            pos += 1
        del data[:pos]

    def _edge(self, fid):
        nxt = (fid + 1) & MASK
        a = self._records["a539"]
        if fid not in a or nxt not in a:
            return -1
        s, left = a[fid]
        t, right = a[nxt]
        if (s != t or ("a539", fid) in self._conflict or ("a539", nxt) in self._conflict
                or (right[1] - left[1]) & 65535):
            return -2
        delta = (right[0] - left[0]) & MASK
        return delta if delta <= 2 else -3

    def events(self):
        """Unique C2 IDs. Negative deltas mean missing, ambiguous or implausible."""
        if not self._done:
            raise ValueError("finish the stream before inspecting events")
        records = self._records
        for fid, (segment, event) in records["c2"].items():
            x, y, cause, core, left, right, overrun = event
            nxt = (fid + 1) & MASK
            delta = self._edge(fid)
            interrupted = bool(cause & 4)
            conflict = (("c2", fid) in self._conflict or fid in records["c1"] or fid in records["d1"]
                        or (interrupted and any(nxt in records[k] for k in ("c1", "d1", "c2"))))
            if delta >= 0 and records["a539"][fid][0] != segment:
                delta = -2
            # The arrival of a new ticket cancels one active frame and
            # rejects the incoming one. The counter may update after A539.
            delayed = interrupted and delta == 0 and self._edge(nxt) == 2
            matched = not conflict and (delta == 1 + interrupted or delayed)
            row = dict(id=fid, x=x, y=y, cause=cause, core=core, overrun=overrun,
                       lost_delta=delta, conflict=int(conflict), matched=int(matched),
                       delayed=int(matched and delayed))
            for name, detail, valid in (("left", left, cause & 32), ("right", right, cause & 64)):
                if valid:
                    row[name + "_bytes"] = detail & 4095
                    row[name + "_row"] = (detail >> 12) & 1023
                    row[name + "_href"] = (detail >> 22) & 3
                    row[name + "_reasons"] = detail >> 24
            yield row

    def finish(self):
        if not self._done:
            self._drain(True)
            self._count["partial_bytes"] = len(self._buf)
            self._buf.clear()
            self._done = True
        result = self._count.copy()
        result["c2_unique"] = len(self._records["c2"])
        for fid in self._records["a539"]:
            delta = self._edge(fid)
            if delta >= 0:
                result["adjacent_edges"] += 1
                result["observed_lost"] += delta
            elif delta != -1:
                result["uncertain_edges"] += 1
        for row in self.events():
            if row["matched"]:
                result["matched_c2"] += 1
                result["matched_lost"] += 1 + bool(row["cause"] & 4)
                result["delayed_new_pair"] += row["delayed"]
            else:
                result["unmatched_c2"] += 1
            if row["conflict"]:
                result["conflicted_c2"] += 1
        result["unmatched_lost"] = result["observed_lost"] - result["matched_lost"]
        return dict(result)
