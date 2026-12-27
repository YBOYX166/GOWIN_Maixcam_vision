"""Offline OSH4 control codec. No serial, file, or network I/O."""
from __future__ import annotations

import ipaddress
import struct
from zlib import crc32

OPS = {"status": 0, "raw": 1, "live": 2, "history": 3, "stop": 4}
CODES = ("ok", "wrong_profile", "bad_session", "not_ready", "busy", "repeat", "bad_op")
REQUEST = struct.Struct(">4sBBHI")
REPLY = struct.Struct(">4sBBBBIIIIHHBBBBII")
REPLY_SIZE = REPLY.size + 4


def request(session_id: int, op: str = "raw") -> bytes:
    """Encode one 115200 8N1 request. Use request(0, 'status') for reads."""
    if op not in OPS or type(session_id) is not int or not 0 <= session_id <= 0xFFFFFFFF:
        raise ValueError("unknown command or session out of range")
    if (session_id == 0) != (op == "status"):
        raise ValueError("only a query has session zero")
    body = REQUEST.pack(b"OHC4", OPS[op], 1, 0, session_id)
    return body + struct.pack(">I", crc32(body))


def reply(data: bytes) -> dict:
    """Validate a complete 44-byte reply, returning the board snapshot."""
    if len(data) != REPLY_SIZE or crc32(data[:-4]) != int.from_bytes(data[-4:], "big"):
        raise ValueError("length or CRC")
    (magic, op, code, profile, flags, session, epoch, calib, ip, port,
     ddr, history, captured, replayed, fault, issued, batches) = REPLY.unpack(data[:-4])
    if (magic != b"OHA4" or code >= len(CODES) or profile not in (1, 2, 3)
            or op not in OPS.values() or not epoch or not port or not ip
            or (calib == 0) != (profile != 2) or ddr > 4095 or history > 15
            or captured > 8 or replayed > captured or (replayed and captured != 8)):
        raise ValueError("invalid protocol fields")
    return {
        "op": next(key for key, value in OPS.items() if value == op),
        "accepted": code == 0, "code": CODES[code],
        "profile": ("", "raw", "metric", "candidate")[profile], "session_id": session,
        "cfg_epoch": epoch, "calib_id": calib,
        "source_ip": str(ipaddress.IPv4Address(ip)), "port": port,
        "ddr_errors": ddr, "history_fault": history, "fault": fault,
        "captured": captured, "replayed": replayed,
        "issued": issued, "completed_batches": batches,
        **{k: bool(flags & (1 << n)) for n, k in enumerate(
            ("available", "link", "sensor", "busy", "grid_ready", "live", "done", "swap"))},
    }


def grid_request() -> bytes:
    """Read-only query. Neither starts capture nor changes the installed grid."""
    body = REQUEST.pack(b"OHC4", 5, 1, 0, 0)
    return body + struct.pack(">I", crc32(body))


def grid_reply(data: bytes) -> dict:
    """Parse a hardware receipt. Physical review must still bind the build."""
    if len(data) != REPLY_SIZE or crc32(data[:-4]) != int.from_bytes(data[-4:], "big"):
        raise ValueError("grid reply length or CRC")
    (magic, version, mode, profile, flags, build, epoch, cid, measured,
     length, chunks, ip, port) = struct.unpack(">4sBBBBIIIIIIII", data[:-4])
    installed, fault = bool(flags & 1), bool(flags & 2)
    if (magic != b"OHG4" or version != 1 or mode > 3 or profile not in (1, 2, 3)
            or flags > 7 or not 1 <= epoch <= 65535 or not 1 <= port <= 65535 or not ip
            or not build or (cid == 0) != (profile != 2) or length > 29808 or chunks > 30
            or (installed and (length != 29808 or chunks != 30 or fault))
            or (profile == 1 and (installed or measured or length or chunks))):
        raise ValueError("grid hardware fields")
    return dict(profile=("", "raw", "metric", "candidate")[profile], installed=installed,
                fault=fault, sensor_mode=mode, swap=bool(flags & 4), cfg_epoch=epoch,
                calib_id=cid, measured_crc32=measured, node_bytes=length,
                acked_chunks=chunks, source_ip=str(ipaddress.IPv4Address(ip)),
                port=port, build_id=build)
