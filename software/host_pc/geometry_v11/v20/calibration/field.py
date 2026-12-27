"""One prompted RAW_ONLY request, one checked burst, one corner record.

The import path is offline. No automatic capture, retry, flash write,
outgoing UDP, driver setting changes, preview or image recording.
"""
from contextlib import closing
import ctypes
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
from ipaddress import IPv4Address
import re
from secrets import randbits
from time import perf_counter, sleep

import numpy as np

from .. import wire
from . import binding as firmware, storage
from .observations import HELD, SLOTS, consume_raw, need

# Target board centre on the native mosaic. Tilt and scale are approximate
# suggestions; the actual optical constraints are measured from the corners.
GUIDE = (
    "左上，稍向左倾", "中央靠近，向右倾", "右下，向下俯",
    "上中，向右倾", "左中偏上，微斜",
    "右上，向后仰", "左下，向下俯", "下中，向左倾",
    "左中，向左倾", "右中偏上，微仰",
    "右中，向左倾", "中央稍远，抬起上沿", "左上稍远，向右倾",
    "右下，向左倾", "左中偏下，微俯",
    "右上，向下俯", "左下，向左倾", "中央较近，向左倾",
    "下中，向右倾", "右中偏下，微斜"
)


def survey(rows):
    """Describe only training poses and their footprint. Holdouts never shape the guide."""
    trained = [r.points for i, r in enumerate(rows, 1) if i not in HELD]
    if not trained:
        return "暂无拟合角点。"
    names = ("左上", "上中", "右上", "左中", "中央", "右中", "左下", "下中", "右下")
    lines = []
    for eye, views in zip(("左", "右"), np.stack(trained, axis=1), strict=True):
        center = views.mean(1) / [wire.WIDTH, wire.HEIGHT]
        bx, by = np.digitize(center, [.40, .60]).T
        cells = set(bx + 3*by)
        extent = np.ptp(views.reshape(-1, 2), axis=0) / [wire.WIDTH, wire.HEIGHT]
        widths = np.linalg.norm(views[:, 8] - views[:, 0], axis=1)
        missing = "、".join(names[i] for i in (0, 2, 4, 6, 8) if i not in cells)
        progress = "还缺" + missing if missing else "四角和中央已齐"
        lines.append(f"{eye}眼 {len(cells)}/9 区，{progress}。"
                     f"角点跨度 {extent[0]:.0%} × {extent[1]:.0%}，"
                     f"近远宽度比 {widths.max()/widths.min():.2f}。")
    return "\n".join(lines)


@lru_cache(maxsize=1)
def codec():
    path = storage.ROOT / "verification/v20_verify/combo/command.py"
    need(path.resolve() == path and path.is_file(), "missing_osh4_command_codec")
    spec = spec_from_file_location("pg200_raw_request", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exchange(port, query):
    control = codec()
    op = "raw" if query else "status"
    port.write(control.request(query, op=op))
    data = bytearray()
    deadline = perf_counter() + .50
    while len(data) < control.REPLY_SIZE and perf_counter() < deadline:
        data.extend(port.read(control.REPLY_SIZE - len(data)))
    result = control.reply(bytes(data))
    need(result["op"] == op and result["accepted"], "control_" + result["code"])
    return result


def check_status(result, binding):
    need(result["profile"] == "raw" and result["calib_id"] == 0 and
         result["cfg_epoch"] == binding.cfg_epoch and result["swap"] is binding.swap and
         (result["source_ip"], result["port"]) == binding.peer, "wrong_raw_firmware")
    need(result["link"] and result["sensor"] and result["grid_ready"] and not result["live"]
         and not any(result[k] for k in ("ddr_errors", "history_fault", "fault")),
         "board_not_ready")


def request_burst(port, binding, receive):
    """Called only after the human has explicitly armed this one shot."""
    need(type(binding) is wire.RawProfile and binding.cfg_epoch == 1, "raw_only_required")
    before = exchange(port, 0)
    check_status(before, binding)
    need(before["available"] and not before["busy"] and before["session_id"] != binding.session_id,
         "busy_or_duplicate_request")
    ack = exchange(port, binding.session_id)
    check_status(ack, binding)
    need(ack["session_id"] == binding.session_id and ack["busy"], "missing_capture_ack")
    pairs = receive()
    need(len(pairs) == 8, "incomplete_pair_sequence")
    until = perf_counter() + 1.
    while True:
        after = exchange(port, 0)
        check_status(after, binding)
        need(after["session_id"] == binding.session_id, "wrong_session")
        if after["done"] and not after["busy"]:
            break
        need(perf_counter() < until, "no_replay_completion")
        sleep(.02)
    need(after["captured"] == after["replayed"] == 8 and
         wire.forward(before["completed_batches"], after["completed_batches"]) == 1,
         "incomplete_or_extra_batch")
    return pairs


class _LocalPort:
    """Local Win32 COM only. The V20 control word uses 115200 8N1."""
    def __init__(self, name):
        from ctypes import wintypes
        from serial_win32 import Win32Serial
        self.write_file = ctypes.WinDLL("kernel32", use_last_error=True).WriteFile
        self.write_file.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                    ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        self.write_file.restype = wintypes.BOOL
        self.dword = wintypes.DWORD
        self.device = Win32Serial(name, 115200, timeout_ms=30)
        self.read = self.device.read

    def close(self):
        self.device.close()

    def write(self, data):
        n = self.dword()
        if not self.write_file(self.device.handle, data, len(data), ctypes.byref(n), None) or (
                n.value != len(data)):
            raise OSError("short_osh4_request")


def _acquire(port_name, local_ip, binding, pin):
    # IOCP starts before the command to avoid losing the first replay packet.
    import socket
    from ... import queued_reader
    from .. import wire_native as fast
    decoder = fast.Decoder(binding, timeout=1.)
    buffer = fast.Buffer()
    library = queued_reader.library("iocp")
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16*1024*1024)
        sock.bind((local_ip, binding.peer[1]))
        with closing(queued_reader.Session(library, "iocp", sock, binding.peer)) as stream:
            def receive():
                end = perf_counter() + 8.
                seen = []
                while len(seen) < 8 and perf_counter() < end:
                    n = stream.read(buffer)
                    need(n >= 0, "udp_queue_error")
                    if n:
                        seen.extend(decoder.batch(buffer, n))
                    else:
                        decoder.expire(perf_counter())
                    need(all(k in ("raw", "fast_packets") for k in decoder.counts),
                         "interrupted_or_conflicting_udp")
                need(len(seen) == 8 and decoder.active is None and decoder.segment == 0,
                     "raw_burst_timeout_or_overrun")
                return tuple(seen)

            with closing(_LocalPort(port_name)) as serial:
                frames, proof = firmware.transaction(serial, binding, receive, pin)
    row = consume_raw(frames, binding)
    proof.check(row)
    return row, proof


def collect(run, card, *, local_ip, port_name, board_ip, swap, count, pin=None):
    """Each prompt authorizes precisely one request, never a hidden retry."""
    local, board = IPv4Address(local_ip), IPv4Address(board_ip)
    need(local != board and all(ip.is_private and not (ip.is_loopback or ip.is_unspecified or
         ip.is_multicast) for ip in (local, board)) and re.fullmatch(r"COM[1-9][0-9]{0,2}", port_name)
         and 1 <= count <= SLOTS and type(swap) is bool, "local_configuration")
    old, prior = firmware.records(run, card, simulated=False)
    need(len(old) < SLOTS, "protocol_complete")
    need(prior is None or prior.pin == pin, "mixed_raw_build_or_mode")
    if old:
        need((old[0].swap, old[0].peer) == (swap, (str(board), 52010)), "wrong_resume_profile")
    print("固定双摄。黑白区横放，左上黑格上方有圆点。四周白边完整。人手离开后保持静止。")
    print("两眼分别需满足 7/9 区、四角和中央，角点横纵跨度均至少 68%，近远宽度比至少 1.30。")
    print("左右、上下分别倾斜约 15～25 度。统计仅包含拟合组。")
    if old:
        print(survey(old))
    for i in range(len(old)+1, min(SLOTS, len(old)+count)+1):
        goal = "独立核查" if i in HELD else "拟合"
        print(f"第 {i}/20 组 {goal}，棋盘中心放在画面{GUIDE[i-1]}。")
        token = f"RAW {i:02d}"
        if input(f"仅保存角点和校验数据。确认现场无人并请求本组 8 对请输入 {token}，其他输入退出。").strip() != token:
            return
        need(type(pin) is firmware.Pin, "reviewed_raw_firmware_required")
        ident = randbits(32)
        while ident in (0,0x06000001) or ident >> 16 == 0x7f20 or any(r.session == ident for r in old):
            ident = randbits(32)
        binding = wire.RawProfile(0, 1, ident, swap, (str(board), 52010))
        row, proof = _acquire(port_name, str(local), binding, pin)
        need(firmware.append(run, card, row, proof, simulated=False) == i, "concurrent_session")
        old += (row,)
        print(f"已存第 {i} 组角点。静止抖动 P95 为 {row.jitter_p95:.3f} px。")
        if i not in HELD:
            print(survey(old))
