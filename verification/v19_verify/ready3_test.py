"""Win64 ready3 proof. Default is offline. --loopback uses only local synthetic UDP."""
import argparse
import ctypes as ct
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "software/host_pc"))
from geometry_v11.v19 import ready3 as r

TEST = HERE.with_suffix(".cpp")
LEGACY = HERE.with_name("test_terminal_wake.cpp")
HELPERS = "bf4c2177526a4e69402ceafd5e9ea96b973b3605b0bb1542436736955844371f"
BINARIES = dict(baseline="ea9b4db6b5caf6b84a709eadf55c4f440c836b5d5fb832d9e5cf8876e906dbc2",
                memory="84ea7eb0dd94da6a1fb955abfed0e91b139a832149e6c99c5d7e398b30d3083a")
OLD = "memory baseline terminal=0 residual_events=0/124 controls=8"
NEW = "memory ready3 terminal=1 residual_events=124/124 controls=8"
LOCAL = "loopback IOCP packets=39 events=36 legacy=3 foreign=1 late_ordinary=1"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def files(adapter):
    paths = [HERE, TEST, LEGACY, HERE.with_name("track_limits.py"), r.HERE,
             r.QUEUE, r.DRIVER, r.EPOCH]
    if adapter:
        paths.extend([HERE.with_name("test_osr3_input.py"), HERE.with_name("test_compact.py"),
                      HERE.with_name("osr3_codec.py")])
    return {p.relative_to(ROOT).as_posix(): r.digest(p) for p in paths}


def probe(queue):
    # Use the unmodified original helper logic for OSC9/OSR1/OSR2 and local sockets.
    # Remove only its production include and rename its main in this test TU.
    helpers = LEGACY.read_bytes()
    include = b'#include "../../software/host_pc/geometry_v11/udp_queue.cpp"'
    require(sha256(helpers).hexdigest() == HELPERS and helpers.count(include) == 1
            and helpers.count(b"int main(") == 1, "old test changed")
    helpers = helpers.replace(include, b"").replace(b"int main(", b"int legacy_main(")
    return b"\n".join((queue, helpers, TEST.read_bytes()))


def native(exe, option, expected):
    call = subprocess.run([str(exe), option], timeout=30, cwd=exe.parent, check=True,
                          creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS,
                          stdout=subprocess.PIPE, text=True)
    lines = call.stdout.splitlines()
    require(lines[0].startswith("classification passed") and lines[1:] == expected, "native report")


def check_interface():
    lib = r.library()
    require(lib.queue_take(None, None, 0) == -10022, "wrong invalid argument result")
    require(not lib.queue_open(0, 0, 0, 0, r.DEPTH) and
            not lib.queue_open(0, 0, 0, r.CAP, 0), "invalid dimensions accepted")
    for op in [lambda: r.patch(r.QUEUE.read_bytes()+b"\n"), lambda: r.versions("wide"),
               lambda: r.publisher(None, None, None, "direct")]:
        try:
            op()
        except ValueError:
            continue
        raise ValueError("wrong reader or queue revision accepted")


def adapter_check():
    # A single synthetic VGA frame, never delivered through a network socket.
    import test_osr3_input as vectors
    ref = vectors.ref
    geom, grid = ref.fixture()
    proof = r.versions()
    require(proof["native"] == r.version() and proof["rollback_native"]["src"] == r.BASE,
            "native or rollback proof")
    data, raw, xyz, _ = vectors.sample(geom, grid, 23, 900000)
    require(len(data) == 1067, "synthetic frame")
    for case in ("ordered", "early_duplicate_tail", "lost_tail", "crc", "padding"):
        rx = r.publisher(geom.wire, grid, sha256(grid).hexdigest())
        require(Path(rx.lib._name) == r.DLL and rx.mode == "iocp", "wrong native library")
        cloud = vectors.cloud_input
        rx.delivery = cloud.Delivery((ct.c_uint8*cloud.LENGTH)(), ref.Local())
        chunks = data.copy()
        if case == "early_duplicate_tail":
            tail = chunks.pop()
            chunks[:0] = [tail, tail]
        elif case == "lost_tail":
            chunks.pop()
        elif case in ("crc", "padding"):
            chunks[-1] = ref.replace(chunks[-1], 24 if case == "crc" else 992)
        ref.submit(rx, chunks, 2., step=r.BATCH)
        if case in ("ordered", "early_duplicate_tail"):
            require(rx.dec.validated == 1 and rx.ring[-1]["raw"] == raw and rx.ring[-1]["xyz8"] == xyz
                    and rx.details()["format"] == "OSR3", "OSR3 payload mismatch")
            if case == "early_duplicate_tail":
                require(rx.dec.counts["duplicate"] == 1, "repeated terminal not recognised")
        else:
            require(rx.dec.validated == 0 and not rx.ring and rx.delivery.total == 0, "invalid publication")
            if case == "lost_tail":
                require(rx.dec.remaining == 1 and not rx.dec.filled[-1], "expected only the tail to be absent")
            else:
                require(rx.dec.counts["crc" if case == "crc" else "tail_padding"] == 1, "wrong rejection")
    require(proof == r.versions(), "worker identity drift")
    return proof


def bind_local(sock):
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    seed = time.monotonic_ns()
    for i in range(64):
        try:
            sock.bind(("127.0.0.1", 55000 + (seed + i) % 10000))
        except OSError:
            continue
        addr = sock.getsockname()
        require(addr[0] == "127.0.0.1" and 55000 <= addr[1] < 65000, "nonlocal address")
        return addr
    raise RuntimeError("no local test port available")


def dll_loopback():
    # Exercise the actual built DLL through the production IOCP session class.
    from geometry_v11.v19.queue_epoch import Session
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx, socket.socket(
            socket.AF_INET, socket.SOCK_DGRAM) as tx:
        target, peer = bind_local(rx), bind_local(tx)
        rx.setblocking(True)
        session = Session(r.library(), "iocp", rx, peer)
        batch = ct.create_string_buffer(r.STRIDE * r.BATCH)
        packets, received = [], []
        try:
            for i in (0, 1066, 1065, 1066):
                h = struct.pack(">4sIHHHHIHhIBBBB", b"OSR3", 3, i, 1067, 640, 480, 0, 99,
                                0, 0, 14+int(i == 1066), 6, 9, 5)
                msg = h + bytes([i % 256])*1392
                packets.append(msg)
                require(tx.sendto(msg, target) == len(msg), "local sender")
            deadline = time.monotonic()+3.
            last = 0.
            while len(received) < len(packets) and time.monotonic() < deadline:
                n = session.read(batch)
                require(0 <= n <= r.BATCH, "DLL take")
                for j in range(n):
                    base = j*r.STRIDE
                    stamp, size, source = struct.unpack_from("<dII", batch, base)
                    require(stamp >= last and size == 1424 and source == 1 and
                            not any(batch[base+16+size:base+r.STRIDE]), "record ABI")
                    received.append(batch[base+16:base+16+size])
                    last = stamp
        finally:
            peak, stats = session.finish()
        require(packets == received and 0 < peak <= 4 and stats["packets"] == 4
                and not stats["partial"] and not stats["unexpected"], "DLL session")
        return dict(packets=4, peak=peak, partial=0, unexpected=0)


def readback(name, seal):
    require(re.fullmatch(r"ready3_[0-9]{8}_[0-9]{6}_[0-9]{6}\.json", name), "invalid receipt name")
    path = r.OUT / name
    require(r.digest(path) == seal, "receipt digest")
    report = json.loads(path.read_bytes())
    require(report["hardware"] is False and report["synthetic"] is True and
            report["files"] == files(report["adapter"] is not None) and
            report["native"] == r.version() and report["memory"] == [OLD, NEW] and report["binaries"] == BINARIES and
            report["flags"] == list(r.FLAGS) and report["compiler"] == r.digest(r.COMPILER),
            "incorrect local build receipt")
    if report["loopback"]:
        require(report["events"] == LOCAL and report["dll_session"]["packets"] == 4
                and not report["dll_session"]["unexpected"] and not report["dll_session"]["partial"],
                "incorrect loopback receipt")
    else:
        require(report["events"] is None and report["dll_session"] is None, "unexpected sockets")
    if report["adapter"] is not None:
        require(report["adapter"] == r.versions(), "decoder interface drift")
    return report


def run(loopback, adapter):
    sources = files(adapter)
    report = dict(files=sources, synthetic=True, hardware=False, loopback=loopback,
                  compiler=r.digest(r.COMPILER), flags=list(r.FLAGS), binaries={},
                  memory=[], native=r.build(), events=None, dll_session=None, adapter=None)
    check_interface()
    with TemporaryDirectory(dir=r.output()) as folder:
        for label, body, line in (("baseline", r.QUEUE.read_bytes(), OLD), ("memory", r.recipe(), NEW)):
            exe = Path(folder) / (label + ".exe")
            report["binaries"][label] = r.compile_local(probe(body), exe, shared=False)
            require(report["binaries"][label] == BINARIES[label], "unexpected probe binary")
            native(exe, "--" + label, [line])
            report["memory"].append(line)
            print(line, flush=True)
        if adapter:
            report["adapter"] = adapter_check()
            print("adapter: ordered, early duplicate tail, missing tail, wrong CRC and padding passed", flush=True)
        if loopback:
            require(r.digest(exe) == report["binaries"]["memory"], "probe changed")
            native(exe, "--loopback", [NEW, LOCAL])
            report.update(events=LOCAL, dll_session=dll_loopback())
            print(LOCAL, "DLL session=4", flush=True)
    require(sources == files(adapter) and report["native"] == r.version(), "source changed")
    path = r.OUT / datetime.now().strftime("ready3_%Y%m%d_%H%M%S_%f.json")
    data = json.dumps(report, sort_keys=True, indent=2, allow_nan=False).encode("ascii")
    with path.open("xb") as handle:
        handle.write(data)
    seal = sha256(data).hexdigest()
    readback(path.name, seal)
    print(path.name, seal)


if __name__ == "__main__":
    from track_limits import restrict
    restrict()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loopback", action="store_true")
    parser.add_argument("--adapter", action="store_true", help="also use installed E99 synthetic decoder fixtures")
    parser.add_argument("--verify", nargs=2, metavar=("RECEIPT", "SHA256"))
    args = parser.parse_args()
    if args.verify:
        if args.loopback or args.adapter:
            parser.error("--verify only reads the specified local receipt")
        print("verified", readback(*args.verify)["native"]["dll"])
    else:
        run(args.loopback, args.adapter)
