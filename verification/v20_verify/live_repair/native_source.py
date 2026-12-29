"""Compare two synthetic senders on one_ahead's unchanged receiver and clock.

Build once with --build. Run --reference and the default in separate fresh
processes with the same --name, --serial and --trace settings. Any savings
belong to the in-process device simulator. Neither run measures board load,
socket service or a change to the receiver.
"""
from argparse import ArgumentParser
import ctypes as ct
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from zlib import crc32

from packet_walk import PERIOD, PROFILE, TOTAL, PacketCamera, Sender, native, require, w
from one_ahead import check, replay


SOURCE = Path(__file__).resolve().with_name("portable_sender.cpp")


def paths():
    dll = native.TARGET / ("analytic_sender_" + native.digest(SOURCE)[:20] + ".dll")
    return dll, dll.with_suffix(".sha256")


def build():
    """Explicit host-only build. Loading or replaying cannot invoke g++."""
    require(os.name == "nt" and ct.sizeof(ct.c_void_p) == 8
            and native.TARGET.resolve() == native.TARGET, "local_win64_cache_required")
    native.TARGET.mkdir(parents=True, exist_ok=True)
    dll, tag = paths()
    if not dll.exists() and not tag.exists():
        compiler = Path(os.getenv("PG200_MINGW", "D:/computer/mingw64/bin")) / "g++.exe"
        with TemporaryDirectory(dir=native.TARGET) as temp:
            candidate = Path(temp) / dll.name
            subprocess.run([compiler, "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror",
                            "-static", "-shared", "-Wl,--no-insert-timestamp", SOURCE,
                            "-o", candidate], check=True, timeout=120,
                           creationflags=subprocess.CREATE_NO_WINDOW)
            require(paths() == (dll, tag), "changed_sender_source")
            candidate.rename(dll)
            with tag.open("x", encoding="ascii") as f:
                f.write(native.digest(dll) + "\n")
    connect()
    return native.digest(dll)


@lru_cache(maxsize=1)
def connect():
    dll, tag = paths()
    require(dll.resolve() == dll and tag.resolve() == tag and dll.is_file() and tag.is_file()
            and native.digest(dll) == tag.read_text(encoding="ascii").strip(),
            "build_and_verify_analytic_sender_first")
    # CDLL releases the GIL during both whole-exposure calls. No other
    # thread writes the source plane, terminal or packet store in this slot.
    lib = ct.CDLL(str(dll))
    args = [ct.c_void_p, ct.c_uint32, ct.c_void_p, ct.c_uint32, ct.c_char_p, ct.c_uint32]
    lib.analytic_originals.argtypes = args
    lib.analytic_trailer.argtypes = args + [ct.c_uint32]
    lib.analytic_originals.restype = lib.analytic_trailer.restype = ct.c_int
    return lib


def checked(code):
    if code:
        raise ValueError({1: "sender_layout", 2: "incomplete_live",
                          3: "bad_live_certificate"}.get(code, "sender_abi"))


class NativeSender(Sender):
    """Fill the same rows. Inherit the exact erasure, stamping and batch loop."""
    def __init__(self, sender=None):
        if sender is None:
            super().__init__()
        else:
            require(type(sender) is Sender, "sender_type")
            self.storage, self.packets = sender.storage, sender.packets
            self.times, self.indices = sender.times, sender.indices
        require((w.LIVE, w.WIDTH, w.HEIGHT, w.PAYLOAD, w.LENGTH, w.HEAD.size,
                 TOTAL, native.STRIDE, native.ABI.size) ==
                (1800, 1280, 720, 1280, 1348, 64, 1830, 1456, 16), "sender_abi")
        self.lib = connect()

    def _buffers(self, packed):
        require(packed.dtype == w.PAIR and packed.shape == (w.HEIGHT, w.WIDTH//2)
                and packed.flags.c_contiguous and packed.nbytes == w.LIVE*w.PAYLOAD,
                "packed_layout")
        return native.address(self.storage), len(self.storage), packed.ctypes.data, packed.nbytes

    def originals(self, seq, packed, certificate):
        header = w.HEAD.pack(b"OSH4", seq, w.LIVE-1, w.LIVE, w.WIDTH, w.HEIGHT,
                             PROFILE.calib_id, PROFILE.cfg_epoch, round(seq*PERIOD),
                             PROFILE.session_id, 0, 865, 865, 1 | (int(PROFILE.swap) << 2),
                             6, 20, 1, *certificate, 550123)
        checked(self.lib.analytic_originals(*self._buffers(packed), header, len(header)))
        return self.packets[w.LIVE-1].tobytes()

    def trailer(self, packed, terminal):
        require(len(terminal) == w.LENGTH, "incomplete_live")
        # Independently recompute the full-frame checksum, as in redundancy().
        checked(self.lib.analytic_trailer(*self._buffers(packed), bytes(terminal),
                                          len(terminal), crc32(packed)))


class NativeCamera(PacketCamera):
    def __init__(self, seed, ledger):
        super().__init__(seed, ledger)
        self.sender = NativeSender(self.sender)


def run(name="held", *, reference=False, serial=False, trace=False):
    which = PacketCamera if reference else NativeCamera
    result = replay(name, serial=serial, trace=trace, camera_factory=which)
    result["sender"] = dict(implementation="python" if reference else "portable_cpp",
                            scope="synthetic device CPU only", receiver_changed=False,
                            source_sha256=None if reference else native.digest(SOURCE),
                            binary_sha256=None if reference else native.digest(paths()[0]))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--build", action="store_true", help="build the synthetic sender DLL only")
    group.add_argument("--reference", action="store_true", help="use unchanged Python packet generation")
    parser.add_argument("--name", choices=("held", "swap", "lost"), default="held")
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    if args.build:
        print(json.dumps(dict(binary_sha256=build(), source_sha256=native.digest(SOURCE))))
    else:
        result = run(args.name, reference=args.reference, serial=args.serial, trace=args.trace)
        print(json.dumps(result, allow_nan=False, separators=(",", ":")), flush=True)
        print("CHECK", json.dumps(check(args.name, result), sort_keys=True))
