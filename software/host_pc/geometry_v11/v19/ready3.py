"""Opt-in Win64 OSR3 IOCP probe. No automatic build or fallback at import."""
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve()
ROOT = HERE.parents[4]
QUEUE = HERE.parents[1] / "udp_queue.cpp"
DRIVER = QUEUE.with_name("queued_reader.py")
EPOCH = HERE.with_name("queue_epoch.py")
OUT = ROOT / ".sim_out/v19/ready3"
COMPILER = Path("D:/computer/mingw64/bin/g++.exe")
BASE = "7be435233a0a7c020829135cb8937a1d9132eac1a8f7e11ad916cc1895959e85"
ROLLBACK_DLL = "52d8f0640ec8ad6869162721cb5b713b861ba940e299e4dfc88ea75c5d6cd9ac"
DRIVER_SHA = "9a351c62bdea76d004a06709f18107b586dff0ace366437024d27808d1ee9a0f"
EPOCH_SHA = "450c1df5605edde3e60cfed12ca6fce302c8508eebac90573c2788668a3c5b7e"
TOOL = "59610c4c74a98d17fa23b53f12715f9456e7c5abbc364aa320abab33a9f6441e"
SOURCE = "7669d23d304ab8c0eb44d2be69e3d77df6d81fb2f6dd8a2529df4e29b0f6cea2"
BINARY = "0167f50097957e1058c307a526e324e02a21f08df486b908c7116011d4dedad8"
DLL = OUT / ("ready3_" + SOURCE[:20] + ".dll")
FLAGS = ("-std=c++17", "-O2", "-static", "-Wall", "-Wextra", "-Werror",
         "-Wl,--no-insert-timestamp")
CAP, DEPTH, STRIDE, BATCH = 16384, 256, 1456, 256


def digest(path):
    if path.resolve() != path or not path.is_file():
        raise ValueError("missing or redirected " + path.name)
    return sha256(path.read_bytes()).hexdigest()


def patch(data):
    if sha256(data).hexdigest() != BASE:
        raise ValueError("wrong baseline queue")
    # All earlier peer, size, Q6, terminal and index+1==count checks still run.
    # Guard42 OSR3 flags are 0x0f or 0x1f on the terminal (optional swap).
    edits = (
        (b"    if(h[30]!=5)return false;\n",
         b"    if(p.size==1424 && count==1067 && (h[28]&0xefu)==15u && h[30]==9 && h[31]==5)\n"
         b'        return !std::memcmp(h,"OSR3",4);\n'),
        # A coalesced event may already have been consumed by the first wait.
        # Keep an event pending for a nonempty remainder below the wait threshold.
        (b"    if(n>limit)n=limit;\n",
         b"    if(n>limit && n-limit<32)SetEvent(r.event);\n"),
    )
    for anchor, addition in edits:
        if data.count(anchor) != 1:
            raise ValueError("ambiguous queue edit")
        data = data.replace(anchor, addition + anchor)
    return data


def recipe():
    if (QUEUE.resolve() != QUEUE or digest(DRIVER) != DRIVER_SHA or digest(EPOCH) != EPOCH_SHA):
        raise ValueError("wrong IOCP interface")
    body = patch(QUEUE.read_bytes())
    if sha256(body).hexdigest() != SOURCE:
        raise ValueError("changed candidate queue")
    return body


def output():
    if os.name != "nt" or ct.sizeof(ct.c_void_p) != 8 or OUT.resolve() != OUT:
        raise ValueError("Win64 and local private build directory required")
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT


def compile_local(source, target, *, shared):
    """Compile from stdin in a private scratch directory, never in the receiver tree."""
    if (digest(COMPILER) != TOOL or target.resolve() != target or target.exists()
            or target.parent.parent != output() or target.suffix != (".dll" if shared else ".exe")):
        raise ValueError("unapproved build path or tool")
    cwd = target.parent
    env = dict(os.environ, TEMP=str(cwd), TMP=str(cwd), TMPDIR=str(cwd))
    cmd = [str(COMPILER), *FLAGS, *(["-shared"] if shared else []),
           "-x", "c++", "-", "-lws2_32", "-o", target.name]
    subprocess.run(cmd, input=source, cwd=cwd, env=env, check=True, timeout=60,
                   creationflags=subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    if digest(COMPILER) != TOOL:
        raise ValueError("tool changed during compilation")
    return digest(target)


def version():
    recipe()
    if digest(DLL) != BINARY:
        raise ValueError("wrong ready3 DLL")
    return dict(mode="iocp", variant="ready3", capacity=CAP, queued=DEPTH, driver=DRIVER_SHA,
                queue_epoch=EPOCH_SHA, adapter=digest(HERE), src=SOURCE, dll=BINARY,
                baseline_src=BASE, compiler=TOOL)


def build():
    source = recipe()
    if not DLL.exists():
        with TemporaryDirectory(dir=output()) as work:
            candidate = Path(work) / DLL.name
            if compile_local(source, candidate, shared=True) != BINARY or recipe() != source:
                raise ValueError("unrecognised candidate binary or inputs")
            candidate.rename(DLL)  # Win64 refuses an occupied name.
    return version()


def library():
    version()
    lib = ct.CDLL(str(DLL))
    p, u = ct.c_void_p, ct.c_uint32
    lib.queue_open.argtypes = [ct.c_uint64, u, ct.c_uint16, u, u]
    lib.queue_open.restype = p
    lib.queue_take.argtypes = [p, p, u]
    lib.queue_take.restype = ct.c_int
    lib.queue_close.argtypes = [p, ct.POINTER(ct.c_uint64)]
    lib.queue_close.restype = ct.c_int
    return lib


def _mode(reader):
    if reader != "iocp":
        raise ValueError("ready3 is for OSR3 IOCP only")


def versions(reader="iocp"):
    _mode(reader)
    from . import osr3_input
    # Keep the rollback proof separate from the actual native reader identity.
    proof = osr3_input.versions(reader)
    baseline = dict(mode="iocp", capacity=CAP, queued=DEPTH, driver=DRIVER_SHA, src=BASE, dll=ROLLBACK_DLL)
    if proof["transport"] != "OSR3" or proof["native"] != baseline:
        raise ValueError("unexpected rollback receiver")
    return dict(proof, rollback_native=proof["native"], native=version())


def publisher(spec, grid, key, reader="iocp"):
    _mode(reader)
    from . import osr3_input as wire
    qr = wire.queued_reader
    if (qr.CAP, qr.DEPTH, qr.base.STRIDE, qr.base.BATCH) != (CAP, DEPTH, STRIDE, BATCH):
        raise ValueError("unexpected queue ABI")

    class Buffered(wire.queue_epoch.Recoverable, wire.Publisher):
        def __init__(self):
            # Mirror the pinned Queued.__init__ without loading the production DLL.
            wire.Publisher.__init__(self, spec, grid, key)
            self.lib = library()
            self.mode = reader
            self.totals = {}

    rx = Buffered()
    if (not isinstance(rx.dec, wire.Decoder) or type(rx).accept is not wire.compact.Publisher.accept
            or type(rx)._run is not wire.queue_epoch.Recoverable._run):
        raise RuntimeError("changed decoder or recovery")
    return rx
