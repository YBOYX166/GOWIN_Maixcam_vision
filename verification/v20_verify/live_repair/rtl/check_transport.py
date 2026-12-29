"""720p simulation trace -> two queues -> GMII -> exact independent references.

Only the synthetic core fixture may be used. No synthesis, board or cameras.
"""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import shutil
from struct import unpack
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from check import FRAME, HERE, ROOT, RTL, SOURCE, expected, peak_mib
from check_mux import history

sys.path.insert(0, str(RTL))
from stage_stream import stage


PINS = {
    "runs.csv": "b2ab306b306d33d5bed1d1cb21e6dd5d334b2d44de4aaec50a0613a10a7cbc5e",
    "core-times.txt": "f4d3984b153475f59bf9990eb3f7690419ce1605a5478a2676429e659c6da20a",
    "core-frame1.bin": "74cd92b4cb595acd99a01062b2bef3a3257c538284464c4c677da05ef75b2442",
    "core.udp": "943346c5b31374332620ffe21e52bbbd15f00dac837ec99ef0872724d8d965b5",
}


def prepare(base, folder, full):
    for name, pin in PINS.items():
        digest = sha256()
        with (base/name).open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                digest.update(chunk)
        if digest.hexdigest() != pin:
            raise ValueError(f"need pinned core trace: {name}")
    rows = (base/"runs.csv").read_text(encoding="ascii").splitlines()[1:]
    runs = [tuple(map(int, r.split(","))) for r in rows]
    active = [(t, n) for seq, t, n in runs if seq == 1]
    if sum(n for t, n in active) != 921600 or runs[len(active)][:2] != (2, 1319826):
        raise ValueError("core trace does not span two frames")
    (folder/"runs.txt").write_text("".join(f"{t} {n}\n" for t, n in active), encoding="ascii")
    with (base/"core-frame1.bin").open("rb") as f, (folder/"pixels.bin").open("wb") as p:
        if full:
            shutil.copyfileobj(f, p, 65536)
        else:
            p.write(f.read(9*512*8))
    with (folder/"history.bin").open("wb") as f:
        for i in range(192 if full else 1):
            f.write(history(i)[50:-4])


def validate(base, wire, full):
    dig = sha256()
    groups = [0]*30
    live = past = repair = 0
    with (base/"core.udp").open("rb") as gold, wire.open("rb") as f:
        gold.seek(1799*1348+48)
        proof = unpack(">4I", gold.read(16))
        gold.seek(0)
        for n in range(2022 if full else 10):
            packet = f.read(1402)
            dig.update(packet)
            kind = packet[50:54]
            if kind == b"OSH4" and repair == 0:
                block = gold.read(1348)[64:-4]
                groups[live % 30] ^= int.from_bytes(block, "little")
                reference = expected(FRAME, live, block, proof)
                live += 1
            elif kind == b"OLX1" and live == 1800 and repair < 30:
                block = groups[repair].to_bytes(1280, "little")
                reference = expected(FRAME, repair, block, proof, True)
                repair += 1
            elif kind == b"OHX1" and past < 192 and (past+1)*9 <= live:
                reference = history(past)
                past += 1
            else:
                raise ValueError((n, kind, live, repair, past))
            if packet != reference:
                offset = next((i for i, (a, b) in enumerate(zip(packet, reference))
                               if a != b), len(packet))
                raise ValueError((n, kind, offset, packet[offset:offset+8].hex(),
                                  reference[offset:offset+8].hex()))
        if f.read(1) or (live, repair, past) != ((1800, 30, 192) if full else (9, 0, 1)):
            raise ValueError((live, repair, past))
    print("GMII MATCH", live, repair, past, "sha256", dig.hexdigest())
    return dig.hexdigest()


def awake_seconds():
    """Do not charge Windows standby against the simulation watchdog."""
    if os.name != "nt":
        return perf_counter()
    import ctypes as ct
    value = ct.c_ulonglong()
    if not ct.windll.kernel32.QueryUnbiasedInterruptTime(ct.byref(value)):
        raise ct.WinError()
    return value.value*1e-7


def run(base, full, retain):
    oss = Path(os.environ.get("PG200_OSS", "D:/cerc01/oss-cad-suite"))
    root = ROOT/".sim_out"
    with TemporaryDirectory(prefix="live_queue_", dir=root) as tmp:
        folder = Path(tmp)
        env = dict(os.environ, TMP=tmp, TEMP=tmp, TMPDIR=tmp,
                   PATH=os.pathsep.join((str(oss/"lib"), str(oss/"bin"), os.environ["PATH"])))
        files = [SOURCE/"osh4_crc40_v20.v", SOURCE/"osh4_mac_v20.v",
                 SOURCE/"compact/ohx1_tx_v20.v", stage(folder), *sorted(RTL.glob("olx1_*.v"))]
        compiler = oss/"bin/iverilog.exe"
        subprocess.run([compiler, "-g2005", "-Wall", "-tnull", "-s", "olx1_transport_v20",
                        *files], env=env, cwd=tmp, timeout=20, check=True)
        subprocess.run([compiler, "-g2012", "-Wall", "-s", "tb_transport", "-o", "q.vvp",
                        *files, HERE/"tb_transport.sv"], env=env, cwd=tmp, timeout=20, check=True)
        prepare(base, folder, full)
        sim = [oss/"bin/vvp.exe", "q.vvp"]
        for i in range(1, 4):
            subprocess.run([*sim, f"+fault={i}"], env=env, cwd=tmp, timeout=15, check=True)
        start = awake_seconds()
        peak = 0
        with subprocess.Popen(sim if full else sim+["+short"], env=env, cwd=tmp) as process:
            try:
                while process.poll() is None:
                    peak = max(peak, peak_mib(process))
                    if awake_seconds()-start > (900 if full else 60) or peak > 128:
                        raise TimeoutError("vvp time/memory budget")
                    try:
                        process.wait(timeout=0.4)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
            if process.returncode:
                raise RuntimeError("transport simulation failed")
        wire = folder/"wire.bin"
        digest = validate(base, wire, full)
        if retain:
            out = root/"v20/live_repair"
            out.mkdir(exist_ok=True, parents=True)
            saved = out/("wire_"+digest+".gmii")
            if not saved.exists():
                with saved.open("xb") as f, wire.open("rb") as source:
                    shutil.copyfileobj(source, f, 65536)
            elif sha256(saved.read_bytes()).hexdigest() != digest:
                raise ValueError("inconsistent prior result")
            print(saved)
        print(f"awake={awake_seconds()-start:.2f}s vvp={peak:.1f}MiB Python={peak_mib():.1f}MiB")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=ROOT/".sim_out/v20/stream")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--retain", action="store_true", help="keep only matched synthetic GMII")
    args = parser.parse_args()
    run(args.base, args.full, args.retain)
