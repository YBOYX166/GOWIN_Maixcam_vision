"""Standard-library OLX1 bit test. Only local simulation files are generated."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
from random import Random
from struct import pack, unpack
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from zlib import crc32


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCE = ROOT / "hardware/pds_board_vga64/contest_v20"
RTL = SOURCE / "live_repair"
FRAME = 811
LIVE = 1800
COLS = 30
IP = (0xc0000201, 0xc0000202)


def stimulus(path):
    """File words are MSB first for $fread, wire payloads are LSB first."""
    rng = Random(721523)
    groups = [0]*COLS
    check = invalid = excluded = 0
    with path.open("wb") as stream:
        for i in range(LIVE):
            raw, fields = bytearray(), bytearray()
            for j in range(256):
                pixel = rng.getrandbits(40)
                a = (pixel & 8191) % 6145
                b = ((pixel >> 16) & 8191) % 6145
                if j == 0:
                    a, b = 6144, 0
                sa = (pixel & 0xe000) | a
                sb = ((pixel >> 16) & 0xe000) | b
                invalid += (a in (0, 6144)) + (b in (0, 6144))
                excluded += (a in (0, 6144) or sa & 0x6000 != 0x2000)
                excluded += (b in (0, 6144) or sb & 0x6000 != 0x2000)
                samples = pack("<HHB", sa, sb, pixel >> 32)
                raw.extend(samples)
                fields.extend(samples[::-1])
            check = crc32(raw, check)
            groups[i % COLS] ^= int.from_bytes(raw, "little")
            stream.write(fields)
    proof = (check, invalid, excluded, 647333)
    return proof, [value.to_bytes(1280, "little") for value in groups]


def ethernet(app):
    def ipv4(check):
        return pack(">BBHHHBBHII", 0x45, 0, 1376, 0, 0x4000, 64, 17, check, *IP)
    check = sum(unpack(">10H", ipv4(0)))
    while check >> 16:
        check = (check & 65535)+(check >> 16)
    mac = bytes.fromhex("0200000d0e0f 0200000a0b0c 0800")
    frame = mac+ipv4(65535-check)+pack(">4H", 52010, 52010, 1356, 0)+app
    return b"\x55"*7+b"\xd5"+frame+pack("<I", crc32(frame))


def expected(seq, index, block, proof, parity=False):
    tail = index == LIVE-1
    tag = pack(">4sI4HIIQIiHH4B4I", b"OLX1" if parity else b"OSH4",
               seq, index, COLS if parity else LIVE, 1280, 720, 0x08090a0b, 20,
               0xabcdef1256fedc00+seq, 0x12345678, -19, 864, 863,
               4 | (8 if parity else int(tail)), 6, 20, 1,
               *(proof if parity or tail else (0,)*4))
    raw = tag+block
    return ethernet(raw+pack(">I", crc32(raw)))


def compare(folder, proof, groups, full):
    digest = sha256()
    with (folder/"words.bin").open("rb") as words, (folder/"gmii.bin").open("rb") as wire:
        def original(i):
            words.seek(i*1280)
            data = words.read(1280)
            return b"".join(data[j:j+5][::-1] for j in range(0, 1280, 5))

        def one(label, reference):
            got = wire.read(1402)
            if len(reference) != 1402 or got != reference:
                k = next((k for k, (a, b) in enumerate(zip(got, reference)) if a != b),
                         min(len(got), len(reference)))
                raise AssertionError((label, k, got[k:k+12].hex(), reference[k:k+12].hex()))
            return got

        one("disabled", expected(1, 0, original(0), proof))
        for i in (range(LIVE) if full else (0, LIVE-1)):
            one(f"OSH4[{i}]", expected(FRAME, i, original(i), proof))
        for i, block in enumerate(groups):
            packet = one(f"OLX1[{i}]", expected(FRAME, i, block, proof, True))
            digest.update(packet[50:-4])
        if wire.read(1):
            raise AssertionError("trailing GMII bytes")
    print(f"PASS GMII 30x1402 B IPv4/UDP, OLX1 header/payload/CRC32, FCS "
          f"app_sha256={digest.hexdigest()}")


def peak_mib(process=None):
    """Windows peak working set of this interpreter or its own direct child."""
    if os.name != "nt":
        return 0
    import ctypes as ct
    handle = ct.c_void_p(-1 if process is None else process._handle)
    # PROCESS_MEMORY_COUNTERS starts with two DWORDs, then eight SIZE_Ts.
    counters = (ct.c_size_t*8)()
    class Info(ct.Structure):
        _fields_ = [("size", ct.c_uint32), ("faults", ct.c_uint32),
                    ("values", type(counters))]
    info = Info()
    info.size = ct.sizeof(info)
    if not ct.windll.psapi.GetProcessMemoryInfo(handle, ct.byref(info), info.size):
        if process is not None and process.poll() is not None:
            return 0
        raise ct.WinError()
    return info.values[0]/2**20


def run(full=False):
    oss = Path(os.environ.get("PG200_OSS", "D:/cerc01/oss-cad-suite"))
    root = ROOT / ".sim_out"
    root.mkdir(exist_ok=True)
    files = [SOURCE/"osh4_crc40_v20.v", SOURCE/"osh4_mac_v20.v",
             RTL/"olx1_store_v20.v", RTL/"olx1_mac_v20.v", RTL/"olx1_sender_v20.v"]
    with TemporaryDirectory(prefix="olx1_", dir=root) as tmp:
        folder = Path(tmp)
        env = dict(os.environ, TMP=tmp, TEMP=tmp, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1",
                   PATH=os.pathsep.join((str(oss/"lib"), str(oss/"bin"), os.environ["PATH"])))
        compiler = oss/"bin/iverilog.exe"
        subprocess.run([compiler, "-g2005", "-Wall", "-tnull", "-s", "olx1_sender_v20",
                        *files], env=env, cwd=tmp, timeout=12, check=True)
        subprocess.run([compiler, "-g2012", "-Wall", "-s", "tb_olx1", "-o", "test.vvp",
                        *files, HERE/"tb_olx1.sv"], env=env, cwd=tmp, timeout=12, check=True)
        proof, groups = stimulus(folder/"words.bin")
        args = [oss/"bin/vvp.exe", "test.vvp", f"+CRC={proof[0]:08x}",
                f"+INVALID={proof[1]}", f"+EXCLUDED={proof[2]}"]
        if full:
            args.append("+FULL")
        start = perf_counter()
        peak = 0.
        with subprocess.Popen(args, cwd=tmp, env=env) as job:
            try:
                while job.poll() is None:
                    peak = max(peak, peak_mib(job))
                    if peak+peak_mib() >= 99:
                        raise MemoryError("local simulation budget")
                    if perf_counter()-start > (180 if full else 60):
                        raise TimeoutError("local simulation limit")
                    try:
                        job.wait(timeout=.20)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if job.poll() is None:
                    job.kill()
        if job.returncode:
            raise subprocess.CalledProcessError(job.returncode, args)
        compare(folder, proof, groups, full)
        print(f"simulation_s={perf_counter()-start:.2f} python_peak_mib={peak_mib():.1f} "
              f"direct_child_peak_mib={peak:.1f}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--all-originals", action="store_true",
                        help="also serialize all 1798 intermediate OSH4 packets via GMII")
    run(parser.parse_args().all_originals)
