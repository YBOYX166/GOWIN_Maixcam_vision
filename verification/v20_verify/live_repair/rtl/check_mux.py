"""Independent GMII fixtures and cycle/credit accounting for olx1_mux_v20."""
from argparse import ArgumentParser
import os
from pathlib import Path
from struct import pack
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
from zlib import crc32

from check import FRAME, HERE, ROOT, RTL, SOURCE, ethernet, expected, peak_mib


def application(body):
    if len(body) != 1344:
        raise ValueError("body length")
    return ethernet(body+pack(">I", crc32(body)))


def history_index(position):
    # One group of six 33-word stripes, transposed into wire order.
    return position % 6*33+position//6


def history(position):
    i = history_index(position)
    flags = 6 | (8 if i % 33 == 32 else 0)
    tag = pack(">4sI4HIIQIiHH4B4I", b"OHX1", 800, i, 1980, 1280, 720,
               0x08090a0b, 20, 0xabcdef1256fedc00+800, 0x12345678, -19, 864, 863,
               flags, 6, 21, 1, 0, 0, 0, 0)
    extra = pack(">IIIBBHI", 0x750a0c44, 7, 800, 0, 8, 0, 0)
    # A deterministic short history prefix. The 32 constant data words in
    # each stripe have zero XOR. No complete history or Join is claimed.
    body = bytes([i % 33 if i % 33 < 32 else 0])*1260
    return application(tag+extra+body)


def fixtures(folder):
    # Each repeated octet A0..B6 yields two legal trusted Q6 samples.
    # Vary it by packet to limit payload toggles in a scheduling test.
    # Every byte, both CRCs and the complete 1800-packet proof are real.
    def block(i):
        return bytes([0xa0+(13*i+i//17) % 23])*1280

    check = 0
    parity = [0]*30
    for i in range(1800):
        raw = block(i)
        check = crc32(raw, check)
        parity[i % 30] ^= int.from_bytes(raw, "little")
    proof = (check, 0, 0, 647333)
    groups = [v.to_bytes(1280, "little") for v in parity]
    prefix = []
    with (folder/"live.bin").open("wb") as out:
        for i in range(1800):
            packet = expected(FRAME, i, block(i), proof)
            out.write(packet)
            if i < 9:
                prefix.append(packet)
        for i, group in enumerate(groups):
            out.write(expected(FRAME, i, group, proof, True))
        second = [expected(FRAME+1, i, p[114:1394], proof) for i, p in enumerate(prefix)]
        out.writelines(second)
    changed = (*proof[:3], proof[3]+1)
    (folder/"different.bin").write_bytes(expected(FRAME, 1, groups[1], changed, True))
    with (folder/"history.bin").open("wb") as out:
        out.writelines(history(i) for i in range(193))
    first = prefix[0]
    body = first[50:-8]
    marker = expected(FRAME, 0, groups[0], proof, True)
    with (folder/"invalid.bin").open("wb") as out:
        out.writelines([marker, history(0), application(b"OSX4"+body[4:]),
                        application(body[:44]+bytes([12])+body[45:]), prefix[1]])
        out.writelines([first]*4+[first, second[1], first, first]+prefix+[first])
    return b"".join(prefix+[history(0)])


def model():
    """Independent packet-level model, including the original-only ninths."""
    credit = sent = 0
    for i in range(1800):
        if (i+1) % 9 == 0:
            credit = min(2, credit+1)
        yield b"OSH4", FRAME, i, credit, sent, 0
        while i >= 34 and credit and sent < 190:
            credit -= 1
            sent += 1
            yield b"OHX1", 800, history_index(sent-1), credit, sent, 0
    for i in range(30):
        yield b"OLX1", FRAME, i, credit, sent, int(i == 29)
        if i in (0, 19):
            credit -= 1
            sent += 1
            yield b"OHX1", 800, history_index(sent-1), credit, sent, 0
    for i in range(9):
        yield b"OSH4", FRAME+1, i, int(i == 8), 0, 1
    yield b"OHX1", 800, history_index(192), 0, 1, 1


def verify_trace(path):
    prev = first = None
    low, high = 1 << 32, 0
    with path.open(encoding="ascii") as stream:
        for i, (line, wanted) in enumerate(zip(stream, model(), strict=True)):
            magic, seq, ordinal, start, balance, spent, frames = line.split()
            got = bytes.fromhex(magic), int(seq), int(ordinal), int(balance), int(spent), int(frames)
            if got != wanted:
                raise AssertionError((i, got, wanted))
            start = int(start)
            if prev is not None:
                gap = start-prev-1402
                if gap < 12:
                    raise AssertionError(("IFG", i, gap))
                low, high = min(low, gap), max(high, gap)
            else:
                first = start
            if i == 2022:
                period = start-first
            prev = start
    print(f"PASS trace={i+1} every balance and ordinal, IFG={low}..{high} clocks, "
          f"full_frame_clocks={period} full_frame_ms={period/125000:.6f}")


def run(grants_only=False):
    oss = Path(os.environ.get("PG200_OSS", "D:/cerc01/oss-cad-suite"))
    root = ROOT/".sim_out"
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="olx1_mux_", dir=root) as tmp:
        folder = Path(tmp)
        env = dict(os.environ, TMP=tmp, TEMP=tmp, TMPDIR=tmp, PYTHONDONTWRITEBYTECODE="1",
                   PATH=os.pathsep.join((str(oss/"lib"), str(oss/"bin"), os.environ["PATH"])))
        compiler = oss/"bin/iverilog.exe"
        mux = RTL/"olx1_mux_v20.v"
        subprocess.run([compiler, "-g2005", "-Wall", "-tnull", "-s", "olx1_mux_v20", mux],
                       env=env, cwd=tmp, timeout=10, check=True)
        reference = fixtures(folder)
        peak = 0.
        start = perf_counter()

        def bench(top, sources, limit):
            nonlocal peak
            subprocess.run([compiler, "-g2012", "-Wall", "-s", top, "-o", "mux.vvp",
                            mux, *sources], env=env, cwd=tmp, timeout=10, check=True)
            deadline = perf_counter()+limit
            with subprocess.Popen([oss/"bin/vvp.exe", "mux.vvp"], env=env, cwd=tmp) as job:
                try:
                    while job.poll() is None:
                        peak = max(peak, peak_mib(job))
                        if peak+peak_mib() >= 79:
                            raise MemoryError("local mux simulation budget")
                        if perf_counter()>deadline:
                            raise TimeoutError(top)
                        try:
                            job.wait(timeout=.20)
                        except subprocess.TimeoutExpired:
                            pass
                finally:
                    if job.poll() is None:
                        job.kill()
            if job.returncode:
                raise RuntimeError(top)

        bench("tb_mux_grants", [SOURCE/"osh4_crc40_v20.v", SOURCE/"osh4_mac_v20.v",
              SOURCE/"compact/ohx1_tx_v20.v", RTL/"olx1_mac_v20.v",
              RTL/"olx1_store_v20.v", RTL/"olx1_sender_v20.v", HERE/"tb_mux_grants.sv"], 15)
        if (folder/"grants.bin").read_bytes() != reference:
            raise AssertionError("real MAC grant bytes")
        bench("tb_mux_reject", [HERE/"tb_mux.sv"], 10)
        if not grants_only:
            # The DUT watchdog is 3,000,000 clocks. Allow for a busy host
            # without changing that limit or the GMII response windows.
            bench("tb_mux", [HERE/"tb_mux.sv"], 90)
            verify_trace(folder/"trace.txt")
        print(f"simulation_s={perf_counter()-start:.2f} python_peak_mib={peak_mib():.1f} "
              f"direct_child_peak_mib={peak:.1f}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--grants-only", action="store_true", help="skip the 2032 packet trace")
    run(parser.parse_args().grants_only)
