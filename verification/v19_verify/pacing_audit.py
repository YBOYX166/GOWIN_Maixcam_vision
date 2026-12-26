"""Read-only Guard42 pacing audit. No sockets, device APIs or image/packet files."""
import argparse
from bisect import bisect_right
from dataclasses import dataclass
from hashlib import sha256
import json
from math import gcd
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2] / ".sim_out" / "v19"
PIXELS, FPS, MHZ = 640 * 480, 42.02252, 125
WINDOWS = (50, 100, 250, 500, 1000, 2000, 4000, 6000, 10000)
SOURCE = "board19_arrivals_20261226_110537_710196_s1"
BASE = "guard42_20261226_124022_957014_s1"
TX = "osr3_tx_20261226_201642_178760"
OLD_STREAM = "d43be56b1191823febe170980440ffe3523e825658ce90c346357411bf55f336"
OLD_RECEIPT = "b597513656d61127735ece009595f7f52eac0c460b94ad8cd8e96a7ef339dc13"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(name, digest):
    path = ROOT / name
    require(path.resolve() == path and path.stat().st_size < 8_000_000, "unexpected evidence path")
    data = path.read_bytes()
    require(sha256(data).hexdigest() == digest.lower(), "changed " + name)
    return data.decode("utf-8")


@dataclass(frozen=True)
class Layout:
    pixels: int
    count: int
    payload: int
    period: int
    floor: int
    latency: int
    bits: int
    pad: int

    @property
    def gmii(self):
        return self.payload + 54  # preamble/SFD + Ethernet + IPv4 + UDP + FCS

    def budget(self):
        wire = self.gmii + 12
        pps = self.count * FPS
        useful = PIXELS * self.bits // 8 + 12792 * 8 + 64
        require(useful + self.pad + 32 * self.count == self.payload * self.count, "byte accounting")
        require(self.count == (PIXELS + self.pixels - 1) // self.pixels and
                self.payload + 28 <= 1500 and wire <= self.floor <= self.period, "invalid layout")

        def envelope(ticks):
            return dict(period_us=ticks/MHZ, idle_us=(ticks-self.gmii)/MHZ,
                        wire_Mbps=round(1000*wire/ticks, 6),
                        peak=[(w*MHZ+ticks-1)//ticks for w in WINDOWS],
                        depth_256_ms=256*ticks/MHZ/1000)

        cycle = 32 // gcd(32, self.count)
        residues = [(i * self.count) % 32 for i in range(1, cycle + 1)]
        require(len(set(residues)) == cycle and residues[-1] == 0, "wake cycle")
        return dict(packets=self.count, payload_bytes=self.count*self.payload, wire_bytes=self.count*wire,
                    packets_per_second=round(pps, 6), wire_Mbps=round(8*wire*pps/1e6, 6),
                    active_us=self.count*self.gmii/MHZ, slot_us=self.count*self.period/MHZ,
                    nominal_free_us=round(1e6/FPS-self.count*self.period/MHZ, 6),
                    ring_mean_ms=round(16384000/pps, 6), aligned_every=cycle,
                    normal=envelope(self.period), drain_bound=envelope(self.floor))


OSR2 = Layout(240, 1280, 1312, 2160, 1381, 2, 40, 0)
OSR3 = Layout(288, 1067, 1424, 2592, 1582, 90, 36, 464)


def rows(text, key):
    return [tuple(map(int, line.split()[1:])) for line in text.splitlines() if line.startswith(key + " ")]


def peaks(starts):
    return [max(i+1-bisect_right(starts, t-w*MHZ) for i, t in enumerate(starts)) for w in WINDOWS]


def timing(fmt, starts):
    n, length = fmt.count, fmt.gmii
    require(len(starts) >= 2*n and len(starts) % n == 0, "incomplete frames")
    require(all(b-a >= fmt.period for a, b in zip(starts, starts[1:])), "unexpected early grant")
    inside = [b-a for i, (a, b) in enumerate(zip(starts, starts[1:]), 1) if i % n]
    across = [starts[i]-starts[i-1] for i in range(n, len(starts), n)]
    spans = [b-a+length for a, b in zip(starts[::n], starts[n-1::n], strict=True)]
    # For every inter-frame boundary try all nonzero queue phases, one completion
    # at a time with the consumer asleep after the last batch. Fixed sizes make
    # start-to-start and last-byte-to-last-byte time differences identical.
    waits = [starts[i+31-r]-starts[i-1] for i in range(n, len(starts), n) for r in range(1, 32)]

    def bounds(ticks, offset=0):
        return [(f(ticks)-offset)/MHZ for f in (min, max)]

    return dict(frames=len(spans), within_start_us=bounds(inside), within_idle_us=bounds(inside, length),
                between_start_us=bounds(across), between_idle_us=bounds(across, length), span_us=bounds(spans),
                peak=peaks(starts), no_hint_nonzero_phase_us=bounds(waits),
                no_hint_nonzero_mean_us=round(sum(waits)/len(waits)/MHZ, 6))


def replay(fmt, source):
    # First TX edge after a write, plus three ticks for synchronization/issue.
    # Use a fixed period only while the high-water path is provably inactive.
    commits = {i: t for i, t, _ in rows(source, "OK")}
    writes = [t if i % PIXELS else commits[i] for i, t, _ in rows(source, "WR")
              if (i % PIXELS) % fmt.pixels == 0]
    require(list(commits) == [i*PIXELS for i in range(1, 6)] and len(writes) == 5*fmt.count and
            writes[fmt.count-1::fmt.count] == list(commits.values()), "wrong commit phase")
    grants = []
    for t in writes:
        grants.append(max(t + 3, grants[-1] + fmt.period if grants else 0))
    # Mirror the conservative 14-tick return-pointer allowance of board19_pacing.
    released = [t+fmt.floor-2+14 for t in grants]
    peak = max(i+1-bisect_right(released, t) for i, t in enumerate(writes))
    require(peak < 26, "drain requires the full scheduler")
    starts = [t+fmt.latency for t in grants]
    age = max(t+fmt.gmii-c for t, c in zip(starts[fmt.count-1::fmt.count], commits.values(), strict=True))
    return starts, dict(fifo_bound=peak, max_commit_to_end_us=age/MHZ, **timing(fmt, starts))


def stream(fmt, trace):
    starts = [t for t, in rows(trace, "MAC")]
    tails = rows(trace, "TAIL")
    total, = rows(trace, "TOTAL")
    slots, = rows(trace, "SLOT")
    gaps = [b-a for a, b in zip(starts, starts[1:])]
    require(len(starts) == 50*fmt.count and total[:3] == (50, len(starts), len(starts)*fmt.gmii)
            and 0 < total[3] < 26 and slots == (min(gaps), max(gaps), 0, len(gaps)), "stream totals")
    require([(i, t) for i, t, _ in tails] == [(i, t+fmt.gmii) for i, t in
            enumerate(starts[fmt.count-1::fmt.count], 1)], "tail timing")
    fps = MHZ*1e6*49/(tails[-1][1]-tails[0][1])
    require(41.99 < fps < 42.06, "frame rate")
    return dict(fifo_peak=total[3], tail_fps=round(fps, 7), **timing(fmt, starts))


def completed(run, digest, expected):
    require(re.fullmatch(r"osr3_guard42_[0-9]{8}_[0-9]{6}_[0-9]{6}_s[123]", run) and
            re.fullmatch(r"[A-Fa-f0-9]{64}", digest), "expected run and packets.json SHA-256")
    root = "board19_osr3_pins_" + run[5:]
    saved = json.loads(read(root + "/packets.json", digest))
    require(saved["synthetic"] is True and saved["physical"] is False and saved["run"] == run
            and saved["reference"] == OLD_RECEIPT and saved["stream_reference"] == OLD_STREAM
            and (saved["complete"], saved["rejected"], saved["continuous"]) == (34, 6, 50)
            and [r["case"] for r in saved["tests"]] == [*range(8), "stream"], "wrong synthetic run")
    first, last = saved["tests"][0], saved["tests"][-1]
    sample = read(root + "/0/trace.txt", first["trace"])
    require([t for t, in rows(sample, "MAC")] == expected, "case 0 differs from 288-pixel replay")
    trace = read("board19_osr3_stream_" + run[5:] + "/trace.txt", last["trace"])
    record = stream(OSR3, trace)
    require(record["peak"][1] == last["peak_100us"] == 5 and record["peak"][4] == last["peak_1ms"] == 49
            and record["fifo_peak"] == last["fifo"] and last["packets"] == 53350, "timing summary differs")
    return dict(run=run, packets_sha256=digest.lower(), **record)


def evidence(extra):
    source = read(SOURCE + "/trace.txt", "169e1c6b5d58c972bb69c6c6b913c0b7ad097469a85e2398f223e518ccd87fff")
    reference = read("board19_osr2_pins_" + BASE + "/0/trace.txt",
                     "58ab091477e6bd312ad0330eaabd24746d708aa9e63955978b78005632f1636b")
    old, short = replay(OSR2, source)
    require(old == [t for t, in rows(reference, "MAC")], "OSR2 control replay mismatch")
    new, forecast = replay(OSR3, source)
    long = read("board19_osr2_stream_" + BASE + "/trace.txt",
                "fa03d2864ef91e90e6680c84a6f104e06ab4adfeb39347591f327871ebdc3dde")
    sample = read(TX + "/slots.txt", "8c3b499bb59dec37d2d937d27a80db9d3a89d2e40d02c7d2787512b43baeb91a")
    slots = [tuple(map(int, line.split())) for line in sample.splitlines()]
    require([phase for phase, _, _ in slots] == [1]*1071 + [3]*27 and
            all(n == OSR3.gmii for _, _, n in slots), "unexpected TX fixture")
    stress = [t for phase, t, _ in slots if phase == 3]
    require([b-a for a, b in zip(stress, stress[1:])] == [1582]*3+[2592]*23, "wrong emergency gaps")
    result = dict(osr2_5_replay=short, osr2_50_rtl=stream(OSR2, long), osr3_5_replay=forecast,
                  osr3_stress=dict(packets=len(stress), short=3, peak_100us=peaks(stress)[1]))
    if extra:
        result["osr3_50_rtl"] = completed(*extra, new)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", action="store_true", help="check pinned synthetic timing logs")
    parser.add_argument("--stream", nargs=2, metavar=("RUN", "PACKETS_SHA256"),
                        help="also check a completed OSR3 synthetic run with its pinned packets.json digest")
    args = parser.parse_args()
    result = dict(physical=False, fps=FPS, window_us=WINDOWS, osr2=OSR2.budget(), osr3=OSR3.budget())
    if args.evidence or args.stream:
        result["synthetic"] = evidence(args.stream)
    print(json.dumps(result, indent=2, allow_nan=False))
