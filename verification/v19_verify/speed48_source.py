"""OSR3 speed48 digital experiment. No source export, synthesis or device mode.

load_verified() checks the sealed *parent* only. transform() and constraints()
are pure. A new PDS project, flight receipt or alias is never created here.
"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import re

PARENT = "osr3_guard42_20261226_203545_327245_s1"
ASSEMBLY = "5b63873fd91330e70513713c326faa6dbc5a8114ad568fc6db10748230867e0e"
TOOLS = "85134d8409c458552e62c51065a52960358cfc6e4c2b7a2528ebb68e18945832"
PARENT_INPUTS = "f8cbe7d1d521f422045b2c0dc0c9baf044032e585d6686beff81c9b0b3b16c41"
SOURCE_MAP = "27272e87ccae826f024e19fb7de55ec73c17d4ea5361af8b0f240ab723d23d55"
PANEL_MAP = "a4fcfaa4a01f904f5bac8d474569f31331feda961109e572e0dafdc67a4ced13"
ROM, INIT = "ov5640_init_rom_v4.v", "ov5640_dual_init_sync.v"
BOARD, PATH, IO = "contest_board_v9.v", "contest_path_v9.v", "io_v8.fdc"
CHANGED = (ROM, INIT, BOARD, PATH, IO)
XTAL, PCLK, SYS, TX = 24_000_000, 89_600_000, 27_000_000, 125_000_000
HTS, VTS, PERIOD, WAIT, PACKETS = 1896, 984, 2304, 14000, 1067
# Deliberately synthetic limits. No implication of measured crystal accuracy.
TOL = Fraction(3, 1000)
HREF = Fraction(2 * SYS * HTS, PCLK)
FRAME = Fraction(SYS * HTS * VTS, PCLK)
HMIN, HMAX = int(HREF / (1 + TOL)), math.ceil(HREF / (1 - TOL))
FMIN, FMAX = int(FRAME / (1 + TOL)), math.ceil(FRAME / (1 - TOL))
HALF = (FMIN - 1) // 2   # strictly below half the minimum accepted period
STA_PS = 11_120
BLOCKERS = (
    "no physical oscillator, PLL / root / duty-cycle or exposure qualification",
    "no measured DVP min/max input delays, board skew, CDC or multi-corner STA",
    "no 89.6 MHz VTS response, lock, restart or low-light evidence on either eye",
    "no full dual-DVP, final-tail, CRC, queue, raw XYZ or HDMI speed48 sign-off",
    "no new rate identity or independently qualified receiver / browser replay",
)


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(files):
    if type(files) is not dict or any(type(k) is not str or type(v) is not bytes
                                      for k, v in files.items()):
        raise ValueError("expected a flat dict of immutable source bytes")
    hashes = {k: sha(v) for k, v in files.items()}
    return sha(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode("ascii"))


def load_verified():
    """Use the real Guard42 verifier but never its build, tool or pin runners."""
    import board19_osr3_stage as stage
    d = stage.run_path(PARENT)
    manifest = stage.verify(d)
    proof = stage.folder(d, "receipts") / "inputs.json"
    inp = json.loads(stage.pinned(proof, PARENT_INPUTS))
    _check(sha(stage.raw(d / "assembly.json")) == ASSEMBLY and
           manifest["toolchain"] == TOOLS and manifest["firmware"] == "OSR3_GUARD42" and
           manifest["guard42"] is True and manifest["calibration_epoch"] == 99 and
           (manifest["slot_ticks"], manifest["packet_count"], manifest["high_water"]) ==
           (2592, PACKETS, 26), "wrong sealed OSR3 parent")
    _check((inp["assembly"], inp["tools"], inp["run"]) == (ASSEMBLY, TOOLS, PARENT)
           and inp["physical"] is False and inp["external_pass"] is None and
           (inp["synthetic_exposures"], inp["rejected"], inp["scans"]) == (84, 6, 126),
           "wrong parent preflight evidence")
    files = {n: stage.raw(d / "src" / n) for n in manifest["hdl"]}
    panel = stage.raw(d / stage.panel.NAME / "panel.fdc")
    _check(digest(files) == SOURCE_MAP and sha(panel) == PANEL_MAP, "parent moved during read")
    return files, panel


def _one(data, before, after):
    _check(data.count(before) == 1, "non-unique or missing speed48 edit")
    return data.replace(before, after)


def _clock_edits(data):
    _check(STA_PS * PCLK * (1 + TOL) <= 10**12, "camera STA too slow")
    for n in (1, 2):
        port = "{cam%d_pclk}" % n
        src = ("create_clock -name %s [get_ports %s] -period {12.755}" % (port, port)).encode()
        data = _one(data, src, src.replace(b"12.755", f"{STA_PS/1000:.3f}".encode()))
    return data


def constraints(panel):
    """Change the two panel clock periods only. Still lacks measured IO constraints."""
    _check(type(panel) is bytes and sha(panel) == PANEL_MAP, "wrong sealed panel constraints")
    return _clock_edits(panel)


# ROM indices matter. The stale second multiplier write is otherwise easy to miss.
# Anti-banding steps use the same floor convention as board19_sensor.budget().
_EDITS = ((4, 0x303662, 0x303638), (5, 0x303713, 0x303703),
          (211, 0x303662, 0x303638), (241, 0x3A099E, 0x3A09D8), (243, 0x3A0B59, 0x3A0B89))
# Read the actual SCCB response in both eyes before selecting the PLL. The
# original power, PLL, PAD, wake, flip, shutter and runtime VTS checks stay on.
EXTRA_READS = (*range(0x3800, 0x3810), 0x3814, 0x3815, 0x3824, 0x4300, 0x460C,
               0x3A02, 0x3A03, 0x3A08, 0x3A09, 0x3A0A, 0x3A0B, 0x3A0D, 0x3A0E, 0x3A14, 0x3A15)


def words(data):
    entries = re.findall(rb"9'd(\d+): data <= 24'h([a-fA-F0-9]{6});", data)
    _check([int(i) for i, _ in entries] == list(range(260)), "unexpected ROM layout")
    return tuple(int(w, 16) for _, w in entries)


def _rom(data):
    for i, before, after in _EDITS:
        fmt = f"9'd{i}: data <= 24'h%06X;".encode()
        data = _one(data, fmt % before, fmt % after)
    seq = words(data)
    _check(seq[1:6] == (0x300882, 0x300842, 0x303714, 0x303638, 0x303703)
           and seq[211] == seq[4] and seq[-1] == 0x310303, "unsafe PLL selection order")
    regs = {w >> 8: w & 255 for w in seq}
    pair = lambda a: (regs[a] << 8) + regs[a+1]
    _check([pair(a) for a in range(0x3800, 0x3810, 2)] == [0, 4, 2623, 1947, 640, 480, HTS, VTS]
           and [regs[a] for a in (0x3034, 0x3035, 0x3108, 0x3814, 0x3815, 0x3820, 0x3821,
                                  0x3824, 0x4300, 0x460C)] ==
           [0x1A, 0x11, 1, 0x31, 0x31, 0x47, 1, 2, 0x60, 0x22], "changed optical format")
    vco = Fraction(XTAL * regs[0x3036], regs[0x3037] & 15)
    _check(vco == 448_000_000 and vco / (1 + (regs[0x3037] >> 4)) / 5 == PCLK,
           "wrong conditional sensor frequency")
    _check(pair(0x3A02) == pair(0x3A14) == VTS-4 and
           all(pair(addr) == PCLK // (ac * HTS) and regs[steps] == (VTS-4)//pair(addr)
               for addr, ac, steps in ((0x3A08, 100, 0x3A0E), (0x3A0A, 120, 0x3A0D))),
           "inconsistent synthetic exposure limits")
    return data

# This top remains electrically inhibited by default. Even with the simulation
# switch set, synthesis preprocessing must never act as an enable.
INHIBIT = b"""    wire camera_startup_fault;
    wire speed48_model = 1'b0
    // synthesis translate_off
`ifdef SPEED48_DIGITAL_ONLY
`ifndef SYNTHESIS
        | 1'b1
`endif
`endif
    // synthesis translate_on
        ;"""

# Keep the servo independent of rate admission. Correcting one eye may perturb
# a period; reacquire only on four full, normal intervals in both eyes.
MONITOR = f"""
module speed48_monitor(
    input wire clk,rst,enable,line_valid,pair_valid,
    input wire [31:0] line_left,line_right,
    input wire [63:0] pair_left,pair_right,now_tick,
    output wire line_ok,output wire qualified
);
    reg [63:0] prev_l,prev_r;
    reg seen;
    reg [2:0] streak;
    wire [63:0] dl=pair_left-prev_l,dr=pair_right-prev_r;
    wire [63:0] age_l=now_tick-prev_l,age_r=now_tick-prev_r;
    assign line_ok=line_valid && line_left>={HMIN} && line_left<={HMAX} &&
                   line_right>={HMIN} && line_right<={HMAX} &&
                   line_left<=line_right+4 && line_right<=line_left+4;
    wire valid_period=dl>={FMIN} && dl<={FMAX} && dr>={FMIN} && dr<={FMAX};
    // Allow at most one extra HREF for the peer and descriptor latency.
    wire stale=age_l>{FMAX+HMAX} || age_r>{FMAX+HMAX};
    assign qualified=!rst && enable && line_ok && seen && !stale && streak==4 &&
                     (!pair_valid || valid_period);
    always @(posedge clk)begin
        if(rst || !enable || !line_ok)begin
            prev_l<=0;prev_r<=0;seen<=0;streak<=0;
        end else if(pair_valid)begin
            prev_l<=pair_left;prev_r<=pair_right;seen<=1;
            if(!seen || !valid_period || stale)streak<=0;
            else if(streak<4)streak<=streak+1'b1;
        end else if(stale)begin seen<=0;streak<=0;end
    end
endmodule
""".encode()

_INSTANCE = b"""    wire line_ok,speed48_rate;
    speed48_monitor speed48_check(
        clk,rst,speed48_model && init_done && ae_locked && !vts_failed &&
        !camera_startup_fault && !vts_fault && !init_err_flags,
        line_valid,pair_valid,line_left,line_right,pair_tL,pair_tR,mono_time,line_ok,speed48_rate);"""


def _board(data):
    data = _one(data, b"    wire camera_startup_fault;", INHIBIT)
    for eye in (1, 2):
        before = f"assign cam{eye}_reset = ".encode()
        data = _one(data, before, before + b"speed48_model && ")
    data = _one(data, b".rst(rst || !cam_por[19])", b".rst(rst || !speed48_model || !cam_por[19])")
    data = _one(data, b".LINE_CYCLES(1306), .MAX_SKEW_CYC(321256)",
                f".LINE_CYCLES({round(HREF)}), .MAX_SKEW_CYC({HALF})".encode())
    data = _one(data, b"    wire line_ok = line_valid && line_left<=line_right+4 && line_right<=line_left+4;",
                _INSTANCE)
    data = _one(data, b"wire stream_ok=exact_sync", b"wire stream_ok=speed48_rate && exact_sync")
    return data + MONITOR


def transform(files):
    """Transform the exact 66 inputs in memory. No staging or signing."""
    _check(digest(files) == SOURCE_MAP, "need the complete sealed OSR3 Guard42 source map")
    out = dict(files)
    out[ROM] = _rom(files[ROM])
    default = b"            default:startup_mask=0;"
    reads = b"".join(f"            16'h{a:04x}:startup_mask=8'hff;\n".encode() for a in EXTRA_READS)
    out[INIT] = _one(files[INIT], default, reads + default)
    out[BOARD] = _board(files[BOARD])
    engine = _one(files[PATH], b".AW(5),.PERIOD(2592),.HIGH(26)",
                  f".AW(5),.PERIOD({PERIOD}),.HIGH(26)".encode())
    out[PATH] = _one(engine, b"pair_boundary_v9 boundary(",
                     f"pair_boundary_v9 #(.LIMIT({WAIT})) boundary(".encode())
    out[IO] = _clock_edits(files[IO])
    _check(set(CHANGED) == {k for k in files if out[k] != files[k]}, "unexpected source delta")
    return out


def budget():
    fps = Fraction(SYS, 1) / FRAME
    _check(PERIOD * PACKETS * SYS < TX * FMIN and WAIT < 13 * HMIN, "transport or line slots")
    return dict(parent=PARENT, stage="simulation_only", hardware_enabled=False, physical_pass=None,
                sta_pass=None, blocked_by=BLOCKERS, pclk_hz=PCLK, pclk_sta_ps=STA_PS,
                assumed_clock_ppm=int(TOL * 1_000_000), nominal_fps=float(fps),
                h_ticks=[HMIN, HMAX], pair_ticks=[FMIN, FMAX], max_skew_ticks=HALF, wait_ticks=WAIT,
                shutter_us=float(Fraction(1_000_000 * HTS * (VTS - 4), PCLK)),
                osr3_period=PERIOD, packets_per_frame=PACKETS, pps=float(fps * PACKETS),
                wire_mbps=float(fps * PACKETS * (1478+12) * 8 / 1_000_000),
                nominal_tx_limit_fps=TX/(PERIOD * PACKETS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="read-only verification and in-memory delta")
    args = parser.parse_args()
    report = budget()
    if args.check:
        before, panel = load_verified()
        trial = transform(before)
        report.update(changed=sorted(CHANGED), synthetic_map=digest(trial),
                      synthetic_panel=sha(constraints(panel)))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
