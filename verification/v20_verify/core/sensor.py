"""Generate isolated guarded RGB565 720p camera sources. No physical writes."""
from __future__ import annotations
from fractions import Fraction
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HD = ROOT/"hardware"
SOURCE = HD/"pds_board_vga64/live_uart_dual/rtl"
V19 = HERE.parents[1]/"v19_verify"
MODES = (0, 1, 2)
VTS = 750
ROM = "hd_rom_v20.v"
INIT = "hd_init_v20.v"
EXTRA_READS = (*range(0x3800, 0x3810), 0x3814, 0x3815, 0x3824, 0x4300, 0x460C,
               0x3A02, 0x3A03, 0x3A08, 0x3A09, 0x3A0A, 0x3A0B, 0x3A0D, 0x3A0E, 0x3A14, 0x3A15)
READS = [0x3008, 0x3103, 0x3039, 0x3037, 0x3036, 0x3037, 0x3034, 0x3035, 0x3108,
         0x4300, 0x3008, 0x3035, 0x3036, 0x3814, 0x3815, *range(0x3800, 0x3810),
         0x3A02, 0x3A03, 0x3A08, 0x3A09, 0x3A0A, 0x3A0B, 0x3A0E, 0x3A0D,
         0x3A14, 0x3A15, 0x460C, 0x3824, 0x3103, 0x3008]


def check(value, why):
    if not value:
        raise ValueError(why)


def normalize(p):
    return p.read_bytes().replace(b"\r\n", b"\n")


def profile(mode):
    check(mode in MODES, "unknown HD sensor mode")
    hts, multi = (1512 if mode == 2 else 1892), (54 if mode == 0 else 59)
    vco = 24_000_000*multi//3
    # 3035=21, 3037=03, 3034=1a, 3108=01. The automatic RGB565 serializer
    # is expected to produce two PCLKs per pixel. Verify on both real eyes.
    sysclk = vco//10
    pclk = 2*sysclk
    rate = Fraction(sysclk, hts*VTS)
    check(vco < 800_000_000 and pclk*1002 < 96_000_000*1000, "clock bounds")
    return dict(mode=mode, width=1280, height=720, hts=hts, vts=VTS,
                multiplier=multi, vco=vco, crystal=24_000_000, prediv=3,
                root_divider=1, system_divider=2, sysclk=sysclk,
                expected_dvp_hz=pclk, nominal_fps=float(rate), physical_fps=None,
                line_ticks27=hts*27_000_000/sysclk, period_ticks27=float(27_000_000/rate),
                ac50=sysclk//(100*hts), ac60=sysclk//(120*hts), max_lines=VTS-4,
                active_bytes=2560, assumed_blank_clocks=hts*2-2560,
                format="RGB565", sensor_qualified=False)


def sequence(mode):
    p = profile(mode)
    # Reuse the pre-crop ISP table. Select the HD timing and window bytes
    # from the repository's 720p vendor ROM.
    base = normalize(SOURCE/"ov5640_init_rom_v4.v")
    records = re.findall(rb"9'd(\d+): data <= 24'h([0-9A-Fa-f]{6});", base)
    check([int(n) for n, _ in records] == list(range(260)), "changed VGA ROM layout")
    words = [int(v, 16) for _, v in records]
    legacy = normalize(HD/"vendor/ov5640_fmc_demo/reg_config.v")
    table = {int(k): int(v, 16) for k, v in re.findall(
        rb"(?m)^\s*(\d+)\s*:reg_data\s*<=\s*24'h([0-9a-fA-F]{6})", legacy)}
    words[210:259] = [table[i] for i in range(308, 357)]
    # Guard42 startup. Select the PLL only AFTER both frequency controls
    # have been read back. Repeat the multiplier with the same new value.
    mul = 0x303600+p["multiplier"]
    words[:6] = [0x310311, 0x300882, 0x300842, 0x303714, mul, 0x303703]
    words[9] = 0x303521
    words[209], words[211], words[259] = 0x300842, mul, 0x310303

    def pair(address, value):
        return {address: value//256, address+1: value % 256}

    updates = {**pair(0x380c, p["hts"]), **pair(0x380e, VTS),
               **pair(0x3a02, VTS-4), **pair(0x3a14, VTS-4),
               **pair(0x3a08, p["ac50"]), **pair(0x3a0a, p["ac60"]),
               0x3a0e: (VTS-4)//p["ac50"], 0x3a0d: (VTS-4)//p["ac60"]}
    words = [(w & ~255)+updates.get(w >> 8, w & 255) for w in words]
    final = {w >> 8: w & 255 for w in words}
    pairs = [256*final[a]+final[a+1] for a in range(0x3800, 0x3810, 2)]
    check(pairs == [0, 250, 2623, 1705, 1280, 720, p["hts"], VTS], "HD window")
    check(all(final[k] == v for k, v in updates.items()), "timing or anti-banding")
    check([final[k] for k in (0x3034, 0x3035, 0x3036, 0x3037, 0x3108, 0x4300, 0x460c,
                              0x3820, 0x3821, 0x3814, 0x3815, 0x3824)] ==
          [0x1a, 0x21, p["multiplier"], 3, 1, 0x60, 0x20, 0x47, 0, 0x31, 0x31, 4], "HD format")
    check([i for i, w in enumerate(words) if w == 0x310303] == [259] and
          0x300802 not in words and words[211] == words[4] and
          [w >> 8 for w in words[2:] if w >> 8 in EXTRA_READS] == [r for r in READS if r in EXTRA_READS],
          "unguarded or unexpected sensor write sequence")
    return words


def rom():
    out = ["module hd_rom_v20 #(parameter integer MODE=0)(",
           " input wire clk,input wire [8:0] addr,output reg [23:0] data);",
           " always @(posedge clk) begin", "  case(addr)"]
    for n, values in enumerate(zip(*(sequence(m) for m in MODES))):
        a, b, c = (f"24'h{word:06x}" for word in values)
        expr = a if a == b == c else f"MODE==0 ? {a} : MODE==1 ? {b} : {c}"
        out.append(f"   9'd{n}:data<={expr};")
    out.extend(["   default:data<=24'hffffff;", "  endcase", " end", "endmodule", ""])
    return "\n".join(out).encode()


def controller():
    # Import the existing Guard42 source transformation alone. Do not
    # resolve or access any historical .sim_out runs.
    sys.path.insert(0, str(V19))
    try:
        import stage_osr2_guard as guard
    finally:
        sys.path.pop(0)
    edit = guard.patch
    body = guard.controller(normalize(SOURCE/"ov5640_dual_init_sync.v")).replace(b"\r\n", b"\n")
    body = edit(body, b"module ov5640_dual_init_sync #(", b"module hd_init_v20 #(parameter integer MODE=0,")
    body = edit(body, b"ov5640_init_rom_v4 u_rom", b"hd_rom_v20 #(.MODE(MODE)) u_rom")
    key = b"default:startup_mask=0;"
    checks = b"".join(f"16'h{r:04x}:startup_mask=8'hff;\n".encode() for r in EXTRA_READS)
    body = edit(body, key, checks+key)
    # Enforce VTS headroom when a shutter sample comes from auto exposure.
    # Clip gains before they enter either held group or the readback oracle.
    marker = b"    reg [7:0]  exp_rb;"
    body = edit(body, marker, marker+b"""
    wire [19:0] captured_e={ae_e0[3:0],ae_e1,ae_e2};
    wire [9:0] captured_g={ae_g0[1:0],rsp_rdata[7:0]};
    wire [19:0] legal_e=captured_e<16 ? 20'd16 : captured_e>11936 ? 20'd11936 : captured_e;
    wire [9:0] legal_g=captured_g<16 ? 10'd16 : captured_g>248 ? 10'd248 : captured_g;
""")
    body = edit(body, b"4'd4: ae_g1 <= rsp_rdata[7:0];", b"""4'd4: begin
                                {ae_e0,ae_e1,ae_e2}<={4'd0,legal_e};
                                {ae_g0,ae_g1}<={6'd0,legal_g};
                            end""")
    return body


def sensor_sources():
    return {"i2c_master.v": (SOURCE/"i2c_master.v").read_bytes(), INIT: controller(), ROM: rom(),
            **{name: (HD/"fpga_sys"/name).read_bytes() for name in (
                "hd_sensor_v20.v", "hd_phase_v20.v", "pair_timestamp_v6.v")}}


if __name__ == "__main__":
    print(json.dumps(dict(profiles=[profile(m) for m in MODES],
                          staged_bytes={k: len(v) for k, v in sensor_sources().items()}), indent=2))
