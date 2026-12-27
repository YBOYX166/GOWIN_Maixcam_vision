"""Independent OV5640 Y8 candidate, explicitly selected with MODE=3 and FMT=0.

Retains the vendor's 1892 HTS, 260-write guard and exposure sequence. This
is a real one-byte luminance test, not raw Bayer. The manual PCLK divisor,
pixel sequence and minimum blanking must be measured before using it.
"""
from fractions import Fraction
import json

import sensor
from sensor import VTS, check

MODE = 3
READS = list(sensor.READS)
READS.insert(READS.index(0x4300)+1, 0x501f)


def profile(mode=3):
    check(mode == 3, "select MODE=3 for the isolated Y8 controller")
    hts, multi = 1892, 74
    vco = 24_000_000*multi//3
    pclk = vco//10
    rate = Fraction(pclk, hts*VTS)
    check(vco < 800_000_000 and 40 < rate < 42, "unsafe Y8 clock")
    return dict(mode=mode, width=1280, height=720, hts=hts, vts=VTS,
                multiplier=multi, vco=vco, crystal=24_000_000, prediv=3,
                root_divider=1, system_divider=2, sysclk=pclk,
                expected_dvp_hz=pclk, nominal_fps=float(rate), physical_fps=None,
                line_ticks27=hts*27_000_000/pclk, period_ticks27=float(27_000_000/rate),
                ac50=pclk//(100*hts), ac60=pclk//(120*hts), max_lines=VTS-4,
                active_bytes=1280, assumed_blank_clocks=hts-1280,
                format="Y8", sensor_qualified=False)


def sequence(mode=3):
    cfg = profile(mode)
    def pair(a, x):
        return {a: x>>8, a+1: x&255}
    # 0x501f[2:0]=0 routes ISP YUV, 0x4300[7:4]=1 formats Y8.
    # Manual divider 2 after a 118.4 MHz PLL output gives 59.2 MHz.
    updates = {0x3036: cfg["multiplier"], 0x4300: 0x10, 0x501f: 0,
               0x460c: 0x22, 0x3824: 2,
               **pair(0x3a08, cfg["ac50"]), **pair(0x3a0a, cfg["ac60"]),
               0x3a0e: (VTS-4)//cfg["ac50"], 0x3a0d: (VTS-4)//cfg["ac60"]}
    raw = sensor.sequence(1)
    words = [(w & ~255) + updates.get(w >> 8, w & 255) for w in raw]
    keys = {word >> 8: word & 255 for word in words}
    check(all(keys[k] == v for k, v in updates.items()) and words[4] == words[211] == 0x30364a,
          "Y8 register roster")
    check(len(READS) == 46 and all(n in READS for n in updates), "unchecked Y8 register")
    return words


def patch(body, before, after):
    check(body.count(before) == 1, "incorrect Y8 source marker "+repr(before))
    return body.replace(before, after)


def sensor_sources():
    """Produce the same six filenames as the RGB plan in a separate build.

    Restrict the generated sensor and servo to MODE=3. The default explicit
    MODE=0 is left disabled so this source set cannot boot the RGB profile.
    """
    files = sensor.sensor_sources()
    rom = ["module hd_rom_v20 #(parameter integer MODE=0)(",
           " input wire clk,input wire [8:0] addr,output reg [23:0] data);",
           " always @(posedge clk) begin", "  case(addr)"]
    rom.extend(f"   9'd{i}:data<=24'h{word:06x};" for i, word in enumerate(sequence()))
    rom.extend(["   default:data<=24'hffffff;", "  endcase", " end", "endmodule", ""])
    files[sensor.ROM] = "\n".join(rom).encode()
    key = b"default:startup_mask=0;"
    files[sensor.INIT] = patch(files[sensor.INIT], key, b"16'h501f:startup_mask=8'h07;\n"+key)

    # These timing constants use two byte clocks per HTS in the original
    # integer expression. 270*HTS/592 is identical to 540*HTS/1184.
    top = patch(files["hd_sensor_v20.v"], b"RGB565", b"Y8")
    top = patch(top, b"MODE>=0 && MODE<=2", b"MODE==3")
    top = patch(top, b"RATE10=MODE==0 ? 864 : 944", b"RATE10=1184")
    top = patch(top, b"count>=2560", b"count>=1280")
    top = patch(top, b"count!=2560", b"count!=1280")
    files["hd_sensor_v20.v"] = top
    control = files["hd_phase_v20.v"]
    control = patch(control, b"PCLK10 = MODE==0 ? 864 : 944", b"PCLK10 = 1184")
    check(control.count(b"MODE<0 || MODE>2") == 2, "servo mode")
    files["hd_phase_v20.v"] = control.replace(b"MODE<0 || MODE>2", b"MODE!=3")
    return files


def bench(tb):
    # One extra startup read per eye, before PLL select. Inject a format
    # mux mismatch instead of repeating the second RGB VTS fault.
    for a, b in [(b"expected_read[0:44]", b"expected_read[0:45]"),
                 (b"boot_reads[bus]<45", b"boot_reads[bus]<46"),
                 (b"boot_reads[bus]!=43", b"boot_reads[bus]!=44"),
                 (b"boot_reads[bus]==44", b"boot_reads[bus]==45"),
                 (b"boot_reads[1]!=45", b"boot_reads[1]!=46"),
                 (b"boot_reads[2]!=45", b"boot_reads[2]!=46"),
                 (b"boot_reads[1]!=44", b"boot_reads[1]!=45"),
                 (b"boot_reads[2]!=44", b"boot_reads[2]!=45"),
                 (b"bus==2 && sub==16'h380f", b"bus==2 && sub==16'h501f"),
                 (b"16'h3037:16'h380f", b"16'h3037:16'h501f"),
                 (b"value=8'hd7;startup_fault_injected", b"value=8'h01;startup_fault_injected"),
                 (b"boot=45/45", b"boot=46/46")]:
        tb = patch(tb, a, b)
    return tb


if __name__ == "__main__":
    print(json.dumps(dict(profile=profile(), staged_bytes={k: len(v) for k, v in sensor_sources().items()}),
                     indent=2))
