"""Guard42 low-light arithmetic only. No boards, images, serial ports or files.

The OV5640 register meanings and the Guard42 conventions differ. In particular,
neither a 10-bit storage field nor the auto-gain ceiling defines an optimum
manual gain. See docs/V19_DIM_BUDGET.md for assumptions and test boundaries.
"""
from fractions import Fraction
import json

HZ, SYS, HTS = 78_400_000, 27_000_000, 1896
NOMINAL, MARGIN, CORRECTION = 984, 4, 8
EXPOSURE = NOMINAL - MARGIN
GAIN, AUTO_DEFAULT = 248, 0x3e0
MASK = 0x3ff


def require(condition, description):
    if not condition:
        raise ValueError(description)


def maximum_vts(min_hz, reserve):
    """Largest integer base VTS satisfying F >= min_hz at base+reserve."""
    require(min_hz > 0 and reserve >= 0, "invalid timing requirement")
    limit = HZ // (HTS*min_hz) - reserve
    require(limit > MARGIN, "no exposure budget")
    return limit


def timing(vts, target):
    # Assumes no extra VTS and retains the four-line project guard.
    exposure = vts-MARGIN
    require(1 <= exposure < vts and vts+CORRECTION < (1 << 16), "invalid VTS")
    fps = Fraction(HZ, HTS*vts)
    corrected = Fraction(HZ, HTS*(vts+CORRECTION))
    half = Fraction(SYS*HTS*vts, 2*HZ)
    gain = Fraction(exposure, EXPOSURE)
    band50 = round(Fraction(HZ, HTS*100))
    band60 = round(Fraction(HZ, HTS*120))
    return dict(target_hz=target, vts=vts, lines=exposure, q4=16*exposure,
                fps=round(float(fps), 6), fps_after_plus_8=round(float(corrected), 6),
                fits_plus_8=corrected >= target, half_frame_ticks=round(half),
                max_slow_ppm_plus_8=(1_000_000*(HZ-target*HTS*(vts+CORRECTION)))//HZ,
                shutter_ms=round(exposure*HTS*1000/HZ, 6),
                extra_integration_pct=round(100*float(gain-1), 6),
                max_bands_50_60=[exposure//band50, exposure//band60],
                required_keep_pct=round(100*float(target/fps), 6))


def luma(hi, lo):
    """camera_lines_v9 input-byte slices and truncating 1:2:1 sum."""
    a = (hi & 248) | (hi >> 5)
    g = ((hi & 7) << 5) | ((lo >> 5) << 2) | ((hi >> 1) & 3)
    b = ((lo & 31) << 3) | ((lo >> 2) & 7)
    return (a+2*g+b) >> 2


def extend(value, bits):
    return (value << (8-bits)) | (value >> (2*bits-8))


def codes():
    values = set()
    reverse = 0
    for pair in range(65536):
        hi, lo = divmod(pair, 256)
        # OV5640 v2.01 table 7-15, 0x4300=0x60. Blue is first.
        blue, green, red = pair >> 11, (pair >> 5) & 63, pair & 31
        reference = (extend(red, 5)+2*extend(green, 6)+extend(blue, 5))//4
        actual = luma(hi, lo)
        require(actual == reference, "RGB565 luma mismatch")
        reverse += actual != luma(lo, hi)
        values.add(actual)
    return dict(words=65536, red_blue_name_mismatches_in_luma=0,
                reversed_byte_differences=reverse, distinct_codes=len(values),
                limits=[min(values), max(values)],
                below_16=sorted(i for i in values if i < 16),
                below_33=sorted(i for i in values if i < 33))


def decrease_10(value):
    # Original expression: wire [9:0] g_dn=gain-((gain+10'd3)>>2).
    return value-(((value+3) & MASK) >> 2)


def decrease_wide(value):
    return value-((value+3) >> 2)


def meter_model():
    # Illustrate only the arithmetic of a hypothetical ceiling change.
    # The running design rejects all g > 248 at several independent gates.
    steps = [GAIN]
    while steps[-1] < AUTO_DEFAULT:
        old = steps[-1]
        steps.append(min(AUTO_DEFAULT, old+old//2))
    bad = [g for g in range(16, MASK+1) if decrease_10(g) != decrease_wide(g)]
    return dict(current_code=GAIN, default_auto_ceiling=AUTO_DEFAULT,
                upper_ten_bit_values_with_failed_decrease=bad,
                illustrative_steps=steps, code_ratios=[round(g/GAIN, 6) for g in steps],
                measured_optimum=None)


def budget():
    for target in (40, 30):
        for reserve in (0, CORRECTION):
            k = maximum_vts(target, reserve)
            require(target*HTS*(k+reserve) <= HZ < target*HTS*(k+reserve+1),
                    "VTS integer optimum")
    rows = [timing(v, t) for t, v in (
        (40, NOMINAL), (40, maximum_vts(40, 0)), (40, maximum_vts(40, CORRECTION)),
        (40, 1024), (30, maximum_vts(30, 0)), (30, maximum_vts(30, CORRECTION)),
        (30, 1360))]
    rgb, gains = codes(), meter_model()
    require([r["vts"] for r in rows] == [984, 1033, 1025, 1024, 1378, 1370, 1360],
            "timing table")
    require([r["fits_plus_8"] for r in rows] == [True, False, True, True, False, True, True],
            "missing servo margin")
    require(rows[0]["half_frame_ticks"] == 321256 and rows[0]["q4"] == 15680 and
            Fraction(EXPOSURE*HTS*1000, HZ) == Fraction(237, 10), "Guard42 baseline")
    require(rows[0]["max_bands_50_60"] == [2, 2] and rows[-1]["max_bands_50_60"] == [3, 3],
            "band counts")
    require(rgb["limits"] == [0, 255] and rgb["below_16"] == list(range(0, 16, 2)),
            "low-code quantization")
    require(gains["upper_ten_bit_values_with_failed_decrease"] == [1021, 1022, 1023] and
            gains["illustrative_steps"] == [248, 372, 558, 837, 992], "gain boundaries")
    require(all(decrease_wide(g) < g for g in range(16, MASK+1)), "wide gain monotonicity")
    return dict(board=False, sensor_qualified=False, input_files=0, clock_hz=HZ, hts=HTS,
                exposure_line_us=round(1_000_000*HTS/HZ, 9),
                href_ticks=round(2*SYS*HTS/HZ, 6), rgb565=rgb,
                gains=gains, timing=rows)


if __name__ == "__main__":
    print(json.dumps(budget(), indent=2))
