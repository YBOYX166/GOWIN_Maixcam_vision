# Stereo Depth Algorithm Study (`algo_study/`)

Standalone copy of the stereo depth algorithm files isolated from the rest of the SPI/DDR3/ETH/LCD board project.

## Files

| File | Description |
| :--- | :--- |
| `fpga_depth_golden.py` | Pure-integer fixed-point Python Golden Reference Model (`v2.2 grad+med`: 5-path SGM + edge-aware `P2` + 5x5 16-bit Census + 3x3 x-Sobel gradient + ratio uniqueness + single-pass LRC + non-filling 3x3 masked median & 5/9 agree gate). Zero OpenCV black-box stereo/filtering. |
| `stereo_core_v2.v` | Synthesizable Verilog-2005 RTL (`iverilog -Wall -g2005` clean) with strict 1W1R sync BSRAM read latencies, 9-cycle pipelined odd-even transposition median sort (fixes `S_MED_OUT` `-95.6 ns` combinational bubble sort), and explicit 16-bit DDR3 address multiplication (`rd_addr`/`wr_addr` overflow fix). |
| `stereo_core_v2_timing_c1ed5d2.v` | Exact reference copy from `origin/feat/stereo-core-v2-timing` (`c1ed5d2`) which additionally pipelines `S_COST`, `S_FWD`, `S_BWD`, `S_MED`, and removes the `S_HIST_FIN` divider. **Note:** still contains the 10-bit `cur_y * LINE_BEATS` / `out_y * LINE_BEATS` address truncation bug on lines 641, 689, 1557. |
| `stereo_depth_eng_v1.v` | Original working v1 baseline (`3x3` Census, no LRC, `x_B = x_A + d` coordinate). |
| `tb_stereo_core_v2.v` | Strict `iverilog` synthetic testbench (`TRUE_D_PX=8`, half-res `d=4`; verifies `x_cnt==0`, `tex_nz >= 90%`, `exact_d4 >= 90%`, `flat_blk >= 90%`, and `bdr_match >= 90%`). |

## Coordinate Convention

- **`stereo_core_v2` / `fpga_depth_golden.py`**: Left-eye coordinates, **`x_R = x_L - d` (`d >= 0`)**. On `pair1` (`raw_a.png`, `raw_b.png`) after `calibration/result.json` rectification: **`L = rect_b`**, **`R = rect_a`** (`dx_med = +7.2 px`, `dx_max = +43.0 px`).
- **`stereo_depth_eng_v1`**: Searches `x_B = x_A + d`.

## Quick Run Commands

```bash
# 1) Python golden model self-test (synthetic ground truth)
python3 algo_study/fpga_depth_golden.py --selftest

# 2) Python golden model on real captured pair
python3 algo_study/fpga_depth_golden.py --a path/to/raw_a.png --b path/to/raw_b.png

# 3) Verilog RTL simulation (iverilog)
iverilog -Wall -g2005 -o /tmp/tb_v2 algo_study/stereo_core_v2.v algo_study/tb_stereo_core_v2.v
vvp /tmp/tb_v2
```

Expected `tb_stereo_core_v2.v` output:
```text
[TB] DONE! wr_beats=96 invalid_pct=33% x_cnt=0 tex_nz=420/420 exact_d4=420/420 flat_blk=80/84 bdr_match=17/18
[TB] PASS
```

## Known Hardware / RTL Bugs Already Diagnosed

1. **1W1R sync BSRAM 1-cycle-short reads** (fixed in `dc26efe` and `algo_study/stereo_core_v2.v`): `mcr_q` (`min_cost_r`) was read 1 cycle too early, leaving `best_d_r` mostly `0` and killing LRC (`99%` invalid on board).
2. **`S_MED_OUT` combinational bubble sort** (`-95.6 ns`, 123 logic levels, 9.47 MHz): fixed in both `algo_study/stereo_core_v2.v` (9-cycle odd-even sort) and `c1ed5d2` (`S_SORT0..S_SORT8`).
3. **10-bit self-determined `rd_addr`/`wr_addr` multiplication overflow** (`cur_y * LINE_BEATS + beat_idx` inside `{10'd0, ..., 3'b000}` wraps at row 41 on `400x480`): fixed in `algo_study/stereo_core_v2.v`; still unpatched in `stereo_core_v2_timing_c1ed5d2.v`.
