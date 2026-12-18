#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
out=$(mktemp -d /tmp/spi_sim.XXXXXX)
verilator --binary -CFLAGS -std=c++20 --timing -j 4 -Wno-fatal -Wno-PINMISSING --Mdir "$out" --top-module tb_lcd_writer sim/tb_lcd_writer.sv src/ddr3_lcd.v src/ddr3_fb_writer.v src/dpram_async.v
"$out/Vtb_lcd_writer"
