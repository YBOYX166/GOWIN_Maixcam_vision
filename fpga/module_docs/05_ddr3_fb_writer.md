# `ddr3_fb_writer.v` —— 像素流 → 256 bit 拍 → DDR 双 bank

## 作用
把 `spi_pkt_rx` 输出的“像素字节流”按像素拼成 RGB565，再把 16 个像素拼成一个 256 bit **拍**，通过仲裁器写进 DDR3；同时管理这一路的**双 bank** 和帧完成状态。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `SRC_W` / `SRC_H` | 400 / 480 | 帧大小 |
| `BASE_OFS` | 0 | 本路起始拍地址（A=0，B=24000） |

## 端口

| 名称 | 方向 | 位宽 | 说明 |
|---|---|---|---|
| `clk` / `rst_n` | in | 1 | 100 MHz，低有效 |
| `hdr_valid` / `hdr_w` / `hdr_h` / `hdr_fmt` / `hdr_bpp` / `hdr_bytes` | in | — | 帧头（只在 hdr_valid 拍采样） |
| `pix_valid` / `pix_byte` | in | 1 / 8 | 像素字节流 |
| `frame_done` | in | 1 | 解析器认为整帧结束（校验通过） |
| `disp_bank_sync` | in | 1 | LCD 当前显示 bank（100 MHz 域） |
| `beat_ack` | in | 1 | 仲裁器已收下这一拍 |
| `beat_req` / `beat_addr` / `beat_data` | out | 1 / 29 / 256 | 写 DDR 的请求 |
| `frame_ready` | out | 1 | 至少完成过一帧 |
| `ready_bank` | out | 1 | 最近完成帧所在 bank |
| `wr_bank` | out | 1 | 下一帧要写的 bank |
| `wr_ok` | out | 1 | 当前帧写入是否有效（可继续） |
| `pix_count_dbg` | out | 32 | 当前帧已写像素数（调试） |

## 内部逻辑（分块）

### ① 字节 → 像素（按 bpp）
- `bpp == 2`（RGB565，本工程用的）：两字节合成 `{pix_byte, lo8}`（低字节先）；
- `bpp == 3`（RGB888）：三字节 `r,g,b` → `{r[7:3], g[7:2], b[7:3]}`；
- 其他：按 GRAY8 处理；
- `is_last_byte` 判断当前字节是否是一个像素的最后一个字节。

### ② 16 像素拼 256 bit
- `beat_shift <= {next_pix, beat_shift[255:16]}`（新像素放高 16 bit，先来的被往后挤）；
- 每来 16 个像素（`beat_cnt==15`）→ 推入 FIFO：`beat_new = {next_pix, beat_shift[255:16]}`；
- 结果：像素 0 在 `[15:0]`，像素 15 在 `[255:240]`（和 `ddr3_lcd` 的取法一致）；
- `beat_cnt` 每 16 个清零，`beat_idx` +1（一帧 12000 拍）。

### ③ 4 拍小 FIFO
- `bf_data[0:3]`、`bf_addr[0:3]`、`bf_wp/bf_rp/bf_cnt`；
- `beat_req = !bf_empty`，`beat_addr/beat_data = bf_[rp]`；
- `beat_ack` 弹出；FIFO 满时丢拍（并把整帧 `wr_ok` 清 0）。

### ④ 地址与 bank
```verilog
beat_base  = (BASE_OFS + (wr_bank ? FRAME_BEATS : 0)) << 3;  // 字地址（BL8）
beat_waddr = beat_base + {beat_idx, 3'b000};
```
- **注意**：仲裁器要的是 32 bit **字地址**，所以拍地址要 `<<3`（1 拍 = 8 字）；
- 每帧 12000 拍 → bank1 的起始拍地址 = `BASE_OFS + 12000`。

### ⑤ 帧完成 / 换 bank
- 新帧头（`hdr_valid`）：清坐标/计数，`wr_ok <= !frame_pending && bf_empty && (wr_bank != disp_bank_sync)`（**不能写到正在显示的 bank**）；
- `frame_done`：若 `wr_ok && pix_count==FRAME_PIX && beat_idx==FRAME_BEATS && phase==0` → `frame_pending<=1`，清 `wr_ok`；
- `frame_pending` 且 `bf_empty && !beat_req`（最后一拍也写完了）→
  ```
  ready_bank <= wr_bank;
  frame_ready <= 1;
  wr_bank <= ~wr_bank;
  ```
- 复位后 `wr_bank=1`（第一帧写 bank1，屏幕先显示测试彩条）。

## 关键点
- 任何拍 FIFO 溢出/帧内错误都会 `wr_ok<=0`，这一帧直接作废（不会给 `frame_ready`）；
- `frame_done` 来自解析器，是“整帧可信”的最终依据；即使个别 DATA 包有问题，`wr_ok` 这条链也会兜住；
- `beat_addr` 是字地址（不是拍地址），**这是踩过的坑之一**。
