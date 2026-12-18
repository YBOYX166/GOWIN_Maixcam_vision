> ⚠️ 本文为早期（480×800 竖屏阶段）文档，部分内容已过时；**当前以 `module_docs/` 为准**。

# BX72 / MaixCAM2 双路 SPI 视频工程 —— 模块级详细说明

> 以当前仓库源码为准（最后修改：480×800 / 480×400 源、双路独立、UART 调试版）。
> 这份文档按“每个模块一节”写，包含端口、参数、时钟域、内部逻辑、地址、握手和已知坑。

---

## 0. 当前系统一句话

- **屏**：按 **480×800 竖屏** 驱动（H total 525 / V total 1056 / 33.33MHz）。
- **输入**：两路 MaixCAM2，各自 **480×400 RGB565**，13MHz SPI，独立 SCK/MOSI/CS。
- **显示**：上 480×400 = 相机 A，下 480×400 = 相机 B，1:1 不缩放。
- **缓存**：DDR3，每路双 bank；A 的 bank 在地址 0/12000 拍，B 基址由 DDR 地址单位核验后再确定。
- **调试**：FPGA 板载 USB-UART（N14，115200），每秒打印 A/B 的 bytes/hdr/done/magic/pix/rdy。
- **当前 bitstream**：`0x0000464A`（最后一次烧录；源码里之后还做了行缓存地址位宽从 9 改 10 的清理）。

> 注意：源码里的 UART 字段标的是 `crc=`，但 top 现在把 `dbg_a_magic` / `dbg_b_magic` 接到了 `a_crc/b_crc`，所以串口里的 **`crc=` 实际显示的是 magic 计数**，不是 CRC 错误数。

---

## 1. `src/top.v` —— 顶层

### 1.1 顶层端口

| 端口 | 方向 | 说明 |
|---|---|---|
| `Clk` | in | 50MHz 板载时钟 Y18 |
| `Rst_n` | in | KEY2 V17，低有效 |
| `Gpio0[35:0]` | inout | P1，LCD 控制/数据 |
| `Gpio1[35:0]` | inout | P2，SPI A/B + LCD_R5 + 状态 |
| `Led[1:0]` | out | LED0=DDR3 校准，LED1=任意一路有帧 |
| `uart_tx` | out | N14，FPGA → USB-UART |
| `ddr_addr[14:0]` | out | DDR3 A0~A14 |
| `ddr_bank[2:0]` | out | BA0~2 |
| `ddr_cs/ras/cas/we/ck/ck_n/cke/odt/reset_n` | out | DDR3 控制 |
| `ddr_dm[3:0]` | out | DDR3 DM |
| `ddr_dq[31:0]` | inout | DDR3 DQ |
| `ddr_dqs[3:0]` / `ddr_dqs_n[3:0]` | inout | DDR3 DQS |

### 1.2 时钟/复位链

```
50MHz Clk
  └─ sys_pll
       ├─ lcd_pclk  33.33MHz  -> LCD 时序 + 行缓存读
       ├─ mem_clk   400MHz    -> DDR3 IP memory_clk
       ├─ spi_clk   100MHz    -> 只用于上电计数器（POR）
       └─ lock
```

- `por_cnt` 在 `spi_clk` 域计数 1,000,000 拍（约 10ms），产生 `por_n`。
- `rst_ddr_n = Rst_n & pll_lock & por_n` 给 DDR3 IP。
- DDR3 IP 输出 `ddr_clk_out`（100MHz 用户时钟）和 `ddr_init_calib`。
- `por_ddr_n` 在 `ddr_clk_out` 域再数 100,000 拍；`rst_vid_n = por_ddr_n & ddr_init_calib` 给两路视频逻辑。
- `rst_lcd_base_n` 由 `Rst_n & pll_lock & por_n` 在 `lcd_pclk` 域同步 4 级得到。

> 也就是说：DDR3 没校准完成（`I=0`）时，SPI/写帧/读帧全部处于复位，屏只可能显示测试彩条。

### 1.3 两路视频输入

| 信号 | 来源 | 说明 |
|---|---|---|
| `spi_a_cs_n` | `Gpio1[2]` | CS 来自 P2-3，MaixCAM 需连接硬件 CS1 |
| `spi_a_sck` | `Gpio1[0]` F13 | P2-1 |
| `spi_a_mosi` | `Gpio1[1]` F14 | P2-2 |
| `spi_b_sck` | `Gpio1[3]` E14 | P2-4 |
| `spi_b_mosi` | `Gpio1[4]` D14 | P2-5 |
| `spi_b_cs_n` | `Gpio1[5]` D15 | P2-6，内部上拉 |
| 状态 | `Gpio1[6]` F16 | P2-7，任意一路 `frame_ready` |

两路分别实例化：

```verilog
spi_video_rx #(.BASE_OFS(29'd0))     u_rx_a (...);
spi_video_rx #(.BASE_OFS(29'd24000)) u_rx_b (...);
```

- 两路共享 `ddr_clk_out`、`rst_vid_n`。
- 两路各自有独立的 `spi_slave`、`spi_pkt_rx`、`ddr3_fb_writer`。
- 两路只共享后面的 DDR3 仲裁器和 LCD 读。

### 1.4 帧同步 / bank 切换

- `frame_ready_a/b` 在 `ddr_clk_out` 域；
- 分别 2 级同步到 `lcd_pclk`，得到 `frame_ready_lcd_a/b`；
- `disp_bank_a/b` 在 `lcd_pclk` 域，遇到 `lcd_frame_start` 且对应 `frame_ready` 与 `ready_bank` 不同才切换；
- `disp_bank_a/b` 再 2 级同步回 `ddr_clk_out`，作为两路 writer 的 `disp_bank_sync`；
- `any_ready = frame_ready_lcd_a | frame_ready_lcd_b` 驱动 LED1 和 P2-7。

### 1.5 DDR3 IP 实例

`DDR3_Memory_Interface_Top u_ddr3`：

| IP 端口 | 连接 |
|---|---|
| `clk` | `Clk` 50MHz（参考时钟） |
| `memory_clk` | `mem_clk` 400MHz |
| `pll_lock` | `pll_lock` |
| `rst_n` | `rst_ddr_n` |
| `clk_out` | `ddr_clk_out` 100MHz |
| `init_calib_complete` | `ddr_init_calib` |
| `cmd/cmd_en/addr` | 来自 `ddr3_arb` |
| `wr_data/wr_data_en/wr_data_end/wr_data_mask` | 来自 `ddr3_arb` |
| `rd_data/rd_data_valid` | 回 `ddr3_arb` |
| `burst` | 1（BL8） |
| `sr_req/ref_req` | 0 |
| `O_ddr_*` / `IO_ddr_*` | 板级 DDR3 引脚 |

`pll_stop`、`ddr_rst`、`rd_data_end` 未连接；`pll_stop` 的 WARN 可忽略。

### 1.6 LCD GPIO

- `lcd_rgb/de/hs/vs/clk` 来自 `ddr3_lcd`；
- `Gpio0[1]=TFT_RST`、`[7]=BL`、`[6]=DE`、`[8]=HS`、`[9]=VS`、`[11]=CLK`；
- `Gpio0[26,29,31,30,33,32,35]` = R7..R0；`[18,21,20,23,22,25,24,27]` = G7..G0；`[10,13,12,15,14,17,16,19]` = B7..B0；
- `Gpio1[28]=LCD_R5`；
- `Gpio1[0..6]` 中 0/1 输入、3/4/5 输入、6 输出，2 为 A 路 CS 输入。

### 1.7 UART 调试

- `dbg_uart u_dbg` 在 `ddr_clk_out` 域，`rst_n=rst_vid_n`；
- 输入两路 `dbg_*` 计数（来自 `spi_video_rx`），`tx=uart_tx`；
- 字段见第 12 节。

---

## 2. `src/pll.v` —— 系统 PLL

### 2.1 `sys_pll`

```verilog
module sys_pll (
    input  clkin,    // 50MHz
    output clkout,   // 33.33MHz LCD
    output mem_clk,  // 400MHz DDR3
    output spi_clk,  // 100MHz
    output lock
);
```

### 2.2 `Gowin_PLL`

- 输入 50MHz，`IDIV=1`，`MDIV=24` → VCO = 1200MHz；
- `ODIV0=36` → 33.33MHz（LCD）；
- `ODIV1=3`  → 400MHz（DDR3 memory_clk）；
- `ODIV2=12` → 100MHz（POR/旧 SPI 域）；
- `CLKOUT0/1/2_EN=TRUE`；
- `lock` 给顶层。

> 注意：真正跑 SPI 解析的是 DDR3 IP 输出的 `ddr_clk_out`（100MHz），不是这里的 `spi_clk`；`spi_clk` 现在只数 POR。

---

## 3. `src/spi_slave.v` —— SPI 从机

### 3.1 作用

把 MaixCAM2 SPI2 的 SCK/MOSI/CS 变成 `data[7:0] + valid` 的字节流。

### 3.2 端口

| 端口 | 说明 |
|---|---|
| `clk` | 100MHz（实际接 `ddr_clk_out`；文件头旧注释写 150MHz，以实际为准） |
| `rst_n` | 低有效 |
| `sck` / `mosi` / `cs_n` | 来自 P2 |
| `data[7:0]` | 收到的 1 字节 |
| `valid` | 单拍脉冲 |

### 3.3 采样逻辑

- `sck_s/mosi_s/cs_s` 各 2 级同步；
- `sck_rise = sck_s[0] & ~sck_s[1]`；
- `mosi_s[0]` 和 `sck_s[0]` 同延迟，所以上升沿那拍采 `mosi_s[0]`；
- `cs_fall = cs_s[1] & ~cs_s[0]`：CS 下降沿清 `bit_cnt/sh/valid`；
- `cs_act = ~cs_s[1]`：CS 低才接收；
- 8 个 SCK 上升沿组成 1 字节，`bit_cnt==7` 时输出 `data` 和单拍 `valid`。

### 3.4 关键坑

- **CS 必须低**。P2-3/P2-6 内部上拉，悬空=高，`cs_act=0`，一个字节都不收。
- 如果 CS 常接 GND（三线），`cs_fall` 只在 FPGA 配置后的第一次有效；如果 Maix 脚本在 FPGA 配置前就在发，字节位对齐会错，必须 **先配 FPGA，再重启 Maix 脚本**。
- 26MHz 下 100MHz 只有 3.85×，建议 13MHz（7.7×）。

---

## 4. `src/byte_unswap.v` —— 字节序补偿

### 4.1 作用

MaixCDK 在 MaixCAM2 上对 >50 字节的 SPI 传输会做字节序补偿：

- 长度 %4 == 0：4 字节一组反转；
- 否则长度 %2 == 0：2 字节一组反转。

FPGA 根据包魔数判断属于哪种，然后在解析前反交换回来。

### 4.2 端口

| 端口 | 说明 |
|---|---|
| `rst` | 单拍清 FIFO/分组 |
| `mode[1:0]` | 0=1字节，1=2字节，2=4字节 |
| `in_valid/in_byte` | 原始字节 |
| `out_ready` | 下游可接收 |
| `out_valid/out_byte` | 规范化后的字节 |
| `overflow` | 内部 8 字节 FIFO 溢出 |

### 4.3 实现

- 8 字节 FIFO + 分组收集；
- mode=1：攒 2 字节，反序输出；
- mode=2：攒 4 字节，反序输出；
- mode=0：直通；
- `out_ready` 反压；`overflow` 调试用。

---

## 5. `src/spi_pkt_rx.v` —— 包解析/CRC/帧

### 5.1 参数

```verilog
parameter SRC_W       = 480;   // 当前工程就是 480
parameter SRC_H       = 400;   // 当前工程就是 400
parameter PAYLOAD_MAX = 4068;
```

> 默认参数已改为 480×400；`spi_video_rx` 也传 480×400。`hdr_ok` 会严格比较 `SRC_W/SRC_H`。

### 5.2 端口

| 组 | 端口 | 说明 |
|---|---|---|
| 输入 | `clk/rst_n` | 100MHz |
| 输入 | `raw_valid/raw_byte` | 来自 byte_unswap |
| 帧头 | `hdr_valid/hdr_w/hdr_h/hdr_fmt/hdr_bpp/hdr_bytes` | 单拍有效 |
| 像素 | `pix_valid/pix_byte` | 归一化后的像素字节流 |
| 结果 | `frame_done/end_chunks/crc_err/frame_active` | 帧完成/END 包数/CRC 错/帧中 |
| 调试 | `magic_seen` | 4 字节魔数匹配单拍 |
| 调试 | `unswap_ovf` | 字节交换 FIFO 溢出 |

### 5.3 状态机

```
S_PRE  : 等 16 个连续 0xAA
S_MAG  : 4 字节魔数 A5 5A C3 3C / 5A A5 3C C3 / 3C C3 5A A5
         匹配后确定 swap_mode，并 magic_seen=1
S_MCRC : CRC 先吃 4 字节规范化魔数
S_HDR  : 解析 type/seq/idx/len
          - T_HDR(0x01): 解析 12 字节 payload
              w u16, h u16, fmt u8, bpp u8, frame_bytes u32, fps*10 u16
              hdr_ok = (w==SRC_W)&&(h==SRC_H)&&(fmt合法)&&(bpp合法)&&(frame_bytes==w*h*bpp)
              hdr_ok 才发 hdr_valid
          - T_DATA(0x02): 进入 S_PAY
          - T_END(0x03): 记录 chunk 数，检查 pix_count == FRAME_PIX
          - T_INFO(0x10): 文本信息，忽略
S_PAY  : 按 len 输出 payload，每个字节 pix_valid/pix_byte
S_CRC  : CRC16/CCITT-FALSE（init 0xFFFF，大端）比较
```

- CRC 覆盖：魔数 + type + seq + idx + len + payload；
- DATA 包 CRC 错：`crc_err` 单拍，丢该包；
- END 包 CRC 对、chunk 对、像素数对：`frame_done` 单拍；
- `frame_active` 从 HDR 到 END；
- `magic_seen` 只表示魔数匹配，不表示 hdr_ok。

### 5.4 关键坑

- `hdr_ok` 比较的是 **SRC_W=480 / SRC_H=400**；如果 Maix 发 400×480 或 480×800，hdr 永远 0，但 `bytes` 会涨。
- `magic_seen=0` 表示连前导/魔数都没对上，通常是位对齐/SCK-MOSI/CS 问题。
- `magic_seen>0` 但 `hdr=0` 才是分辨率/格式不对。

---

## 6. `src/spi_video_rx.v` —— 单路视频输入封装

### 6.1 参数

```verilog
parameter BASE_OFS = 0;  // A=0；B 基址待核验
```

### 6.2 端口

| 组 | 端口 | 说明 |
|---|---|---|
| 输入 | `clk/rst_n` | `ddr_clk_out` |
| SPI | `sck/mosi/cs_n` | 来自 P2 |
| 显示 | `disp_bank_sync` | LCD 当前 bank |
| DDR3 | `beat_req/beat_addr/beat_data/beat_ack` | 写仲裁 |
| 帧 | `frame_ready/ready_bank/wr_bank/wr_ok` | 帧状态 |
| 调试 | `dbg_bytes/hdr/done/crc/magic/pix` | UART 计数 |

### 6.3 内部

```verilog
spi_slave      u_spi
spi_pkt_rx     u_pkt   #(SRC_W=480, SRC_H=400, PAYLOAD_MAX=4068)
ddr3_fb_writer u_fbw   #(SRC_W=480, SRC_H=400, BASE_OFS=BASE_OFS)
```

- `dbg_bytes`：`spi_valid` 计数；
- `dbg_hdr`：`hdr_valid` 计数；
- `dbg_done`：`frame_done` 计数；
- `dbg_crc`：`crc_err` 计数；
- `dbg_magic`：`magic_seen` 计数；
- `dbg_pix`：writer 当前帧 `pix_count`。

> 顶层 UART 把 `a_crc/b_crc` 接到了 magic，因此串口 `crc=` 实际是 magic。

---

## 7. `src/ddr3_fb_writer.v` —— 像素打包 + DDR3 写

### 7.1 参数

```verilog
parameter SRC_W    = 480;   // 当前工程就是 480
parameter SRC_H    = 400;   // 当前工程就是 400
parameter BASE_OFS = 0;     // A=0；B 基址待核验
```

### 7.2 端口

| 组 | 端口 | 说明 |
|---|---|---|
| 输入 | `hdr_*` | HDR 字段 |
| 输入 | `pix_valid/pix_byte` | 像素字节 |
| 输入 | `frame_done` | 解析器帧完成 |
| 输入 | `disp_bank_sync` | LCD 正在显示的 bank |
| 输入 | `beat_ack` | 仲裁器已收一拍 |
| 输出 | `beat_req/beat_addr/beat_data` | 256bit 写请求 |
| 输出 | `frame_ready/ready_bank/wr_bank/wr_ok` | 帧状态 |
| 输出 | `pix_count_dbg` | 当前帧像素数 |

### 7.3 像素格式

- bpp=3 RGB888：`{r[7:3], g[7:2], b[7:3]}` → RGB565；
- bpp=2 RGB565：`{pix_byte, lo8}` 小端；
- bpp=1 GRAY8：`{p[7:3],p[7:2],p[7:3]}`。

### 7.4 256bit 打包

- 每 16 个像素拼成 256bit：
  - **pixel0 在 bit[15:0]**，pixel15 在 bit[255:240]；
  - `beat_shift <= {next_pix, beat_shift[255:16]}`（右移，新像素放高 16bit）；
  - 第 16 个像素时 `beat_new = {next_pix, beat_shift[255:16]}` 推入 FIFO。
- 4 拍小 FIFO（`bf_data/bf_addr/bf_wp/bf_rp/bf_cnt`）：
  - `beat_req = !bf_empty`；
  - `beat_ack` 弹出；
  - FIFO 满时该拍丢弃（正常写入速率不会满）。

### 7.5 帧/银行逻辑

- `FRAME_PIX = SRC_W*SRC_H = 480*400 = 192000`；
- `FRAME_BEATS = FRAME_PIX/16 = 12000`；
- 地址：
  - `beat_base = BASE_OFS + (wr_bank ? 12000 : 0)`；
  - `beat_addr = beat_base + beat_idx`；
  - A：0 / 12000；B 地址需依据当前 DDR IP 地址单位核验。
- `hdr_valid` 时：
  - `wr_ok = (wr_bank != disp_bank_sync)`；只有不是 LCD 正在显示的 bank 才写；
  - `beat_idx=0`, `pix_count=0`, `beat_shift=0`, `beat_cnt=0`。
- 每收齐一个像素：`pix_count++`；每 16 个推一拍。
- `frame_done`：
  - 如果 `wr_ok && pix_count==192000` → `frame_pending=1`；
  - `wr_ok=0`。
- `frame_pending && bf_empty && !beat_req`：
  - `ready_bank=wr_bank`；
  - `frame_ready=1`；
  - `wr_bank=~wr_bank`；
  - `frame_pending=0`。
- 初始 `wr_bank=1`，所以第一帧写 bank1，LCD 先显示 bank0 的测试彩条。

### 7.6 关键坑

- `wr_ok` 依赖 `disp_bank_sync`；如果 LCD 端 bank 同步错，可能一直丢帧。
- `frame_ready` 要等 4 拍 FIFO 排空；如果 DDR3 仲裁不 ack，会永远不 ready。
- 400×480 与 480×400 的 `hdr_ok`/`FRAME_PIX` 都不同，必须和 Maix 一致。

---

## 8. `src/ddr3_arb.v` —— DDR3 用户接口仲裁

### 8.1 端口

- 写 A：`wr_req_a/wr_addr_a/wr_data_a/wr_ack_a`
- 写 B：`wr_req_b/wr_addr_b/wr_data_b/wr_ack_b`
- 读：`rd_req/rd_addr/rd_ack/rd_data/rd_valid`
- DDR3 IP：`cmd_ready/wr_data_rdy/ip_rd_data/ip_rd_valid` → `cmd/cmd_en/addr/wr_en/wr_end/wdata/wmask/burst/sr_req/ref_req`

### 8.2 协议

- `cmd=3'b000` 写，`3'b001` 读；
- `burst=1`（BL8），`wmask=0`，`sr_req/ref_req=0`；
- 一拍 256bit = 8 个 32bit DDR 字。

### 8.3 状态机

```
IDLE   : 读请求优先；否则 A/B 写请求（两路都有时 wr_pref 轮询）
RD_CMD : cmd_en 保持，等 cmd_ready → rd_ack 单拍，进入 RD
WR_CMD : cmd_en + wr_en + wr_end 保持，等 cmd_ready && wr_data_rdy
         → 对应 wr_ack 单拍，wr_pref 翻转，进入 WR
RD     : 等 ip_rd_valid → rd_data/rd_valid 单拍
WR     : 一拍回 IDLE
```

### 8.4 关键 bug（已修）

写分支最早漏了 `cmd_en <= 1`，导致：
- parser 的 `hdr/done/pix` 都在涨；
- DDR3 从不接收写命令，`wr_data_rdy` 不成立；
- writer FIFO 永远排不空，`frame_ready=0`，屏一直彩条。

补上 `cmd_en` 后 A 路 `rdy=1`。

### 8.5 关键坑

- 读优先；如果 LCD 预取一直占着，两路写会等。
- 两路写轮询，避免 A 饿死 B。
- 一次只允许一个 outstanding 读；读数据由 `rd_valid` 单拍返回。

---

## 9. `src/ddr3_lcd.v` —— 480×800 显示/行缓存

### 9.1 参数（当前按 480×800）

```verilog
H_ACTIVE=480, H_FP=10, H_SYNC=2, H_BP=33, H_TOTAL=525
V_ACTIVE=800, V_FP=40, V_SYNC=128, V_BP=88, V_TOTAL=1056
H_POL=0, V_POL=0
```

> 这组 H/V 是把旧 800×480 的 H_TOTAL1056 / V_TOTAL525 对调；33.33MHz 下约 60Hz。

### 9.2 端口

| 组 | 端口 | 说明 |
|---|---|---|
| LCD 时钟 | `lcd_pclk/lcd_rst_n` | 33.33MHz |
| DDR 时钟 | `ddr_clk/ddr_rst_n` | 100MHz |
| 帧 | `frame_valid_a/b/ disp_bank_a/b` | 来自顶层 |
| 状态 | `init_calib/ddr_clk_en` | DDR3 可用 |
| 读 | `rd_req/rd_addr/rd_ack/rd_data/rd_valid` | 到仲裁器 |
| 输出 | `lcd_rgb/de/hs/vs/clk/frame_start` | 到 GPIO |

### 9.3 显示布局

- 上 480×400 = A（`cur_line` 0..399，`src_line=cur_line`）；
- 下 480×400 = B（`cur_line` 400..799，`src_line=cur_line-400`）；
- 每行 480 像素 = 30 拍 × 16 像素；
- 行缓存：2 × 480×16，真双口 BSRAM；
- `lb_sel = cur_line[0]`，LCD 读 `vcnt[0]`。

### 9.4 帧缓存地址

- `FRAME_BEATS=12000`；
- A：`BASE_A=0`，bank0/1 = 0/12000；
- B：基址需依据 DDR IP 地址单位和缓存分区共同核验；
- `this_addr = base_cam + src_line*30 + beat`。

### 9.5 预取状态机

```
S_IDLE  : 等 frame_start 或 line_start；清 cam/beat
S_CHECK : cam = (cur_line>=400)；对应 valid 才读，否则 S_FILL
S_FILL  : 写 480 个黑色像素到行缓存
S_RD    : rd_addr=this_addr，rd_req=1，等 rd_ack
S_WR    : 等 rd_valid，锁存 256bit，然后连续 16 拍写行缓存
          30 拍后本行结束，回 S_IDLE
```

- `frame_start` 在 `hcnt==524 && vcnt==1055`；
- `line_start` 在 `hcnt==0 && vcnt<800`；
- 帧/行起始用 toggle 同步到 `ddr_clk` 域；
- 每行在 100MHz 域预取，LCD 在 33MHz 域读，双口 BSRAM 跨时钟。

### 9.6 测试彩条

- `any_valid = frame_valid_a | frame_valid_b`；
- 只要有一路有帧，`lcd_rgb = rgb888`；
- 都没有帧时，`test_rgb` 按 `hcnt[6:4]` 出 8 条竖彩条。

### 9.7 关键坑

- 行缓存地址位宽：源码现在 `ADDR_W=10/DEPTH=1024`，`lb_wr_addr/lb_rd_addr` 10 位，已修掉 9/10 位宽 WARN。
- 行缓存每行 480，`beat` 0..29，`wpix` 0..15，地址 `(beat<<4)+wpix` 0..479。
- 第一行 0 是在 `frame_start`（上一帧末尾）预取的，下一行 0 在 `vcnt==0` 才真正显示；第一行可能用上一帧的行 0，属正常一行延迟。
- 如果屏是 480×800，这组 H/V 对；如果其实是 800×480，所有内容会变成竖条纹。

---

## 10. `src/dpram_async.v` —— 真双口 BSRAM

- 参数 `DATA_W/ADDR_W/DEPTH`；
- 写口 `wr_clk/wr_en/wr_addr/wr_data`；
- 读口 `rd_clk/rd_addr/rd_data`；
- `syn_ramstyle="block_ram"`，Gowin 推 BSRAM；
- 本工程用于 `ddr3_lcd` 的 2 个 480×16 行缓存。

---

## 11. `src/uart_tx.v` —— 115200 8N1 发送

- 100MHz / 115200 ≈ 868 分频；
- 状态：IDLE → START → 8 DATA → STOP；
- `send` 单拍，`busy` 表示正在发；
- `tx` 空闲高。

---

## 12. `src/dbg_uart.v` —— 周期状态打印

### 12.1 端口

- `a_bytes/a_hdr/a_done/a_crc/a_pix`；
- `b_bytes/b_hdr/b_done/b_crc/b_pix`；
- `a_rdy/b_rdy/init`；
- `tx`。

### 12.2 输出格式

每秒一行（159 字节 ROM，占位符 + 流水线）：

```text
A bytes=xxxxxxxx hdr=xxxxxxxx done=xxxxxxxx crc=xxxxxxxx pix=xxxxxxxx rdy=x
B bytes=xxxxxxxx hdr=xxxxxxxx done=xxxxxxxx crc=xxxxxxxx pix=xxxxxxxx rdy=x
I=x
```

- `crc=` 字段现在实际接的是 **magic**（顶层 `a_crc(dbg_a_magic)`）；
- `bytes` = SPI 字节数；
- `hdr` = 合法 480×400 帧头次数；
- `done` = 完整帧次数；
- `magic` = 4 字节魔数匹配次数（0 表示连前导都没对上）；
- `pix` = writer 当前帧像素数（满 192000）；
- `rdy` = frame_ready；
- `I` = DDR3 校准。

### 12.3 实现

- 159 字节 `msg[0:255]` 初始化 ROM；
- 占位符 `bit7=1, bit6=chan, bit5:3=field, bit2:0=nib`；
- 三级流水：ROM 读 → 字段选择 → hex 转换/发送；
- 1 秒 gap 用 32bit 计数。

---

## 13. DDR3 IP（`src/ddr3_memory_interface/`）

### 13.1 文件

- `ddr3_memory_interface.v`：GowinSynthesis 生成的加密网表（2.4MB）；
- `ddr3_memory_interface.ipc`：IP 配置（未加入工程，仅参考）；
- `temp/DDR3/gwmc_param.v`：我们重新综合时用的参数。

### 13.2 参数

- 颗粒：2 × MT41K256M16TW-107，32bit，1GB，DDR3L 1.35V；
- `DQ_WIDTH=32`、`DRAM_WIDTH=16`、`ROW_WIDTH=15`、`BANK=3`、`COL=10`、`RANK=1`；
- 400MHz memory clock，`nCK_PER_CLK=4`，用户 256bit @100MHz；
- `CL=6`、`tRCD=tRP=13750`、`tRFC=260000`、`tRC=55000`、`tRAS=37500`、`tFAW=40000`；
- 用户接口 29bit 地址、256bit 数据；
- `init_calib_complete` 必须等 1。

### 13.3 为什么有 `.ipc` 却没在工程里

- 工程只引用加密网表 `.v`；
- `.ipc` 是生成配置，放到工程里会让 IDE 误以为是 IP 工程、可能尝试重新生成，所以从 `spi_lcd.gprj` 移除了。

### 13.4 关键坑

- 网表是 **GowinSynthesis 重新综合过的**（tRFC=260000/Row15），不是最初 GUI 那版（tRFC=160000）；
- 板级 DDR3 是 1.35V，`.cst` 里 SSTL135/BANK_VCCIO=1.35；
- `O_ddr_addr` 15 位（A0~A14），对应板子 AA1 等。

---

## 14. Python：`maixcam2_spi_video_tx.py`

### 14.1 直接运行

```python
if len(sys.argv) == 1:
    sys.argv = [..., "--width", "480", "--height", "400",
                "--fmt", "rgb565", "--spi-hz", "13000000"]
```

无参数 = 480×400 / RGB565 / 13MHz。

### 14.2 预览

```python
try:
    from maix import display as _display_mod
    _maix_display = _display_mod.Display()
except Exception as _e:
    print("[display] 预览初始化失败:", _e)
    _maix_display = None
...
img = cam.read()
if _maix_display is not None:
    _maix_display.show(img)
```

- `display.Display()` 是 MaixVision 实时预览的关键；
- 不是 `display.show(img)` 模块函数；
- 设备屏和 MaixVision 预览会同时显示。

### 14.3 协议打包

```text
16 × 0xAA
A5 5A C3 3C
type(1) seq(1) idx(u16 LE) len(u16 LE)
payload
CRC16/CCITT-FALSE（init 0xFFFF，大端）
补 0 到 4096
```

- `type`：0x01 HDR，0x02 DATA，0x03 END，0x10 INFO；
- HDR payload 12 字节：`w u16, h u16, fmt u8, bpp u8, frame_bytes u32, fps*10 u16`；
- DATA payload 最多 4068 字节；
- END payload 为 DATA 包数；
- 每帧 480×400 RGB565 = 384,000 字节，约 95 个 DATA 包。

### 14.4 MaixCDK 字节序

- >50 字节传输：长度 %4==0 → 4 字节反序；%2==0 → 2 字节反序；
- FPGA `byte_unswap` 根据魔数判断并反交换；
- 固定 4096 字节传输，保证补偿方式恒定。

### 14.5 摄像头

- `camera.Camera(width=480, height=400, format=FMT_RGB888, fps=30)`；
- `img.to_bytes()` 得到 RGB888；
- `rgb888_to_rgb565()` 用 numpy 转 RGB565；
- 预览显示的是原始 `img`（RGB888），不是 FPGA 里的 RGB565；
- 如果 numpy 缺失，自动退回 rgb888（FPGA 也能收，带宽更大）。

---

## 15. 帧缓存/地址总表

| 项 | A | B |
|---|---:|---:|
| 源 | 480×400 RGB565 | 480×400 RGB565 |
| 帧字节 | 384,000 | 384,000 |
| 256bit 拍数 | 12,000 | 12,000 |
| bank0 基址 | 0 | B 地址待核实 | 
| bank1 基址 | 12,000 | B 地址待核实 | 
| 每行拍数 | 30 | 30 |
| 行数 | 400 | 400 |
| LCD 位置 | 上 480×400 | 下 480×400 |

---

## 16. 时钟/复位/引脚表

| 时钟 | 频率 | 用途 |
|---|---:|---|
| `clk50` | 50MHz | PLL 输入 |
| `lcd_pclk` | 33.33MHz | LCD/行缓存读 |
| `mem_clk` | 400MHz | DDR3 IP |
| `spi_clk` | 100MHz | POR 计数 |
| `ddr_clk_out` | 100MHz | SPI 解析/写/读/仲裁/UART |

| P2 | GPIO | 信号 |
|---|---|---|
| P2-1 | Gpio1[0] F13 | A SCK |
| P2-2 | Gpio1[1] F14 | A MOSI |
| P2-3 | Gpio1[2] E13 | A 路 CS 输入，必须连接 |
| P2-4 | Gpio1[3] E14 | B SCK |
| P2-5 | Gpio1[4] D14 | B MOSI |
| P2-6 | Gpio1[5] D15 | B CS（低有效/上拉） |
| P2-7 | Gpio1[6] F16 | 任意一路有帧状态 |
| P2-30 | GND | 地 |

| 其它 | 引脚 |
|---|---|
| USB_UART_TX | N14 |
| LCD | Gpio0 + Gpio1[28] |
| DDR3 | 按 BX72 管脚表，SSTL135/1.35V |

---

## 17. 工程/约束/构建

- 工程：`spi_lcd.gprj`（`top` 顶层）；
- 约束：`src/bx72.cst`（LCD、SPI、DDR3、UART）；
- 时序：`src/spi_lcd.sdc`（clk50/lcd/spi/mem400/ddr_x1，异步组）；
- 构建：`tools/run_build.tcl`，`set_option -top_module top`，place 2 / route 1；
- 生成：`impl/pnr/spi_lcd.fs`；
- 工程里必须包含：`top.v`、`spi_video_rx.v`、`spi_slave.v`、`spi_pkt_rx.v`、`byte_unswap.v`、`ddr3_fb_writer.v`、`ddr3_arb.v`、`ddr3_lcd.v`、`dpram_async.v`、`pll.v`、`uart_tx.v`、`dbg_uart.v`、`ddr3_memory_interface.v`、`bx72.cst`、`spi_lcd.sdc`。

> 如果 Gowin IDE 报 `Instantiating unknown module 'dbg_uart'`，是 IDE 工程树没有重新加载 `src/dbg_uart.v`；关掉工程重开，或手动 Add Files。

---

## 18. 当前实测状态/已知问题

最近一次串口（A 接 P2-1/2，CS 内部拉低；B 接 P2-4/5/6）：

```text
A bytes=00000000 ... rdy=0
B bytes=... 持续涨 ... hdr=0 magic=0 done=0 rdy=0
I=1
```

结论：

1. **A 路一个字节都没有**：A 的 SCK/MOSI 上没信号，或相机不在 A；不是解析问题。
2. **B 路有字节但 magic=0**：B 的字节流连 16×0xAA 前导都没对上。
   - 最常见：B 相机在 FPGA 多次重配期间一直运行，`spi_slave` 复位后半字节错位；
   - 先 **FPGA 配好，再重启 B 的 Maix 脚本**；
   - 或 B 的 P2-4/P2-5 SCK/MOSI 接反。
3. `hdr=0` 且 `magic>0` 才是分辨率/格式不对；现在是 `magic=0`，先解决位对齐/线序。
4. 屏上 480×800 测试彩条稳定，说明 LCD 时序按 480×800 是对的；之前 800×480 的竖条纹是分辨率不对。
5. 彩条“颗粒感”主要是手机近距离拍 480×800 低分辨率屏的像素/摩尔纹；正常距离看实际相机图像再判断面板。

---

## 19. 设计演变（避免看旧代码混淆）

1. 最早：400×240 BSRAM，2× 放大到 800×480；
2. 之后：800×480 DDR3 单路，2× 最近邻；
3. 双路：800×480 A/B 各 400×480（横向 2:1 压缩），0xCBD6；
4. 试过：400×400 左右、480×800 上下、400×480 左右；
5. 当前：**480×800 竖屏，A/B 各 480×400 上下**，`0x464A`。

旧文件 `fb_writer.v`、`lcd_x2.v` 已不在工程里；`ddr3_test.v` 已删除。
