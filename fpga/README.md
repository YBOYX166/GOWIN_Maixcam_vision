> ⚠️ 本文为早期（480×800 竖屏阶段）文档，部分内容已过时；**当前以 `module_docs/` 为准**。

# FPGA 端：SPI 视频接收 + 480×800 竖屏 LCD

当前 HDL 使用 480×400 SPI 输入，A 路单目显示在屏幕上半部，B 路留作双目扩展。

## 0. Gowin 标准工程结构

这个目录已经改成和旧工程 `fpga_project/` 一样的 Gowin 默认结构，
可以直接用 Gowin IDE 打开、编译、烧录：

```text
spi_video/fpga/
  spi_lcd.gprj              Gowin 工程文件
  spi_lcd.gprj.user         Gowin 生成/维护的流程状态文件
  src/
    top.v                   顶层模块 top
    spi_slave.v
    byte_unswap.v
    spi_pkt_rx.v
    fb_writer.v
    lcd_x2.v
    dpram_async.v
    pll.v                   sys_pll + Gowin_PLL 原语
    bx72.cst                物理约束
    spi_lcd.sdc             时序约束
  sim/
    tb_pkt.v
    tb_spi_slave.v
    tb_spi_full.v
  impl/
    gwsynthesis/            GowinSynthesis 产物
    pnr/spi_lcd.fs          位流
  tools/
    run_build.tcl           可选：命令行重跑 syn + pnr
```

Gowin IDE 里的操作：

1. `File -> Open Project`，选 `spi_lcd.gprj`。
2. Files 里应看到 `src/` 下的 8 个 `.v` + `.cst` + `.sdc`；
   Synthesis 自动识别顶层为 **`top`**。
3. `Process -> Place & Route`（或 Run All）即可重新生成 `impl/`。
4. `Tools -> Programmer`：器件选 `GW5AT-138C`，加载
   `impl/pnr/spi_lcd.fs`，Operation 选 SRAM Program（掉电丢）或
   exFlash Erase/Program（掉电不丢）。

> `.cst` 只写了实际用到的引脚（Clk/Rst_n/Led/Gpio0 的 LCD 位/
> Gpio1[0..6] 和 [28]）；没用的脚不约束，保持 Gowin 默认高阻，
> 这是 Gowin 工程的标准做法。

---

这是新方向的最小工程：**只保留 RGB LCD + SPI 视频接收**，去掉了
OV5640/DVP、电机、编码器、舵机、灰度、LoRa、IMU、转身那一整套控制。

- 顶层：`src/top.v`（模块 `top`）
- 工程：`spi_lcd.gprj`（Gowin 标准工程格式）
- 约束：`src/bx72.cst`、`src/spi_lcd.sdc`
- 一键构建（可选）：`tools/run_build.tcl`；IDE 里直接 Place & Route 也行
- 位流：`impl/pnr/spi_lcd.fs`

---

## 1. 引脚（P2 从 1 号脚开始）

| 信号 | BX72 P2 | FPGA 管脚 | Gpio1 | 方向 |
|---|---|---|---|---|
| SPI_SCK | **P2-1** | F13 | `[0]` | MaixCAM2 → FPGA |
| SPI_MOSI | **P2-2** | F14 | `[1]` | MaixCAM2 → FPGA |
| SPI_CS | **P2-3** | E13 | `[2]` | MaixCAM2 → FPGA（低有效） |
| B_SCK | **P2-4** | E14 | `[3]` | MaixCAM2 → FPGA（双目预留） |
| B_MOSI | **P2-5** | D14 | `[4]` | MaixCAM2 → FPGA（双目预留） |
| B_CS | **P2-6** | D15 | `[5]` | MaixCAM2 → FPGA（双目预留） |
| STATUS | **P2-7** | F16 | `[6]` | FPGA → 状态输出（可选） |
| LCD_R5 | P2-33 | D20 | `[28]` | FPGA → LCD |
| LCD 控制/RGB | P1 | — | `Gpio0[*]` | 与原工程完全一致 |
| GND | P2-30 或 P2-12 | — | — | 必须共地 |

⚠️ P2-11 = 5V、P2-12 = GND、P2-29 = 3.3V、P2-30 = GND，**不要接信号**。

MaixCAM2 侧仍是左侧排针：B20=SCK、B18=MOSI、B21=CS1、B19=MISO（当前未使用），GND 共地。详见上级 `README.md`。

---

## 2. 数据通路

```text
Gpio1[2:0] ─► spi_slave（100MHz 过采样，2FF 同步，mode0）
                └─► byte_unswap（按魔数自动识别 1/2/4 字节序）
                     └─► spi_pkt_rx（前导/魔数/CRC16/帧状态）
                          └─► pix_valid/pix_byte
                               └─► fb_writer（RGB888/565/GRAY8 → RGB565）
                                    └─► dpram_async（A/B 各 2 bank DDR3 帧缓存）
                                         └─► ddr3_lcd（480×800，上下各 480×400）
```

- **帧缓存**：每个 bank 512×240×**16bit RGB565**（行宽 512，地址 =
  `{bank, y[7:0], x[8:0]}`，纯拼接），双 bank 共 262144×16bit。
- **字节序**：`byte_unswap` 前有 8 字节 FIFO，内部组收集器按 1/2/4
  字节反序；解析器入口再加 1 字节 skid，把反交换和状态机解耦（这是
  100MHz 能收敛的关键）。
- **写**：SPI 像素按 **RGB565** 写入 `wr_bank`；每帧 96,000 写。
- **读**：LCD 在 `(hcnt, vcnt)` 读 `{disp_bank, vcnt[8:1], hcnt[9:1]}`，
  即 2× 最近邻放大到 800×480；RGB565 bit replication 展开到 24bit。
- **切 bank**：一帧 CRC 全对且 `pix_count==96000`、`data_bytes`/`chunk_count`
  与帧头/帧尾对账一致后，`ready_bank` 置位；LCD 在 `frame_start` 才切换。
  坏帧不切换，屏幕保持上一帧；上电/无信号显示彩条。
- 如果下一个 HDR 到来时 `wr_bank` 正好是 LCD 正在显示的 bank，这一帧
  丢弃，等 LCD 切过去再写（不会写花正在显示的画面）。

---

## 3. 时钟

| 时钟 | 来源 | 频率 | 用途 |
|---|---|---|---|
| `clk50` | Y18 | 50MHz | PLL 输入、POR |
| `lcd_pclk` | PLL CLKOUT0 = VCO/36 | 33.33MHz | LCD 时序 / 读口 |
| `spi_clk` | PLL CLKOUT2 = VCO/12 | **100MHz** | SPI 过采样 + 帧缓存写 |

- VCO = 50MHz × 24 = 1200MHz。
- 100MHz 对 26MHz SPI 是 3.85× 过采样、20MHz 是 5×、13MHz 是 7.7×。
  **发送脚本默认 13MHz，先确认稳定再提高。**
- `spi_slave` 的 CS 用同步下降沿清 bit 计数；SCK/MOSI 2FF 同步后
  在上升沿采样（相位抵消）。

---

## 4. 构建（macOS + Gowin EDA）

```bash
cd spi_video/fpga
L=/Applications/GowinIDE.app/Contents/Resources/Gowin_EDA/IDE/lib
DYLD_FRAMEWORK_PATH=$L DYLD_FALLBACK_FRAMEWORK_PATH=$L DYLD_LIBRARY_PATH=$L \
  /Applications/GowinIDE.app/Contents/Resources/Gowin_EDA/IDE/bin/gw_sh tools/run_build.tcl
```

> 直接运行 `gw_sh` 会报 `libGWTE.dylib` / `Tcl.framework` 找不到，
> 必须像上面这样把 app 自带的 lib 目录加到 DYLD 路径。

产物：

- `impl/pnr/spi_lcd.fs` —— 烧录用位流
- `impl/pnr/spi_lcd.rpt.txt` —— 资源/引脚
- `impl/pnr/spi_lcd_tr_content.html` —— 完整 STA
- `impl/pnr/spi_lcd.pin.html` —— 引脚分配

---

## 5. 本次构建结果

| 项 | 值 |
|---|---|
| Setup 违例 | **0**（最差 slack **+0.672 ns**） |
| Hold 违例 | **0** |
| `spi_clk` 实测 Fmax | **107.204 MHz**（约束 100MHz） |
| `lcd_clk` 实测 Fmax | 35.218 MHz（约束 33.333MHz） |
| BSRAM | **256 / 340（76%）** |
| Logic / Register | 1112 / 693 |
| I/O | 76 |
| PLL | 1 |
| 烧录后的 User Code | `0x0000D1C9`（SRAM Program） |

> 关键路径在 `u_pkt/in_byte_r` → `u_pkt/data_bytes[*].CE`（S_CRC 里的
> 字节计数/CRC 那一级），余量 +0.672ns。26MHz 下 100MHz 过采样是 3.85×，
> 不如 20MHz（5×）稳；26MHz 花屏就降 20/13MHz。

---

## 6. 仿真

自带两个自检 testbench（用上级目录里旧工程的 iverilog 13.0）：

```bash
cd spi_video/fpga
IV=/Volumes/YBOYX/vision/fpga_project/sim/tools/iverilog/icarus-verilog/13.0

# 协议/CRC/双 bank/三种字节序/坏帧
$IV/bin/iverilog -B $IV/lib/ivl -g2012 -o /tmp/tb_pkt.vvp \
  sim/tb_pkt.v src/spi_pkt_rx.v src/byte_unswap.v src/fb_writer.v
$IV/bin/vvp -M $IV/lib/ivl /tmp/tb_pkt.vvp

# SPI 从机（100MHz 采样，25MHz SCK）
$IV/bin/iverilog -B $IV/lib/ivl -g2012 -o /tmp/tb_spi.vvp \
  sim/tb_spi_slave.v src/spi_slave.v
$IV/bin/vvp -M $IV/lib/ivl /tmp/tb_spi.vvp

# 全链路：SPI 物理层 + 包解析 + 帧缓存（推荐先跑这个）
$IV/bin/iverilog -B $IV/lib/ivl -g2012 -o /tmp/tb_full.vvp \
  sim/tb_spi_full.v src/spi_slave.v src/spi_pkt_rx.v src/byte_unswap.v src/fb_writer.v
$IV/bin/vvp -M $IV/lib/ivl /tmp/tb_full.vvp
```

当前结果：

- `tb_pkt`：**PASS**（正常/4 字节交换/2 字节交换/CRC 错/恢复 共 5 帧）
- `tb_spi_slave`：**PASS**
- `tb_spi_full`：**PASS**（真实 SPI 时序 + 包解析 + 双 bank 写）

`tb_pkt` 用 4×2 小帧，覆盖：
- 帧头 `w=4 h=2 fmt=0 bpp=3 bytes=24`
- 8 个像素的写地址/数据
- 双 bank 翻转（bank1 → bank0 → bank1）
- 三种线上字节序
- CRC 错不 `frame_done`、下一帧恢复

---

## 7. 上板顺序

1. 使用与本次源码对应、重新编译生成的 `impl/pnr/spi_lcd.fs`，**不接 MaixCAM2**：屏应显示 FPGA 内置测试色条，确认 LCD 时序与背光正常；`Led[0]` 表示 DDR 校准完成。
2. 接 P2-1/2/3 + GND，MaixCAM2 跑 `--test --spi-hz 13000000`，屏上应出现
   移动彩条测试图，画面应出现在屏幕上半部。
3. 稳定后再试摄像头视频（`--fmt rgb565` 更流畅）。
4. `Led[1]`：有帧常亮，无帧快闪。`P2-7`（STATUS）为可选状态输出。
   B 路输入 P2-4/5/6 在单目测试时保持不接。

常见问题：

| 现象 | 先查 |
|---|---|
| 一直彩条 | P2-1/2/3 线序、CS 低有效、MaixCAM2 是否真在发（`--test`） |
| 花屏/条纹 | 降 SPI 到 13MHz；检查 GND；确认字节序自动识别（看 STATUS/LED） |
| 只有半屏/错位 | 帧头 w/h/fmt/bpp 与 FPGA 480×400 不符；Python 别改分辨率 |
| 画面上下/左右反 | MaixCAM2 摄像头安装方向；需要时检查 `ddr3_lcd` 的行列计数 |
| 帧率低 | RGB888 8fps 左右是正常；换 `--fmt rgb565` 或降分辨率（需改 FPGA） |

---

## 8. 说明

- 旧工程 `fpga_project/` **没有删**（含 1.7GB 调试位流和全部历史文档）。
  新工程文件都在 `spi_video/fpga/`，与旧工程无任何文件依赖。
- 480×400 是精确 2× 的前提；换分辨率要改 `fb_writer`/`lcd_x2` 的缩放逻辑。
- 最早试过 150MHz 采样，实测 Fmax 只有 110MHz、272 条 setup 违例；
  改成 100MHz + 8 字节 FIFO + 1 字节 skid 后 0 违例；16bit 帧缓存
  用 `place_option 2 / route_option 1` 收敛，Fmax 107.2MHz。余量约 7%，
  SPI 用 26MHz（3.85×）或 20MHz（5×），26MHz 不稳就降。
