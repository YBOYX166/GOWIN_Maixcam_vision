# GOWIN MaixCAM2 双目视频采集 / FPGA 处理项目

两块 **MaixCAM2** 相机经 **SPI** 把 400×480 RGB565 视频送进 **高云 GW5AT-138（BX72）**，
FPGA 在 DDR3 里做双 bank 缓存，再把两路并排显示到 **800×480 RGB LCD** 上（左 A、右 B）。
本仓库同时包含双目标定数据、算法验证脚本，以及一条实验性的“极线校正”深度链路（未编入当前版本）。

![layout](docs-less) <!-- 左 A 右 B，800×480，3 fps -->

---

## 1. 当前状态

| 项 | 值 |
|---|---|
| 可用基线 | FPGA 源码 = 0x648 版本 + 4 路 SPI 扇出观察脚 |
| 当前位流 | `UserCode 0x00001C2E`（`impl/pnr/FIFO_HS.fs`，构建时生成，**未入库**） |
| 显示 | 800×480，左 400 列 = A 路，右 400 列 = B 路，约 3 fps |
| 同步 | FPGA 输出 3 Hz 50% 方波（P2-9 / P2-10）给两块 MaixCAM2 |
| 深度 | **未实现**；校正引擎与深度思路见 `fpga/attic_depth/`（不参与编译） |

> 引脚约定：文中 **P2-N** 都指 BX72 的 **P2 排针第 N 脚**（不是 Gpio1 编号）。

---

## 2. 硬件与接线

- 相机：两块 MaixCAM2（OS04D10，400×480 RGB565，SPI 13 MHz mode 0）
- FPGA：BX72（GW5AT-138），DDR3 32 bit / 100 MHz 用户时钟，UART 115200
- 屏：ALIENTEK 4.3" 800×480（RGB565，DE 模式）

| 信号 | P2 排针 | FPGA 管脚 | Gpio1 |
|---|---|---|---|
| A_SCK  | P2-1  | F13 | `[0]` |
| A_MOSI | P2-2  | F14 | `[1]` |
| A_CS   | P2-3  | E13 | `[2]` |
| B_SCK  | P2-4  | E14 | `[3]` |
| B_MOSI | P2-5  | D14 | `[4]` |
| B_CS   | P2-6  | D15 | `[5]` |
| STATUS | P2-7  | F16 | `[6]` |
| SYNC   | P2-9 / P2-10 | E16 / D16 | `[8]` / `[9]` |
| LCD_R5 | P2-33 | D20 | `[28]` |
| UART   | N14（独立排针） | — | 115200 8N1 |
| GND    | P2-30 / P2-12 | — | 必须共地 |

> 注意：当前源码里 **B 路 MOSI 接的是 P2-8（E17，Gpio1[7]）**（早期“临时 MOSI 测试脚”的遗留接法），
> 不是 P2-5。使用前请确认接线；要改回 P2-5 需要同时改 `top.v` 和 `bx72.cst`。

### 观察扇出脚（P2-14/16/18/20）

FPGA 把两路 SPI 的时钟/数据并联引出，方便用示波器/逻辑分析仪看：

| P2 | Gpio1 | 信号 |
|---|---|---|
| P2-14 | `[11]` | A_SCK |
| P2-16 | `[13]` | A_MOSI |
| P2-18 | `[15]` | B_SCK |
| P2-20 | `[17]` | B_MOSI |

---

## 3. 数据流

```
MaixCAM2 A ─SPI─▶ spi_slave ▶ spi_pkt_rx (前导/魔数/CRC16/字段) ▶ ddr3_fb_writer ─┐
MaixCAM2 B ─SPI─▶ spi_slave ▶ spi_pkt_rx                              ▶ ddr3_fb_writer ─┼─▶ ddr3_arb ▶ DDR3
                                                                                      │
3 Hz SYNC 输出 ◀───────────── top.v                                                    ▼
                                              ddr3_lcd (800×480 时序 + 行缓存) ◀── 读 DDR
                                                       │
                                                       ▼
                                                      LCD（左 A / 右 B）
```

- 每个 `.v` 模块的端口、内部逻辑、状态机、踩坑记录见 **`fpga/module_docs/`**（每模块一篇，总览在 `00_系统总览.md`）。
- 协议：每次传输 4096 字节包（16×0xAA + magic + type/seq/idx/len + payload + CRC16/CCITT-FALSE + 补零），
  一帧 = HDR + N×DATA + END。
- DDR 地址（拍地址，1 拍 = 256 bit = 16 像素，一帧 12000 拍、每行 25 拍）：

  | 区域 | 拍地址 |
  |---|---|
  | A bank0 / bank1 | 0 / 12000 |
  | B bank0 / bank1 | 24000 / 36000 |
  | （实验）校正 A | 48000 / 60000 |
  | （实验）校正 B | 72000 / 84000 |

---

## 4. 目录结构

```
spi_video/
├── README.md                本文件
├── VERSION                  版本记录（Maix 端采集脚本 / 发送端）
├── app.yaml                 采集 App 描述
├── maixcam2_spi_video_tx.py  Maix 端：SPI 视频发送（3 fps 同步）
├── maixcam2_stereo_capture.py Maix 端：立体标定采集 + SPI 上传
├── fpga/
│   ├── spi_lcd.gprj         Gowin 工程（顶层 top）
│   ├── src/                 全部 Verilog 源码 + bx72.cst + spi_lcd.sdc
│   ├── module_docs/         ★ 每个 .v 的模块级文档（当前以此为准）
│   ├── attic_depth/         实验性深度链路（rectify_eng / rect_ctrl，未编译）
│   ├── tools/run_build.tcl  命令行综合 + 布局布线
│   ├── README.md / MODULES.md  早期文档（部分内容已过时，见 module_docs）
│   └── impl/                构建产物（不入库）
├── calibration/result.json  双目标定结果（内参、畸变、R/T、基线 61.28mm、单应 Q12）
├── captures/AB/             29 对已配准的棋盘格图（A/B）
├── chessboard/              标定板生成脚本和图案
├── tools/                   标定、深度、PnP 等 Python 验证脚本
├── depth_out/               PC 端深度验证的输出图
└── dist/                    Maix 端安装包（zip）
```

---

## 5. 构建

用 Gowin IDE 打开 `fpga/spi_lcd.gprj`（顶层 `top`），Run All → 生成 `fpga/impl/pnr/FIFO_HS.fs`；
或命令行：

```bash
cd fpga
/Applications/GowinIDE.app/Contents/Resources/Gowin_EDA/IDE/bin/gw_sh tools/run_build.tcl
```

- 器件：GW5AT-138C；约束：`src/bx72.cst`、`src/spi_lcd.sdc`；
- 本工程需要 **DDR3 IP 核**（`src/ddr3_memory_interface/`，Gowin 生成，已随源码提供）。

烧录（SRAM Program，UserCode 见 `FIFO_HS.fs`）：

```bash
programmer_cli --device GW5AT-138C --operation_index 2 --fsFile impl/pnr/FIFO_HS.fs
```

---

## 6. 双目标定（离线）

- 相机：OS04D10，2568×1448 传感器，输出 400×480 RGB888，焦距约 505 px；
- 标定板：9×6 内角点，25 mm 方格；
- 结果（`calibration/result.json`）：f_A≈503.4、f_B≈506.1、基线 **61.28 mm**、相对旋转 **4.56°**、
  k1≈-0.015/+0.004；
- 极线校正：左右各一个 3×3 单应（Q12 常数，存在 `fpga/attic_depth/rect_ctrl.v`）；
- 采集脚本见 `maixcam2_stereo_capture.py`（默认 30 帧、1.5 s 间隔、3 Hz 同步触发）。

---

## 7. 实验性深度链路（未编入）

`fpga/attic_depth/`：
- `rectify_eng.v`：Q12 单应重采样（DDR 读 → 24 拍移位除法 → 像素 → DDR 写），带 beat 缓存；
- `rect_ctrl.v`：每来新帧先后校正 A、B，写入 48000/60000、72000/84000（双 bank）。

当时遇到的问题（已记录在模块文档里）：DDR 地址单位（拍→字要 `<<3`）、
读口仲裁重复发读、LCD 行填充余量小（校正读只能在 LCD 空闲时放行）、
单 bank 显示撕裂、beat 缓存键不一致导致极慢。
该链路尚未打通到显示（页 2 / 合成 / 深度热力图都没做进当前版本）。

---

## 8. 已知限制

- 采集帧率由 SPI 13 MHz 决定，约 3 fps；显示刷新 60 Hz（同一帧重复显示）；
- 当前 **只做传输/缓存/显示**，没有立体匹配/深度；
- B 路 MOSI 仍接 P2-8（见 §2 提醒）；
- `fpga/README.md`、`fpga/MODULES.md` 是早期文档（480×800 竖屏阶段），与当前 800×480 左 A 右 B 不一致；
  当前细节请读 `fpga/module_docs/`；
- 构建产物（`impl/`）、Gowin 位流（`*.fs`）、Python venv 未入库。
