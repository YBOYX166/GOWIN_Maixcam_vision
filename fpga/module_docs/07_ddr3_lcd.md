# `ddr3_lcd.v` —— LCD 时序 + 行缓存 + A/B 拼屏

## 作用
产生 800×480 RGB 屏的全部时序（HS/VS/DE/CLK），用 DDR 读出来的两路帧**填行缓存**，再把缓存按 **左 A 右 B** 送到屏上；另外负责上电的测试彩条。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `H_ACTIVE/H_FP/H_SYNC/H_BP/H_TOTAL` | 800/40/128/88/1056 | 行时序（33.33 MHz 下） |
| `V_ACTIVE/V_FP/V_SYNC/V_BP/V_TOTAL` | 480/2/2/25/525 | 场时序 |
| `TEST_FRAMES` | 120 | 每幅测试彩条持续的帧数（约 2 s），0 关闭首轮 |
| `H_POL/V_POL` | 0 | 同步极性 |

## 端口

| 名称 | 方向 | 位宽 | 说明 |
|---|---|---|---|
| `lcd_pclk` / `lcd_rst_n` | in | 1 | LCD 像素时钟 33.33 MHz，复位 |
| `ddr_clk` / `ddr_rst_n` | in | 1 | DDR 域 100 MHz（行缓存写 + 取数状态机） |
| `frame_valid_a/b` | in | 1 | A/B 是否有帧（lcd 域同步后的 `frame_ready`） |
| `disp_bank_a/b` | in | 1 | 当前显示 bank（lcd 域） |
| `init_calib` / `ddr_clk_en` | in | 1 | DDR 初始化完成 → 才启动取数 |
| `rd_req` / `rd_addr` | out | 1 / 29 | 向仲裁器读 DDR（**字地址**） |
| `rd_data` / `rd_valid` / `rd_ack` | in | 256 / 1 / 1 | 读数据与应答 |
| `lcd_rgb` | out | 24 | RGB888 |
| `lcd_de` / `lcd_hs` / `lcd_vs` / `lcd_clk` | out | 1 | 屏时序 |
| `frame_start` | out | 1 | 场起始单拍（给 top 做 bank 切换） |

## 内部逻辑（分块）

### ① 时序发生器（lcd 域）
```
hcnt 0..1055, vcnt 0..524
DE 有效窗口：hcnt 216..1015, vcnt 27..506（800×480）
src_h = hcnt - 216（0..799），src_v = vcnt - 27（0..479）
frame_start = (hcnt==1055)&&(vcnt==524)
line_start  = (hcnt==0)&&(vcnt 在有效区)
```
- 800 列有效像素里：`src_h<400` = A 半屏，`>=400` = B 半屏（像素地址 400 偏移）。

### ② 行缓存（2 块 dpram，按行奇偶交替）
- 每块：`dpram_async #(16, 10, 1024)`，即一行 800 像素 + 余量；
- 写（ddr 域）：`lb_sel = cur_line[0]` 决定写哪块；地址 `half?400:0 + beat*16 + wpix`；
- 读（lcd 域）：`lb_rd_sel = src_v[0]`，地址 `src_h`；
- 即：**当前行显示读一块，下一行在读（预取）另一块**。

### ③ 取数状态机（ddr 域）

| 状态 | 动作 |
|---|---|
| `S_IDLE` | 等 `frame_start`（场开局）或 `line_start`（行开局）；清 `beat/half`；进 `S_CHECK` |
| `S_CHECK` | A 半屏：`frame_valid_a` 有效 → `S_RD`，否则 `S_FILL`（填黑）；B 半屏同理 |
| `S_RD` | 发读：`this_beat = base + cur_line*25 + beat`，`this_addr = this_beat<<3`；等 `rd_ack` → `S_WR` |
| `S_WR` | 等 `rd_valid` 锁 256 bit；再逐像素写进行缓存（16 拍/拍）；写完 25 拍 → A 半屏转 B 半屏，B 半屏转 `S_WAIT` |
| `S_FILL` | 没有帧时把整行 400 像素填 0（黑），然后转下一半 |
| `S_WAIT` | 一行填完 → `S_IDLE` |

- 一帧 400×480 = 25 拍/行 × 2 半屏 × 480 行。
- `this_beat` 用的是 `base + line*25 + beat`（拍地址），输出到 `rd_addr` 时 `<<3` 成字地址。

### ④ 基址
```verilog
base_a = BASE_A + (disp_a_s ? 12000 : 0);   // 0 / 12000 拍
base_b = BASE_B + (disp_b_s ? 12000 : 0);   // 24000 / 36000 拍
```
- `disp_a_s/b` 是 `disp_bank_a/b` 同步到 ddr 域的值；
- `BASE_A=0`、`BASE_B=24000`。

### ⑤ 测试彩条
- `TEST_FRAMES=120`：上电先显示 7 幅（红/绿/蓝/白/黑/灰度条/位图案），每幅 120 帧；
- 一旦 `frame_valid` 有效且（已测过或 `TEST_FRAMES==0`）→ `video=1`，切到视频；
- `page` 是测试图序号 0..6，`dwell` 是停留帧数。

### ⑥ 输出
- 行缓存读出的 16 bit RGB565 → 扩展成 24 bit RGB888（补低位）；
- `de_r/hs_r/vs_r` 打一拍输出，与 DE 对齐；
- `lcd_clk = ~lcd_pclk`（下降沿输出）。

## 关键点
- **行缓存写入和显示读取在同一个 RAM 上**（异步双口），写的是“下一行”的缓冲，读的是“当前行”，两者奇偶不同，不会打架；
- LCD 每行要在约 3168 个 100 MHz 周期内填完两半行（50 拍），余量很小：**任何额外的读延迟或 DAV 都很容易把它拖过关**（这是深度那版反复出问题的根源）；
- 读地址是 32 bit 字地址（`<<3`）；
- `frame_valid` 用 `frame_ready`（一旦有帧就一直为 1），所以没有帧时行缓存会变黑；
- 画面撕裂靠“帧起始切 bank”避免（在 top 里做）。
