# `top.v` —— 顶层

## 作用
把所有模块连起来：PLL、复位链、DDR3 IP、两路 SPI 接收、DDR 仲裁、LCD 显示、同步输出、串口调试和所有引脚。

## 端口

| 名称 | 方向 | 位宽 | 说明 |
|---|---|---|---|
| `Clk` | in | 1 | 50 MHz（Y18） |
| `Rst_n` | in | 1 | 复位，低有效（KEY2，V17） |
| `Gpio0` | inout | 36 | P1：LCD 控制 + RGB 数据 |
| `Gpio1` | inout | 36 | P2：SPI A/B、状态、同步、LCD_R5 |
| `Led[1:0]` | out | 2 | LED0=DDR 初始化完成；LED1=任意一路有帧 |
| `uart_tx` | out | 1 | N14，115200 |
| `ddr_*` | 多个 | — | DDR3 物理接口（地址/控制/数据/DQS） |

## 内部逻辑（分块）

### ① 时钟与复位
```
sys_pll: 50M → lcd_pclk(33.33M) / mem_clk(400M) / spi_clk(100M) / lock
por_cnt（spi_clk 域）数 1 000 000 拍 → por_n
rst_ddr_n = Rst_n & pll_lock & por_n       → DDR3 IP
DDR3 IP → ddr_clk_out(100M) + ddr_init_calib
rst_vid_n = por_ddr_n & ddr_init_calib     → 视频逻辑（100 MHz 域）
rst_lcd_base_n：Rst_n & pll_lock & por_n 在 lcd 域同步 4 级
```

### ② DDR3 IP
`DDR3_Memory_Interface_Top u_ddr3`：`clk`=50 MHz 参考、`memory_clk`=400 MHz、`clk_out`→`ddr_clk_out`（用户 100 MHz）、`init_calib`。

### ③ 两路输入
```verilog
spi_video_rx #(.BASE_OFS(29'd0))     u_rx_a (...);   // A：P2-1/2/3
spi_video_rx #(.BASE_OFS(29'd24000)) u_rx_b (...);   // B：P2-4/5/6
```
各自接自己的 SPI 引脚，输出 `beat_req/addr/data` 给仲裁器、`frame_ready/ready_bank` 给显示逻辑。

### ④ DDR 仲裁
`ddr3_arb u_arb`：两路写（A/B）+ 一路读（LCD）。读优先，A/B 写轮询。

### ⑤ LCD 域的帧同步 / bank 切换
- `frame_ready_a/b`、`ready_bank_a/b` 从 ddr 域 2 级同步到 lcd 域；
- `disp_bank_a/b`：在 `lcd_frame_start` 时切换；
  - 两路都有效 → 两路**成对**切换（左右画面来自同一批帧）；
  - 只接一路 → 那一路单独切。
- `disp_bank` 再 2 级同步回 ddr 域 → `disp_bank_sync_a/b`（给 writer 避免写正显示的 bank）；
- `any_ready = frame_ready_lcd_a | frame_ready_lcd_b` → LED1、P2-7。

### ⑥ TFT 复位
`tft_cnt` 数 333 333 拍（约 10 ms，lcd 域）→ `tft_rst_n` 给屏。

### ⑦ LCD
`ddr3_lcd u_lcd`：给 `frame_valid`、`disp_bank`、DDR 读口，收回 `lcd_rgb/lcd_de/hs/vs/clk` 和 `frame_start`。

### ⑧ 3 Hz 同步脉冲（给两路 Maix）
```verilog
if (sync_cnt == 25'd16_666_666) begin sync_cnt<=0; sync_tog<=~sync_tog; end
else sync_cnt <= sync_cnt + 1;
wire sync_level = sync_tog;   // 3 Hz, 50% 占空比
```
- 输出到 `Gpio1[8]`（P2-9，E16）和 `Gpio1[9]`（P2-10，D16），两路一样。

### ⑨ 引脚映射（GPIO 部分）
- LCD 控制：`Gpio0[1]`=RESET、`Gpio0[7]`=BL、`Gpio0[6]`=DE、`Gpio0[8]`=HS、`Gpio0[9]`=VS、`Gpio0[11]`=CLK；
- LCD RGB 数据：`Gpio0` 若干位 + `Gpio1[28]`（R5）；
- `Gpio1[6]`（P2-7）= `any_ready` 状态输出；
- `Gpio1[8]/[9]`（P2-9/10）= 3 Hz 同步；
- SPI 输入引脚在 `bx72.cst` 里约束（`Gpio1[0..2]`、`[3..5]`）。

### ⑩ 调试串口
```
dbg_uart u_dbg: a_bytes/hdr/done/crc(接的 magic)/pix(接的 skew_ticks)
              b_bytes/hdr/done/crc(接的 magic)/pix(接的 {seen_a_cs,seen_b_cs})
```
每秒打印一行 A/B 状态。

## 关键点
- `Rst_n` 是板载 KEY2，按一下会复位整个视频链路；
- `sync_cnt` 在 `rst_vid_n` 域（DDR 初始化完成后才开始）；
- 两组 GPIO 都是三态（`oe` 控制方向），SPI 输入脚 `oe=0`；
- 这里的 `frame_ready` 一旦置 1 就不会再清 0（除非复位），所以显示判断“有没有帧”用它就行。
