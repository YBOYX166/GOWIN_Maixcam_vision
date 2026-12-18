# `ddr3_arb.v` —— DDR3 用户接口仲裁（读优先，两路写轮询）

## 作用
把两路写（A/B）和一路读（LCD）合并成 DDR3 IP 的一组用户接口。**读优先**，两路写按 `wr_pref` 轮询。

## 端口

| 名称 | 方向 | 位宽 | 说明 |
|---|---|---|---|
| `clk` / `rst_n` | in | 1 | 100 MHz，低有效 |
| `wr_req_a / ack_a`, `wr_addr_a[28:0]`, `wr_data_a[255:0]` | in/out | — | A 路写（来自 `ddr3_fb_writer`） |
| `wr_req_b / ack_b`, `wr_addr_b`, `wr_data_b` | in/out | — | B 路写 |
| `rd_req`, `rd_addr[28:0]` | in | — | 读请求（来自 `ddr3_lcd`） |
| `rd_ack`, `rd_data[255:0]`, `rd_valid` | out | — | 读应答与数据 |
| `cmd_ready`, `wr_data_rdy`, `ip_rd_data`, `ip_rd_valid` | in | — | 来自 DDR3 IP |
| `cmd[2:0]`, `cmd_en`, `addr[28:0]`, `wr_en`, `wr_end`, `wdata[255:0]` | out | — | 给 DDR3 IP |
| `wmask`, `burst`, `sr_req`, `ref_req` | out | — | 常数（wmask=0, burst=1, sr_req/ref_req=0） |

## 内部逻辑（分块）

### ① 仲裁策略
```verilog
wire any_wr = wr_req_a | wr_req_b;
wire sel_a  = wr_req_a & (~wr_req_b | ~wr_pref);
wire sel_b  = wr_req_b & (~wr_req_a |  wr_pref);
```
- 读优先：IDLE 里先看 `rd_req`；
- 两路都写请求时用 `wr_pref` 轮询，写完翻转 `wr_pref`。

### ② 状态机

| 状态 | 动作 |
|---|---|
| `IDLE` | 有读 → 发读命令（`cmd=001`，锁 `addr`）；否则有写 → 锁 `wr_sel`、`cmd=000`、`addr/wdata`，`cmd_en/wr_en/wr_end=1` → `WR_CMD` |
| `RD_CMD` | `cmd_ready` → `cmd_en=0`，`rd_ack=1` → `RD` |
| `RD` | `ip_rd_valid` → 锁 `rd_data`，`rd_valid=1` → `IDLE` |
| `WR_CMD` | 命令和数据分别应答：各自 ready 就撤各自的 enable；两者都完成 → 给对应 `wr_ack`，翻 `wr_pref` → `WR` |
| `WR` | 一拍 → `IDLE` |

### ③ 握手时序（重要）
- 写：`beat_req` 保持到 `beat_ack`；写数据在 `beat_req` 期间必须稳定（writer 用 FIFO 输出保证）；
- 读：`rd_req` 保持到 `rd_ack`（`rd_ack` 是单拍），之后等 `rd_valid`（另一个单拍）取 `rd_data`；
- **`rd_req` 必须在 `rd_ack` 后立刻撤掉**：如果一直保持到 `rd_valid`，仲裁器回到 IDLE 时会再发一次读（踩过的坑）。

## 关键点
- 地址是 **32 bit 字地址**（BL8 每次 8 字），拍地址要 `<<3`；
- 读和写都可能等 `cmd_ready`；读数据在 `RD` 状态等 `ip_rd_valid`；
- `wr_ack` 是给 writer 的“这一拍已被接收”；
- 读优先意味着：如果 LCD 一直请求读，写会被延后，但 SPI 写只有 3 fps，实际不会饿死。
