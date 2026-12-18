# `spi_slave.v` —— SPI 从机（位采样 → 字节）

## 作用
在 100 MHz 主时钟下，用 **SCK 上升沿**采样 MOSI，每 8 位拼出一个字节，输出 `data[7:0]` + `valid`（单拍脉冲）。

## 端口

| 名称 | 方向 | 位宽 | 说明 |
|---|---|---|---|
| `clk` | in | 1 | 主时钟（工程里是 `ddr_clk_out` 100 MHz） |
| `rst_n` | in | 1 | 同步复位，低有效 |
| `sck` | in | 1 | SPI 时钟，来自 MaixCAM2 B20 |
| `mosi` | in | 1 | 主出从入，来自 MaixCAM2 B18 |
| `cs_n` | in | 1 | 片选，低有效（B21） |
| `data` | out | 8 | 收到的一个字节 |
| `valid` | out | 1 | 字节有效，单拍脉冲 |

## 参数
无。

## 内部逻辑（分块）

### ① 输入同步（3 个 2 级触发器）
```verilog
sck_s  <= {sck_s[0],  sck};
mosi_s <= {mosi_s[0], mosi};
cs_s   <= {cs_s[0],   cs_n};
```
- `sck_rise = sck_s[0] & ~sck_s[1]`：同步后的 SCK 上升沿；
- `cs_fall  = cs_s[1] & ~cs_s[0]`：CS 下降沿；
- `cs_act   = ~cs_s[1]`：CS 处于有效（低）状态。

### ② 位计数 / 移位
- `cs_fall` → `bit_cnt<=0, sh<=0, valid<=0`；
- `cs_act && sck_rise` 时：`sh <= {sh[6:0], mosi_s[0]}`（左移进来）；
- 第 8 位（`bit_cnt==7`）时：`data <= {sh[6:0], mosi_s[0]}; valid<=1; bit_cnt<=0`；
- 其它时间 `valid<=0`。

## 关键点
- **SPI 模式 0**（CPOL=0，CPHA=0）：上升沿采样；
- 只对 SCK 上升沿计数，没有位超时；
- `valid` 是单拍脉冲，下游必须当拍接收（没有握手）；
- 输入经过 2 级同步，实际采样点比 SCK 上升沿晚 2 个主时钟；
- 注释写“150MHz”是旧值，现在是 100 MHz。
