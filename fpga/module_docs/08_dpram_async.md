# `dpram_async.v` —— 异步双口 RAM（BSRAM）

## 作用
简单的双口 RAM：**写**用摄像机/DDR 时钟，**读**用 LCD 像素时钟；综合成 BSRAM。工程里用来做行缓存。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `DATA_W` | 12 | 位宽（行缓存用 16） |
| `ADDR_W` | 19 | 地址位宽 |
| `DEPTH` | 800×480 | 深度 |

## 端口

| 名称 | 方向 | 说明 |
|---|---|---|
| `wr_clk` / `wr_en` / `wr_addr` / `wr_data` | in | 写口（同步写） |
| `rd_clk` / `rd_addr` / `rd_data` | in / in / out | 读口（同步读，**1 拍延迟**） |

## 内部逻辑
```verilog
always @(posedge wr_clk) if (wr_en) mem[wr_addr] <= wr_data;
always @(posedge rd_clk) rd_data <= mem[rd_addr];
```
- 读是**同步读**：地址给定后，下一个时钟沿出数据（使用时注意 1 拍延迟）；
- 没有写时读（no-change）优化，也没有清零。

## 关键点
- 两个时钟域互相独立（异步双口）；
- 工程里实例化 2 块（`u_lb0/u_lb1`，`DATA_W=16, ADDR_W=10, DEPTH=1024`）按行奇偶乒乓；
- `DEPTH` 要大于等于 512（行缓存里一行 800 个点用 10 位地址）；
- 综合成 BSRAM 靠 `syn_ramstyle = "block_ram"` 属性。
