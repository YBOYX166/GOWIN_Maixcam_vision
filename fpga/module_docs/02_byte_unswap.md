# `byte_unswap.v` —— 字节序反交换（1/2/4 字节组）

## 作用
MaixCDK 对超过 50 字节的 SPI 传输会把字节按 2 或 4 字节一组反序。本模块按 `mode`（由魔数判断）把字节流**反交换回逻辑顺序**。

- `mode=0`：1 字节一组，直通；
- `mode=1`：2 字节一组，组内逆序（b1 b0）；
- `mode=2`：4 字节一组，组内逆序（b3 b2 b1 b0）。

## 端口

| 名称 | 方向 | 位宽 | 说明 |
|---|---|---|---|
| `clk` | in | 1 | 主时钟 100 MHz |
| `rst_n` | in | 1 | 复位，低有效 |
| `rst` | in | 1 | 单拍：清空 FIFO/分组状态（每包开始） |
| `mode` | in | 2 | 0/1/2 = 1/2/4 字节组 |
| `in_valid` | in | 1 | 输入字节有效 |
| `in_byte` | in | 8 | 输入字节 |
| `out_ready` | in | 1 | 下游接收 |
| `out_valid` | out | 1 | 输出字节有效 |
| `out_byte` | out | 8 | 输出字节 |
| `overflow` | out | 1 | 输入溢出（FIFO 满） |

## 内部逻辑（分块）

### ① 输入 FIFO（8×8 bit）
- `wptr/rptr/count`；`do_write = in_valid && can_write`；
- `can_write = (count<8) || (pop_en && count!=0)`（同拍有读就允许写）；
- 满且 `in_valid` → `overflow<=1`。

### ② mode 0：直通 + skid 寄存器
- 从 FIFO 弹出到 `skid/skid_valid`；
- `out_valid = skid_valid`，`out_byte = skid`；
- 被下游取走（`out_valid && out_ready`）就清 `skid_valid`。

### ③ mode 1/2：组收集 + 组输出
- 收集：`gcnt` 从 0 数到 `gsize-1`，从 FIFO 依次把字节存进 `b0..b3`；
  - 收满一组（第 `gsize` 个）→ `emitting<=1, emit_idx<=0`；
- 输出：按逆序输出 —— 4 字节组依次 `b3,b2,b1,b0`；2 字节组依次 `b1,b0`；
- `emit_idx==gsize-1` 且被下游接收 → `emitting<=0`。

### ④ 输出握手
```verilog
if (out_valid && out_ready) begin
    if (mode==0) skid_valid<=0;
    else if (emit_idx==gsize-1) emitting<=0;
    else emit_idx<=emit_idx+1;
end
```

## 关键点
- 前面加 8 字节 FIFO 是为了吸收抖动：26 MHz SPI 下字节间隔约 307 ns，而 CRC 每字节要 8×100 MHz = 80 ns，4 字节组输出要 320 ns，和输入间隔几乎一样，边界会丢字节；FIFO + 组收集器可避免；
- `rst` 每包开始时清一次（由 spi_pkt_rx 控制）；
- mode 0 走 skid 单字节缓冲，不经过组收集。
