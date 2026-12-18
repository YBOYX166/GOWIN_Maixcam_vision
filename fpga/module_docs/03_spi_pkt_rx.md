# `spi_pkt_rx.v` —— 4096 字节定长包解析（前导/魔数/校验/字段/像素）

## 作用
把 `byte_unswap` 送来的逻辑字节流拆成 4096 字节的包，检查前导、魔数、CRC16、序号，解析 HDR/DATA/END 字段，并输出**像素字节流**和**帧完成**信号。

## 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `SRC_W` | 400 | 期望帧宽（HDR 必须匹配） |
| `SRC_H` | 480 | 期望帧高 |
| `PAYLOAD_MAX` | 4068 | DATA 包最大负载 |

## 端口

| 名称 | 方向 | 位宽 | 说明 |
|---|---|---|---|
| `clk` / `rst_n` | in | 1 | 100 MHz，低有效复位 |
| `raw_valid` / `raw_byte` | in | 1 / 8 | 来自 spi_slave 的原始字节流 |
| `hdr_valid` | out | 1 | HDR 包解析成功，单拍；同时带出下面字段 |
| `hdr_w` / `hdr_h` | out | 16 | 宽 / 高 |
| `hdr_fmt` | out | 2 | 格式（0=RGB565…，与 Maix 端定义一致） |
| `hdr_bpp` | out | 2 | 每像素字节数（2=RGB565） |
| `hdr_bytes` | out | 32 | 一帧字节数 |
| `pix_valid` / `pix_byte` | out | 1 / 8 | 像素字节流（只有 DATA 包、且 CRC 通过后才放行） |
| `frame_done` | out | 1 | 一帧完整且全部校验通过，单拍 |
| `end_chunks` | out | 16 | END 包里报的 DATA 包数 |
| `crc_err` | out | 1 | 任一包 CRC 错，单拍 |
| `frame_active` | out | 1 | 当前正处于一帧之中 |
| `magic_seen` | out | 1 | 4 字节魔数匹配，单拍 |
| `last_hdr_w/h` | out | 16 | 最近一次 HDR 里的宽/高（不管 HDR 是否合法） |
| `unswap_ovf` | out | 1 | 反交换 FIFO 溢出（调试） |

## 包格式（每包 4096 字节）

```
16×0xAA   pre              (S_PRE)
A5 5A C3 3C                (S_MAG，判 swap_mode)
magic 再来一遍（逻辑字节）  (S_MCRC，进 CRC)
type seq idx(u16 LE) len(u16 LE) payload   (S_HDR / S_PAY)
CRC16/CCITT-FALSE（大端）  (S_CRC)
0x00 补齐到 4096
```
- `type`: 0x01 HDR、0x02 DATA、0x03 END、0x10 INFO；
- CRC 覆盖：magic + type + seq + idx + len + payload；
- HDR payload: w u16, h u16, fmt u8, bpp u8, frame_bytes u32, fps×10 u16。

## 内部逻辑（分块）

### ① 反交换模式判定
- 从 `raw_byte` 收前导 16×0xAA，再收 4 字节魔数；
- 魔数 3 种形式 → `swap_mode`：
  - `A55A_C33C` → 0（不反交换）
  - `5AA5_3CC3` → 1（2 字节组反）
  - `3CC3_5AA5` → 2（4 字节组反）
- 之后 `byte_unswap` 按 `swap_mode` 吐逻辑字节流。

### ② 状态机（6 个状态）

| 状态 | 做的事 |
|---|---|
| `S_PRE` | 数 16 个 0xAA；满了进 S_MAG |
| `S_MAG` | 收 4 字节魔数，判定 `swap_mode`，进 S_MCRC |
| `S_MCRC` | 把 magic 4 字节再喂进 CRC（逻辑字节），进 S_HDR |
| `S_HDR` | 解析 type/seq/idx/len；是 HDR 就取字段并校验 `hdr_ok`；是 DATA 就进 S_PAY；是 END 就核对包数 |
| `S_PAY` | 透传 payload：DATA 的 payload 作为 `pix_byte/pix_valid` 输出，同时进 CRC |
| `S_CRC` | 收 2 字节 CRC（大端），与本地 CRC 比对；错了 `crc_err`；对就清余量 |

### ③ CRC16/CCITT-FALSE
- init `0xFFFF`，多项式 `0x1021`，MSB 先，每字节 8 拍；
- 100 MHz 下 8 拍/字节，SPI 每字节间隔约 46 拍（100 MHz / 13 MHz×8），**不需要查表或流水**；
- 输入 `byte_unswap` 有 `out_ready` 握手，CRC 忙时会拖住它（FIFO 吸收）。

### ④ 帧级逻辑（跨包保持）
- `frame_active`：收到合法 HDR 置位，`frame_done` 或出错清除；
- `expected_idx`：DATA 包的 `idx` 必须从 0 连续；
- `data_bytes`：累计 DATA 负载字节数，最后和 HDR 的 `frame_bytes` 对账；
- `chunk_count`：DATA 包数，最后和 END 包里报的数对账；
- `hdr_ok`：`w==SRC_W && h==SRC_H && bpp==2 && frame_bytes==SRC_W*SRC_H*2`（其余字段宽容）；
- **只有** HDR 合法 + 所有 DATA 序号连续 + CRC 全对 + END 对账一致 → `frame_done` 单拍。

### ⑤ 调试输出
- `magic_seen` 单拍；`last_hdr_w/h`；`unswap_ovf`。

## 关键点
- 每包以 16×0xAA 开头，所以任意位置都可以重新同步；
- 帧状态跨包保持，只有 CS 或者新的合法 HDR 会清；
- DATA 包的像素在**包 CRC 通过后**才放行给下游吗？—— 不是：`pix_valid` 在 S_PAY 里逐字节输出（为保持吞吐），`frame_done` 才是最终“整帧可信”的结论；`ddr3_fb_writer` 用 `frame_done` 判断整帧是否有效（`wr_ok` 也要检查计数）；
- 帧状态机对错包/掉包比较宽容（靠序号和 END 对账兜底）。
