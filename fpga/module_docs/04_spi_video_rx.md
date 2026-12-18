# `spi_video_rx.v` —— 单路视频输入封装

## 作用
把「SPI 从机 + 包解析 + 写帧缓存」封成一路，供顶层实例化两次（A 路 / B 路）。同时输出一堆调试计数。

## 参数

| 参数 | 说明 |
|---|---|
| `BASE_OFS` | 本路帧缓存的起始拍地址（A=0，B=24000） |

## 端口

| 名称 | 方向 | 位宽 | 说明 |
|---|---|---|---|
| `clk` / `rst_n` | in | 1 | 100 MHz，视频域复位 |
| `sck` / `mosi` / `cs_n` | in | 1 | SPI 三线 |
| `disp_bank_sync` | in | 1 | LCD 当前显示 bank（已同步到 100 MHz 域） |
| `beat_ack` | in | 1 | 仲裁器已收下这一拍 |
| `beat_req` / `beat_addr` / `beat_data` | out | 1 / 29 / 256 | 向 DDR 仲裁器写拍 |
| `frame_ready` / `ready_bank` / `wr_bank` / `wr_ok` | out | 1 | 帧状态（见下） |
| `dbg_bytes/hdr/done/crc/magic/pix` | out | 32 | 调试计数 |
| `dbg_hdr_w/h` | out | 16 | HDR 里的宽高 |
| `dbg_last/csfalls/aa/nz/ff` | out | 8/16 | 原始字节诊断 |
| `frame_evt` | out | 1 | HDR 被接受时单拍（用于测 A/B 帧头时间差） |

## 内部逻辑（分块）

### ① 子模块连接
```
sck/mosi/cs_n ─▶ spi_slave ─▶ byte/valid
                    ▼
                 spi_pkt_rx ─▶ hdr_* / pix_* / frame_done
                    ▼
                 ddr3_fb_writer ─▶ beat_req/addr/data（写 DDR）
```

### ② 帧状态含义
- `frame_ready`：至少收到过一帧；
- `ready_bank`：最近完成的那一帧在哪个 bank；
- `wr_bank`：下一帧要写哪个 bank；
- `wr_ok`：当前帧写入过程中的“合格”标志（帧头合法且计数对得上）。

### ③ 调试计数（每个都是 32 位计数）
- `dbg_bytes`：spi_slave 收到的字节数；
- `dbg_hdr`：hdr_valid 次数；
- `dbg_done`：frame_done 次数；
- `dbg_crc`：crc_err 次数；
- `dbg_magic`：magic_seen 次数；
- `dbg_pix`：writer 的 `pix_count`（当前帧已接收的像素数）；
- `dbg_csfalls/aa/nz/ff/last`：原始字节统计（判断线序/位对齐的现场诊断）。

## 关键点
- 两路完全独立，唯一共享的是 DDR 仲裁器；
- `BASE_OFS` 决定这一路的帧缓存区域（A 0，B 24000 拍），bank 偏移由 writer 内部加 `12000`；
- `disp_bank_sync` 是“显示正在读哪个 bank”，writer 用它来避免写到正在显示的 bank；
- top 把 `a_pix`（串口里）接成了 `frame_evt` 时间差，`crc` 接成了 magic 计数（不是真的 CRC 错误数，看串口时注意）。
