# `dbg_uart.v` —— 每秒打印一次状态

## 作用
用一块小型“消息表”+ 一个状态机，把 A/B 两路的计数器每秒打印一次。

## 端口

| 名称 | 方向 | 位宽 | 说明 |
|---|---|---|---|
| `clk` / `rst_n` | in | 1 | 100 MHz |
| `a_bytes/a_hdr/a_done/a_crc/a_pix` | in | 32 | A 路 5 个计数值 |
| `b_bytes/b_hdr/b_done/b_crc/b_pix` | in | 32 | B 路 5 个计数值 |
| `a_rdy` / `b_rdy` | in | 1 | 是否有帧 |
| `init` | in | 1 | DDR 初始化完成标志 |
| `tx` | out | 1 | 串口输出 |

## 内部逻辑（分块）

### ① 消息表 `msg[0:255]`（159 字节）
- 用 `initial` 预置一串 8 bit 字节，构成 ASCII 文本 + 占位符：
  - 普通字符：低字节直接发；
  - 占位符：最高位 = 1，`[6]`=通道（0=A，1=B），`[5:3]`=字段号，`[2:0]`=十六进制位序号；
- 字段号：0 bytes、1 hdr、2 done、3 crc、4 pix、5 rdy、6 init。

### ② 取值 & 转 ASCII
- 根据 `{chan, field}` 从 A/B 对应计数里取值 `val`；
- 取 `nib = val >> (nib_r*4)` 的低 4 位 → 转 ASCII（0-9、A-F）。

### ③ 发送状态机
```
0: 等 uart 空闲 → 取 msg[idx]
1: 解析占位符（保存 chan/field/nib，并锁存 val）
2: 发一个字节（占位符发 hex 字符，普通字符发原字节）
3: 等 1 拍
4: 等 uart 空闲 → idx+1（发完 LEN 字节则进 5）
5: 空等 100 000 000 拍（100 MHz 下 1 s）→ 回 0
```
- 也就是说：**每秒发一次完整状态串**。

## 关键点
- 打印格式见 `top.v` 的接线：`A bytes=… hdr=… done=… crc=… pix=… rdy=… B … I=…`；
- `top.v` 里把 `crc` 接到了 magic 计数、把 `pix` 接到了 skew_ticks（不是真正的 CRC 错误数/像素数），看串口时别误会；
- 消息表是 `initial` 写法（综合后变 ROM）。
