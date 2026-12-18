# `rect_ctrl.v` —— 两路校正控制器（`attic_depth/`，**未编入工程**）

## 作用
每检测到一帧新图，**先校正 A、再校正 B**，把结果写到 DDR 里新的区域（双 bank），并给出“校正完成”和“写完的 bank”。

## 端口

| 名称 | 方向 | 说明 |
|---|---|---|
| `clk` / `rst_n` | in | 100 MHz，低有效 |
| `frame_ready_a/b`, `ready_bank_a/b` | in | 两路帧状态 |
| `rd_req / rd_addr / rd_ack / rd_data / rd_valid` | in/out | 与顶层读仲裁器相连（A/B 两个引擎二选一） |
| `wr_req / wr_addr / wr_data / wr_ack` | in/out | 与仲裁器 C 写口相连 |
| `busy` | out | 正在校正 |
| `done_tog` | out | 每完成一对 A+B 翻转一次 |
| `rect_bank` | out | 刚写完的那一对所在的 bank |

## 内部逻辑（分块）

### ① 两个引擎 + 二选一
- 实例化 `rectify_eng` 两次：
  - A：H = 左目单应，`dst_a = 48000 + (dst_bank ? 12000 : 0)`；
  - B：H = 右目单应，`dst_b = 72000 + (dst_bank ? 12000 : 0)`；
- 同一时刻只有一个引擎在跑：`run_a = (st == S_RUNA) || (st == S_WAITA)`；
  - 读口/写口按 `run_a` 二选一；`rd_ack/wr_ack` 也只回给正在跑的那个。

### ② 状态机
| 状态 | 动作 |
|---|---|
| `S_IDLE` | 等 `(frame_ready_a && ready_bank_a != last_a)` 或 B 同理；记下源 bank（`a_src_sel / b_src_sel`），`start_a` 单拍 → `S_WAITA` |
| `S_WAITA` | 等 `done_a` → `start_b` 单拍 → `S_RUNB` |
| `S_RUNB` | 等 `done_b` → `rect_bank<=dst_bank`、`dst_bank<=~dst_bank`、`done_tog<=~done_tog` → `S_IDLE` |

- 源基址：`src_a = a_src_sel ? 12000 : 0`；`src_b = 24000 + (b_src_sel ? 12000 : 0)`（拍地址）。

### ③ 与显示对接（原本打算）
- `done_tog` + `rect_bank` 同步到 LCD 域；
- 在 `lcd_frame_start` 时把 `rect_bank_lcd` 切到刚完成的那一对；
- `ddr3_lcd` 在页 2 用 `48000/72000 + rect_bank_lcd*12000` 作为基址。

## 关键点
- `last_a/last_b` 记录“上次处理过的 bank”，bank 一变就触发一次新的校正；
- 双 bank 保证“显示读的”和“校正写的”不是同一份；
- 读口必须经过顶层的仲裁（LCD 优先 + 只在 LCD 空闲时给校正）——直接接仲裁器会把显示拖垮；
- 这一版**没有编进工程**（`spi_lcd.gprj` 里没有它），页 2 显示、合成、深度也都还没做进当前可用版本。
