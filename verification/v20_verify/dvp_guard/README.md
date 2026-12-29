# DVP 双摄离线回归

在仓库根目录执行。只用 Python 标准库和 Icarus。可从 PATH 读取 `iverilog` 和 `vvp`，也可设置 `PG200_OSS` 或 `OSS_CAD_SUITE` 指向含 bin 和 lib 的根目录。本机默认路径为 `D:/cerc01/oss-cad-suite`。

```powershell
python -B verification/v20_verify/dvp_guard/check.py
python -B verification/v20_verify/dvp_guard/check.py --integration --vga
```

第一条在仓库 V9 RTL 上运行输入和行撤销回归。第二条另外检查指定 SRAM 快照的顶层接口、UART 和一对完整 VGA 帧。可用 `--snapshot` 传入审核过的相同快照副本，生成器会核对源码摘要。临时文件、生成的 RTL、可执行仿真和结果日志都在 `.sim_out/v20/dvp_guard/`。所有测试串行运行，不生成波形文件。完整 VGA 仿真在本机观察到 vvp 的峰值工作集约 12 MB。

## 已执行的测试

| 测试 | 配置 | 结果 |
| --- | --- | --- |
| 原时序和两级寄存各一次 | 48×6，两个 PCLK 周期 12 / 14 ns，核心周期 10 ns | 每组 10 帧提交、10 帧撤销、4373 对像素，19461 个核心拍 |
| 原时序和两级寄存各一次 | 48×6，PCLK 周期 6.84 / 6.94 ns | 每组 10 帧提交、10 帧撤销、4373 对像素，10942 拍 |
| 原时序和两级寄存各一次 | 640×6，PCLK 周期 6.84 / 6.94 ns | 每组 10 帧提交、10 帧撤销、58245 对像素，133164 拍 |
| 真实行宽和高度 | 640×480，两级寄存 | 1 帧提交、0 帧撤销、307200 对像素，864606 拍 |
| 单独驱动行配对器 | 8 次撤销和旧行跳过 | 8 条记录，lost 增加 9，新票打断会多计被拒收的一帧 |
| 3 种模式的顶层接口 | 指定 V19 快照，Icarus 局部展开 | 通过，模式 0 三份替换文件按统一换行核对原文 |
| 串口端到端 | 原版 A5 39、延后到达的 HDMI 回复、C2 和待发溢出 | 8N2 逐位接收，原消息顺序、两项 CRC、C2 逐字段比对全部通过 |

每组 20 帧的注错安排覆盖左眼少 1 字节、右眼多 1 字节、偶数字节短行、行内单拍 HREF 间断、末行少 1 和多 1 字节、缺整行、额外行、首行双眼同时异常及独立核心错误。正常行之间留有可变间隔。双眼时钟彼此独立，核心端周期性暂停接收。在帧切换时提前送出新票，验证原有 `pair_boundary_v9` 在上一帧尚未退出时保持正确的票据。

`tb_dvp_guard.sv` 同时运行未经修改的 `camera_lines_v9` 和 `line_pair_v9`。参考路径用独立移位寄存器补偿 0 或 2 个 PCLK 边沿。每拍检查相机推送时刻、VSYNC 翻转、行描述符、等待期间稳定性、读写指针相关动作、光栅标记和提交或撤销。另由帧、行、列和眼别独立计算期望 RGB565 与亮度。坏行之前的有效前缀允许通过，测试逐点阻止坏行及其后缀进入处理流，并检查下一次曝光的全部像素。表中的总拍数包含激励和消隐，不等于硬件帧率。

`tb_dvp_causes.sv` 额外区分禁止、新票打断、超时、核心错误、左序号错、右行号错、提前结束以及跳过旧行后的右序号错。还检查空眼标签归零和丢弃数。

`tb_dvp_uart.sv` 使用生成的真实 UART 与原有发送器，从 TX 引脚接收 68 字节。Python 独立核对 CRC16、字节序、相机及行号。对 C2 的 24 个字节分别翻转一位，24 种损坏均被拒绝。下列为这次仿真的合成样例，不读取任何设备或实拍文件。

```powershell
python -B verification/v20_verify/dvp_guard/decode.py a54d78563412ffc48e3000c58e0000b0232e000098c2354d
```

应解出帧号 0x12345678，期望位置 x=0、y=236，左眼 1279 字节、奇数短行，右眼 1280 字节，待发槽发生过溢出。

## 验证范围

相机、原有配对器、边界管理和串口是实际 RTL。测试台提供准入、配对票据、核心完成和错误信号。局部顶层展开使用 `-i -tnull` 跳过未包含的 IP 和深度计算子模块，所有执行波形的测试均未用 `-i`。未运行全量深度算法、约束检查、PDS、上板或实拍，数字仿真不能证实板上断点的物理原因。接线、寄存级与字段定义见 `hardware/pds_board_vga64/contest_v20/dvp_guard/README.md`。

## 怎样校对撤销记录与板端丢帧计数

第 386 次新增 `SerialStream`，只接收调用方提供的字节块。按串口接收顺序输入，勿先按帧号排序。若用了扩展增益版，构造时传入工作站选定的 C1 解码函数。默认每类最多保留 32,768 个唯一编号，长测需分段并保留段界未配对数。

```python
from verification.v20_verify.dvp_guard.serial_stream import SerialStream

s = SerialStream()
for block in blocks:
    s.push(block)
totals = s.finish()
for event in s.events():
    print(event)
```

- 先看 `bad_crc`、`partial_bytes`、`uncertain_edges` 与 `overrun_seen`。一旦记录溢出，C2 条数不能代表实际撤销总数。
- `matched_c2` 数的是与 A539 计数变化吻合的事件。`matched_lost` 数的是对应被丢弃的帧。新票打断可以同时丢掉当前帧和下一帧，若计数延后一拍，另计入 `delayed_new_pair`。
- A539 本身没有 CRC。断字节、计数复位、同号内容冲突、已提交与撤销冲突均不能用作确定归因。该入口不校验面板请求票据。
- 在仓库根运行 `python -B verification/v20_verify/dvp_guard/test_serial_stream.py`，10 个合成用例覆盖逐边界拆包、逐字节错误、回绕、重复、提交冲突、迟到事件、复位及容量。当前在线镜像没有 C2，实测归因仍待新固件。
