# OSR3 分片与 COM9 对照

在仓库根目录运行。合成单测只用 Python 标准库，不接设备。

~~~powershell
python -B -S verification/v20_verify/board_loss/test_board_loss.py -v
~~~

现场诊断限已选定的 OSR3/v5、E99、42 Hz 工作站。先退出其他接收程序，独占 COM9 与 UDP 52010，时长 1 至 120 秒。

~~~powershell
python -B verification/v20_verify/board_loss/watch_loss.py --seconds 15
~~~

沿用 v19 的 selection、panel_watch.Watch 和 bound_socket，前后核对选定凭证与最近下载记录。COM9 只发送状态查询。网口按本机配置核对来源、长度和 32 字节头，校验标定、尺寸、行偏、分片序号、终包位和协议版本。仅用终包头里的 CRC 字段比较重复头，无法验证载荷及其重复内容。复用的接收缓冲区退出时清零，程序只向标准输出打印一行汇总 JSON，不写文件，不输出地址或图像。

## 读数

- `frames` 只覆盖第一个有效 UDP 帧号与随后最远有效帧号之间的开区间。按 32 位回绕展开，迟到包不缩短区间。没有可用区间时给出 `insufficient_window`。字典中省略的计数为零。
- `shapes` 逐帧互斥。收到全部 1067 个不同序号为 `complete`，从 0 连续到中途且无终包为 `pure_prefix`，全无为 `missing_frame`，前部或中间有缺口按终包有无分成 `holes_with_tail` 与 `holes_without_tail`。身份冲突单列 `conflict`。乱序按序号还原，重复头只算一次。
- `missing_slots` 分首部、中间、末尾和整帧统计缺少的序号，含可能从未发送的部分。`partial_frames_by_gap` 按帧统计前三项，互有重叠。`prefix_lengths` 与 `board_prefix_lengths` 分别给出全部纯前缀和符合板内撤销特征的前缀长度分布，单位为包。
- `outcomes` 和 `outcomes_by_shape` 结合本帧与下一帧 A539 及 C1/D1。两端 A539 需健康，stale16 无变化，lost32 按模差计算。仅当纯前缀、双见证均缺、前后另有双见证且 lost32 增一时记作 `board_abort_pattern`。双见证齐且 lost32 不变的缺包记作 `host_path_suspect`，可能发生在发送末端、链路、网卡或本次 Python 采样端。相同条件下齐包记作 `complete`。
- 其余为 `unassigned`，见 `unassigned_reasons`。串口流重复、逆序、解码异常或收到无法识别帧号的本机短包会暂停整个区间的归因。A539 无校验码，所有分类只供排查，不能据此证明丢失原因、帧内容正确或端到端帧率。

## 为什么会多一个横坐标范围

`possible_common_cut_x` 只针对符合撤销特征的前缀。若假设中断发生在一个尚未公布的分片里，已收到 n 个包时，下一包可能的像素序号为 288n 至 288n+287，对 640 取余。末包只有 192 个像素，还可能已收齐但尚未提交。多个前缀的横坐标取交集，输出端点均包含。无样本或交集为空时返回空列表。该推算不排除已排队的包被抑制、采样端同时掉包等情况。

本机一次 15 秒实测，首尾之外 629 个曝光中有 569 个齐包且有双见证，60 个丢尾且板内 lost 增一，其他类别合计 0。60 个前缀的公共候选范围为 **576～607**。见[实板记录](../../../docs/V20_LIVE_BOARD.md)。

## 区分板内撤销、缺收和漏绘

```powershell
python -B -S verification/v20_verify/board_loss/test_align_telemetry.py
python -B -S verification/v20_verify/board_loss/align_telemetry.py chain_YYYYMMDD_HHMMSS_ffffff.json
```

第二行替换为本机 `.sim_out/v19` 下的真实短测文件名，不带路径。只读该记录中绑定的单视图数值报告，不启动串口、接收器或浏览器。

- `session_sequence` 反映整段串口跳号或重复。`uart_all` 只检查首末绘制曝光之间的 C1、D1 成对覆盖。即使已收帧都有见证，中间仍可能有连板端也没有提交的曝光。
- `rx_missing_certain` 与 `accepted_not_drawn_certain` 分开列举。若多种排列都兼容计数、最早最长缺口和绘制帧号，只给候选集合及数量。驱动丢弃计数只定位到两个采样时刻之间，不能指定是哪一帧。

在一次有两帧缺收的 Bank42 短测中，有一帧的 C1、D1 共同缺失且下一次 lost 增一。另一处两个连续未绘制的编号中只能确定一个缺收、一个漏绘。随后一次 2520 帧的完整收取中，未绘制的唯一一帧已经通过接收与分析。两次均只反映对应测量区间。
