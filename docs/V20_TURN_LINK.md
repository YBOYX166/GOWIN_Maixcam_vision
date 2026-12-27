# V20 · 720p 实时收帧和三次静置建模

[传输格式](V20_HD_STREAM.md) · [几何选型](V20_OPTICAL_COMPARISON.md) · [实机标定要求](V20_HD_CALIBRATION.md)

## 首次完整联调

以下是 Windows 本机 UDP 发送到 CPU 生成图像纹理的墙钟结果。**未接传感器、实体千兆网、浏览器或副屏。** 双目输入由虚拟相机生成，视差和可信度由 [D96 硬件核仿真](../verification/v20_verify/optical_core/optical.cpp)产生。使用同一块印刷箱体 1 m、15° / 40° / 65° 三个姿态，每个姿态分别生成两批不同噪声的八对双目。第一批进精测，第二批用于其后 LIVE 的独立确认。另有一幅空场。共 49 种纹理，为压测循环传输，2,500 个序号不能算成 2,500 次独立曝光。

|项目|实测|含义|
|---|---:|---|
|供给|24 ms/帧，60.000 s|约 41.667 FPS，理想核心周期，略高于 RGB565 传感器快档模拟时钟|
|LIVE 从首帧到末帧|1～2,500，全部连续|每帧接 1,800 包，合计 4,500,000 包|
|STILL 逐曝光匹配|24/24，共 120,960 包|每姿态 8 帧，3 组全部与先前实时曝光对应|
|整帧纹理交付|41.662 FPS|计实际发送起点至发送和最后出图两者中较晚者|
|最少滑动窗口交付量|1 秒 39、5 秒 203、10 秒 412|平均超过 40，严格每秒不低于 40 的目标**未通过**|
|两次纹理间隔|中位 23.979、P95 27.154、P99 30.572、最大 76.467 ms|可见短停顿风险。源进程最坏超期 107.61 ms|
|接收器帧封口到纹理|中位 8.45、P95 11.01、P99 13.44、最大 61.67 ms|不含之前的曝光、传输或随后的屏幕扫描|
|失效|三次不再相容，错误保持 0|姿态已变或已移走时，旧模型不能作为当前测量|

原始 `still.missing=1634` 是两段各 817 个**没有被挑去静置回放**的 LIVE 序号。STILL 只发 11～18、836～843、1661～1668 三组，后两组起点减前一组终点再减一恰好各为 817。故须分别看 LIVE 连续性、请求范围、STILL 匹配和完整组。若计划中的静置数据缺失，仍应报错。

## 为什么不能把建模次数当作视频帧率

|八帧区间|首次复核的 LIVE|求解用时|本次长、宽、高 mm|
|---|---:|---:|---|
|11～18|325|2.295 s|314.961 × 136.575 × 166.058|
|836～843|1195|3.385 s|314.867 × 137.086 × 165.987|
|1661～1668|2055|4.130 s|314.672 × 137.204 × 166.021|

- 每周期只给 STILL 192 包。8 × 5,040 / 192 = 210 个周期，单是把这一组数据送完约需 5.04 秒。首组从第 11 帧到第 325 帧约 7.54 秒，发送和建模都占时间。这个模式适合静置精测，不能显示为实时三维模型每秒更新 41 次。
- 三次独立确认后的联合比例 **314.898 × 137.024 × 166.021 mm**。第 2057 帧累计收到最后一组所需的三次实时确认。该报告只记录重复性，仍保留三次独立测量。光心距离、告警、点云不能继承。当前图像一旦不能支持旧模型，取消相容标记。
- 另把真实 RTL 发包仿真的 432,720 个 GMII 记录送入同一个解析器。完整 LIVE 218 帧，另有 8 帧回放，序号 10～17 成功匹配。文件输入人为安排 12 μs 时间戳间隔，不能换算成实体网口 FPS。

## 代码和复查

[link.py](../software/host_pc/geometry_v11/v20/link.py) 并行组装 LIVE 和 STILL，以帧号、时戳、标定、会话和紧凑内容 CRC 对照。保留 384 个历史标识，不能跨断流。求解由一个后台工作线程完成。相机和传输配方由调用者确认。本工具只能在实验环境使用测试配置，不能授予物理计量资格。

[turns.py](../software/host_pc/geometry_v11/v20/turns.py) 以开始请求时的 LIVE 为界，拒收基于之前曝光的晚到结果。严格要求三次独立静置，每组在当前姿态再获连续 3 个 LIVE 支持。[joint_turns.py](../software/host_pc/geometry_v11/v20/joint_turns.py) 要求每个额外候选都通过相同的三次确认。所有角度共用一个三分钟会话，丢失时间连续性、切标定或切换传感器即失效。

本机发送器用 Windows [UDP_SEND_MSG_SIZE](https://learn.microsoft.com/windows/win32/api/ws2tcpip/nf-ws2tcpip-wsasetudpsendmessagesize) 批量提交，常量参考 [Windows SDK](https://raw.githubusercontent.com/microsoft/win32metadata/main/generation/WinSDK/RecompiledIdlHeaders/shared/ws2ipdef.h)。接收端按独立包处理。使用 [loopback.py](../verification/v20_verify/loopback.py) 单独压测，或 [turn_link.py](../verification/v20_verify/turn_link.py) 做转面实验。以下命令在 Windows 仓库根执行。先按[实验命令](V20_OPTICAL_COMPARISON.md)构建两套输入，`leftset` 含序号 0～2 和 12。已有复核批次时不重复执行 `follow.py`。GMII 文件来自 [RTL 流测试](V20_HD_STREAM.md)。

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B verification/v20_verify/test_turns.py
python -B verification/v20_verify/test_joint.py
python -B verification/v20_verify/rtl_replay.py
python -B verification/v20_verify/optical_core/follow.py extra_a leftset 0 1 2
python -B verification/v20_verify/turn_link.py leftset extra_a --empty leftset --solver joint --frames 2500
```

本机回执路径相对于 `.sim_out/v20`。额外三组封签为 `optical/moving_a/complete.json`，SHA-256 `d66c8bd12068d2a2ed04926f7fe41b709a7857371b661a043f7ed31a87e78c3d`。联调为 `link_20261227_162748_845348.json`，SHA-256 `855e0049b6dc46076e66eaff01f673aac567c28db7c15bc0536183e6b2a2606b`。不同运行的时钟和输出摘要会变化。
