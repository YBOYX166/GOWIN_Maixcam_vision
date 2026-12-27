# 让历史帧校验少占用实时收包线程

## 结论

建议在浏览器链路上单独对照 `CompiledDuplex`。六张合成 STILL 的对照中，每帧最后一批包的解码时间中位数由 5.649 降至 3.570 ms。整帧计算时间增加约 0.916 ms，分散在约 630 ms 的历史传送期内。保留现有 `BatchedDuplex` 作为对照和回退。当前仅验证小样本解码，不能据此宣称网页或板上已稳定 40 FPS。

[上一轮实测](V20_CADENCE.md)的唯一 40 帧超时区间超过门槛 0.367 ms。第 228 张 LIVE 封口与第 18 张 STILL 的末包只相差 0.834 ms。STILL 先到，重建及校验花了 7.602 ms，关联与提交又花了 3.767 ms。此次只缩短前一段。没有将 LIVE 移到更早收到的历史数据前面，也没有改变原来的计时点。

## 同顺序、同校验的分块方法

每个历史 UDP 包带 1,280 字节，每个像素 7 字节，正好 **7 包等于一行**。接收器继续调用原来的逐包校验和双流分派。每批结束后，若看到不少于 8 个新完整行，就先计算这些像素的合法性、无效数、可信掩码和排除数。

1. [分块实现](../software/host_pc/geometry_v11/v20/interleave/staged.py)只读当前同一组、已通过包校验的连续字节。提前计算的掩码是临时结果。此时不发布图像、计量结果或通过状态。
2. 缺号但后续包已经到达，整帧回退到原完整扫描。合法乱序可以补齐，缺口超时、序号跨越、冲突重发和错误 CRC 继续失败。完全相同的重复包不会重复计数。
3. 原 `wire.Decoder._finish` 仍对重建的完整载荷做 CRC 校验。校验成功后才允许完成行尾检查，非法码、无效计数或排除计数任一不符都拒绝。`0` 和 `65535` 是无效码，其余大于等于 6144 的码非法。`trusted` 仍要求视差码处于 1～6143，且 `(conf & 0x12) == 2`。
4. 发布原始 7 字节像素布局和不可写视差、置信度、亮度与可信掩码。原 `Join.accept` 继续按设备曝光号、时间戳、眼别与配置等匹配历史记录，重新压成 LIVE 并核对 CRC。原有八帧连续性、当前帧复核、联合判定和失效逻辑不变。

[原生版本](../software/host_pc/geometry_v11/v20/interleave/fold.cpp)每次读取 8 个像素共 56 字节。四次 16 字节读取分别从偏移 0、14、28、40 开始，最后一个字节正好落在索引 55。行块以 1,280 像素为单位，无越界尾读。高位为 1 的 16 位值除 65535 外都判非法。没有修改 LIVE 编解码、CPU 纹理、传感器节拍或显示刷新。

## 供接收器接入

```python
from geometry_v11.v20.interleave import CompiledDuplex, build_accel

row_sha256 = build_accel()           # 计时前显式构建与校验
dec = CompiledDuplex(binding)        # 只替换原来创建 BatchedDuplex 的位置
# 收包、dec.batch、dec.expire、station.accept、绘制和清除均沿用原实现
row_stats = dec.staged               # 结束时读取，再写入试验报告
```

继续使用 `ingress.library()`、原来的 `fast.Buffer` 和同一套 `IsolatedStation`。`build_accel()` 会检查已有 LIVE 库要求的 SSSE3、编译本地扩展并返回 DLL 的 SHA-256。建议将 `software/host_pc/geometry_v11/v20/interleave/` 的 Python 和 C++ 文件纳入对照的源码摘要。接收实例之间不得共享解码器。

统计字段 `staged` 和 `native` 分别表示分块完成和回退原扫描的帧数。`rows_before_tail`、`rows_at_tail` 分别累计提前完成和最后才完成的行数。正常直通每帧合计 720 行。`fallback_gap` 表示发现前缀空洞的次数。接收过程中断时，`chunks` 可能包含后来被整帧拒绝的临时块，不得当作有效帧。

## 离线验证

```powershell
python -B -X utf8 verification/v20_verify/interleave/test_staged.py -v
python -B -X utf8 verification/v20_verify/interleave/tail_cost.py
```

[差分测试](../verification/v20_verify/interleave/test_staged.py)通过 19 项。两条路径都覆盖同批两种末包顺序、整帧关联不符、空洞补齐、超时、跨帧、相同与冲突重发、整帧和逐包 CRC、非法值与计数不符。原生分支另测每条 SIMD 通道的全部 16 位输入范围，并单独在末行末组每个通道放入非法高位值。核对每张输出的所有字段、像素字节、原始时间、帧序、不可写标志和接收器状态。

[成本短测](../verification/v20_verify/interleave/tail_cost.py)采用相同六张合成图、相同每批 14 个历史包、轮流调整执行顺序。表内是各帧对应阶段耗时的中位数，单位均为毫秒。仅计入 `decoder.batch`，不包含网络、造包、计量、线程调度控制或渲染。

| 解码器 | 最后一批 | 其余批中最慢一批 | 整帧累计 |
|---|---:|---:|---:|
| 原 BatchedDuplex | 5.6486 | 1.1403 | 13.4493 |
| NumPy StagedDuplex | 3.7578 | 1.1928 | 24.6424 |
| SSSE3 CompiledDuplex | 3.5700 | 1.2165 | 14.3655 |

NumPy 路径便于阅读逻辑，但总开销增加约 83%，不宜直接替换主接收器。原生版本末批减少约 37%，整帧合计增加约 7%。若浏览器侧丢失曝光、跨组沿用旧模型或最坏窗口没有改善，应保留原接收器。六张短测不能保证下一次 Windows 调度下的实际收益。

本次原生源摘要为 `14d817af8ee98b331dbeba03e73503b7d2da5fc8c7bcd0006a5dd085436cbf36`，本机 DLL 摘要为 `1a017cee77756d7efa6f9d6eaf4153500ae123df2f4adfa7dcef9a7b97a1a7d9`。编译器变化应重新核对本地二进制。旧的 `verification/v20_verify/cadence/bench.py` 摘要仍为 `8c5d624840568c0eeaf69c8940072a9a58f854279ffd7af60a15c70070317222`。
