# 720p 联合建模如何复核 OHX1 的 8+3 帧

[OHX1 数据设计](V20_COMPACT.md) · [传输实现](V20_EXPRESS.md) · [双侧面证据](V20_UPRIGHT.md) · [接入代码](../software/host_pc/geometry_v11/v20/trackproof/) · [独立测试](../verification/v20_verify/trackproof/)

## 这一步解决什么

转动一只纸箱，在三个角度各抓一组静止数据。每个角度在 OHX1 历史帧还原后立即做一次独立建模，第三组到齐后复用已算好的三份结果。这样第三次回放结束后只剩第三组建模和联合解算。结果描述的是三个历史时刻。当前镜头里有没有箱子、是否还能显示上一次测量，仍由正在接收的 LIVE 独立判断。

[入站检查](../software/host_pc/geometry_v11/v20/trackproof/contract.py)接受原生 1280×720、D96、Q6、MODE2，绑定 `ExpressDuplex` 的本机诊断会话。不能接无标定 RAW、实板 IP 或 VGA 放大图。没有修改原有的全原图 `turnset.bind`、接收器、几何算法和实板工作站。

| 顺序 | 确实收到什么 | 实际用在哪一步 |
|---|---|---|
| 1 至 8 | OSH4 LIVE 每像素 20 位。额外保留完整曝光编号、时刻、行周期、会话、CRC 等，每帧一条 `tp.mark` | 与稍后到达的 OHX1 和本次控制回执逐帧核对。收包线程不做整图拷贝或几何计算 |
| 同一组 1 至 8 | 原始左右灰度和另外五个置信位由 OHX1 提供。原始格网恢复校正左右图，保留原始 Q6、完整置信和无效码 | 完整 7 字节像素参与原 `hd_evidence.validate`、静止与地面检查、两面模型及跨角度印刷对应 |
| 紧接的 9 至 11 | OSH4 LIVE 的真实 Q6、置信掩码 `0x92`、4 位显示亮度及传输证据 | 每帧的几何入口只暴露 `disp_q` 与 `conf`。不外推图像、补置信位或将 LIVE 送进原图审核 |

LIVE 保留置信位 7、4、1。OHX1 补足 6、5、3、2、0。线上 Q6 哨兵 6144 在解码内存中为 65535，零视差仍为零。后续三帧只能核验视差与置信，不能证明这三次的相机原图相互独立。对此额外检查 11 个 LIVE CRC 互异，以及三角度内不重用同一 LIVE。两个按位相同的真实静止 LIVE 也会被保守拒绝。报告必须注明这一限制。

## 接入约定

丢包、乱序、重复或跨会话先由原接收器和 `History` 处理。以下代码仅演示接入位置，不可绕过它们构造 `Frame`。每个角度的第 1 张指本次命令栅栏之后的第一张画面，不能从解算完成时再倒推。记录中 `native_crc` 来自发送端完整像素，`live_crc` 来自发送端 LIVE 紧凑字节，两者均为帧载荷 CRC32，均不含数据包头或末尾的分包 CRC。

```python
from copy import deepcopy
from geometry_v11.v20 import trackproof as tp

book = tp.Book(profile, cam, grid_sha=grid_digest, source=receipt_digest,
               detector="extent")
# 每次收到首 8 个 LIVE 之一时追加 tp.mark(frame)，再保留紧邻 3 个 LIVE。
# 本角度第 8 张历史帧释放并取到 released_s 后，向同一个串行 worker 递交。
seed = book.add(tuple(burst), tuple(witness), tuple(tail),
                record=deepcopy(dec.records[-1]),
                native_crc=source_full_crc_8, live_crc=source_live_crc_11)
# 完成三次 add，且有同一实物、同一支撑面的独立声明后才可联合。
result = book.solve("extent", confirmed=True, same_support=True)
```

- `grid_sha` 是送入 FPGA 的 Q4 绝对格点 LUT 原始 29,808 字节的 SHA-256。不能使用带控制头的 `packets.bin` 散列。`source` 是本轮公开光学回执的 SHA-256。两者必须是各自已验证的 64 位小写十六进制串。相机为校正后双目参数，包含实际焦距、左右主点差和基线。
- 两条摘要来自调用方。在发送端及接收端使用同一份已核查输入，才能声明来自该光学实验。单凭主机声明无法证明来源。每个角度均建议提供独立的两列 CRC，严格为 8 个及 11 个 Python 整数，按曝光顺序排列。未提供时证据只保留收到的 CRC，`source_crc_verified=False`。禁止一组有、另一组省略。
- 跨进程传递若破坏只读标志，接收进程可对 `burst` 和 `tail` 中每张使用 `tp.reopen(f)` 恢复不可写字节存储。未改变像素或时间戳。不要对调用线程同时交付的数组进行原地复用或修改。
- 断流、切换相机或标定、过期、控制失败、取消时调用 `book.cut(reason)`，重入建立新 `Book`。旧工作即便稍后完成也不能重新发布。调用方还要通过会话代号或对象身份丢弃已经进入 UI 队列的旧回复，按原来 LIVE 的新鲜度与连续性清空当前结果。不能把 180 秒系列窗口当成可展示 TTL。

## 哪些输出能用

| 构造选项 | 求解选项 | 约束 |
|---|---|---|
| 默认 `detector="upright"` | `solve("upright", confirmed=True, fixed=True)` | 相机固定、箱子不换、中心不移动 |
| 默认 `detector="upright"` | `solve("translation", confirmed=True, same_support=True)` | 相机固定、同一箱子、同一支撑面，允许转动时平移 |
| `detector="extent"` | `solve("extent", confirmed=True, same_support=True)` | 只改变独立姿态中可见轮廓的选取，仍走 `translation.joint` |

1. 每次 `add` 返回 `model` 和具体的 `reason`。有效数据但未检测到实物时，保留本次失败记录，不能用较早成功结果替代。传输、证据或先后顺序出错将终止整组。调用方只能开新一轮，不能补拼旧图。
2. `solve` 复用各角独立几何，按方法缓存。重复请求不会重算，仍需显式声明同一实物和相应机位条件。联合保留视角差、竖直方向、支撑面、可见性、双目投影、印刷对应、双侧壁 Q6 和外侧自由空间检查。平移路线的三个中心可以不同，中心距按各自 `views[i]["rig_range_mm"]` 计，不能复制第一姿态距离。没有引入外部距离或尺寸作为几何约束。
3. `accepted` 只对应原离线几何接受。`legacy_ok` 同时检查三个独立姿态和三个联合输出各自的三次传统复核。`continuity.additional_veto` 保留独立同箱检查的否决。只有 `eligible` 同时通过以上条件，才可供诊断展示。几何通过但传统顶面检查冲突、同箱证据不足时，UI 应显示 `eligibility_reason`，不发布合并尺寸。
4. 每份结果固定 `current=False`、`identity_verified=False`、`metric_authorized=False`、`accuracy_verified=False`。不得替代正式实拍验收，不能把单目灰度、检测帧、回放次数或几何解算数算成新曝光。
5. `admission_ms` 是历史数据释放后、工作线程内复核开销，`fit_ms` 是独立几何，`solve_ms` 是联合和复核。都不含采集等待、主机派发与浏览器显示。每个 `seed["evidence"]` 保留序号、27 MHz 时戳、行差及周期、提交周期、会话、原始和回放 CRC、控制回执摘要、项目绑定和校验状态。联合摘要按三个停靠位置依次绑定。CRC 只检查传输完整性。

## 本轮可复现检查

从仓库根目录执行，第二项依赖既有已核验的接收器 DLL。两项均不绑定端口，不占用板子或相机，不读取实拍、封存盲测或评分数据。

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:OPENCV_FOR_THREADS_NUM = "1"
python -B -X utf8 verification/v20_verify/trackproof/test_trackproof.py
python -B -X utf8 verification/v20_verify/trackproof/express_smoke.py
```

- [单元测试](../verification/v20_verify/trackproof/test_trackproof.py) 10/10 通过。覆盖错误配置、拼帧、错序、时钟回绕、陈旧、CRC 错误、完整性篡改、跨角重复、空场、取消、解算缓存及方法隔离。用独立射线与长方体相交构造两个可见壁面，三次 Q6 验证都通过，逐个破坏任意一帧的置信或视差均拒绝。该单测只核验读数规则，缓存测试替身不参与任何精度计分。
- [独立内存回放](../verification/v20_verify/trackproof/express_smoke.py)生成暗空场。对每个 OHX1 槽位逆序并删除首条数据包，接收器共恢复 8 包，Join 为 8 路匹配、1 组完整，8 张原生像素的 SHA-256 均与发送端一致。独立核对 8 个完整帧 CRC 和 11 个 LIVE CRC。两条检测路线均返回 `no_support`。为缩短测试加快了内存投递，不能由此推导帧率、距离误差或实物识别率。
- [检查回执](../verification/v20_verify/trackproof/receipt.json)只列本次执行范围及桥接包版本。该接收检查不代表已经制作或测试 OHX1 实板固件。
