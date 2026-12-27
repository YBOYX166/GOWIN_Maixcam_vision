# V20 | 连续转箱的光学证据

## 要解决的问题

三次停稳时分别量出相似的长宽高，仍可能把不同物品合并。这里新增一项只有否决权的检查。它追踪可见的印刷纹理，用独立的双目视差核对每一步运动，再检查三个停稳段能否由同一件刚体在固定机位下绕近似共同竖轴转动来解释。

**验收范围**为 1280×720 解析合成场景、4 位左亮度、Q6 和 LIVE 置信位。17 个独立场景共 2,278 帧，7 个连续转动场景都保留，10 个反例都拒绝。另有 27 个输入与接口拒绝检查，计数器跨零检查通过。Q6 来自解析针孔投影加扰动。没有访问任何真实拍摄、封存集、其他光学序列、硬件或网络。数据仅验证追踪逻辑。

**结论限度**为“这段可见运动与同一印刷物持续在场相容”。外观、位置和运动完全不可区分的替身无法从这些像素证明身份。操作者负责确认同一对象、同一固定机位和支撑面。原有双目观测、三个 8+3 数据组、原生全分辨率 CRC、标定、尺度和当前帧有效性仍由原始测量通道负责。该模块不输出实物尺寸，不改变物理量放行条件。

## 接入

从 [Track](../software/host_pc/geometry_v11/v20/turn_witness/__init__.py) 导入。传入与当前 LIVE 绑定的校正相机参数，包含 width、height、fx、fy、cx、cy、d_cx 和 baseline_mm。只支持已校正 1280×720。按顺序送入**每一张**通过协议验证的 LIVE 帧。前后的空场可以包含在流内。

```python
from geometry_v11.v20.turn_witness import Track

track = Track(calibrated_camera)

def on_verified_live(frame):
    state = track.observe(frame)
    if state["terminal"]:
        cancel_pending_measurements(state["reason"])
    return state

def on_three_stops(verified_live_intervals):
    # Three pairs of inclusive U32 sequence IDs, 11 exposures per pair.
    proof = track.report(verified_live_intervals)
    if proof["additional_veto"]:
        return "reject", proof
    return "continue_other_checks", proof

def on_discontinuity(reason):
    track.cut(reason)
```

- 生产输入为同一个 `wire.Profile` 和 segment 下已经过 [wire](../software/host_pc/geometry_v11/v20/wire.py) 或等价解码器校验的只读 `wire.Frame`。必须由上游验证会话、包和整帧 CRC、统计计数，以及标定与相机绑定。此处只接受 LIVE，不自行发包或恢复历史，不把 STILL 帧二次喂入。
- 纯像素测试可以调用 `track.feed(seq, preview, q, conf)`。preview 为 uint8 且取 0、17、…、255。若每个字节为 0 至 15 的一个亮度值，显式传 `low4=True`。q 为小端 uint16，范围 0 至 6143 或 65535 无效哨兵。conf 为 uint8，允许位掩码 0x92。测试和协议两种入口不能混用。
- 序号逐帧加一，支持 uint32 回绕。在线 27 MHz 时戳每帧前进 600000 至 710526 周期，支持 uint64 回绕。包首末、相邻收齐时刻的间隔限制均为 120 ms，不能向后错序。序号断裂、帧内容 CRC 重复、来源切换、无效时间或错误光栅均终止本次跟踪。上游遇断流或数据超时必须调用 `cut`，重新进入需新建 Track。模块本身没有看门狗线程。
- 每次停稳用闭区间 `(first, last)` 指定 11 张连续曝光，前 8 张对应同帧原生还原，后 3 张是紧邻 LIVE。也可传 3 个区间末尾帧号，内部自动回溯每段 10 帧。所有区间必须有序且互不重叠。帧尚未到、区间已过期、停稳内部运动或任意中间帧缺证都会拒绝。
- 一个顺序工作线程消费 LIVE。报告可在另一个求解线程计算。只在复制索引、最终复核时持有报告锁。三段间保留最近 2048 张的稀疏观察，约 49 秒，另存参考及前帧的半分辨率亮度，不保存原始帧序列。使用单线程 OpenCV 和 BLAS。队列溢出时中止该段，禁止丢掉中间帧后继续判“连续”。

### 返回值

| 字段 | 用途 |
| --- | --- |
| visible、stable、stable_count | 当前有足够前景、逐帧转移满足静止检测、连续静止转移数。首次建立轨迹时没有上帧。自动触发仍由独立的停稳检测负责。 |
| linked、stereo_links、median_motion_px | 光流链接数、连续两帧深度一致的链接数、全分辨率中位位移。 |
| support_tracks | 可复核的平面纹理轨迹数。为零时可能缺少足够背景纹理，仍须人工保持支架固定。 |
| compatible、additional_veto、reason | 历史光学检查结论、附加否决及原因。通过时为 consistent_visible_motion_only。 |
| stops | 每段首末帧号、11 个 payload_crc32、双目锚点数和末帧 region_xyxy。范围为左校正图的 8 像素网格，右下界不含，仅供与投影交叉核对。 |
| bridges | 每次转动的估计偏航变化、局部线性化不确定度、刚性内点数、独特印刷块数、逐帧直接双目支持最少数及单步最大转角。 |
| common_tracks、common_print、distinct_across_three | 三段共有轨迹、两次均匹配印刷块、两次均匹配且至少一次能区分近似图案的共同轨迹。 |
| textured_floor_frames | 请求区间内能得到至少 12 条一致支撑面纹理观察的帧数。背景弱纹理时为零。 |
| trace_sha256 | 从第一段首帧到第三段末帧，包含中间转动和静止的完整索引摘要。 |
| chain_still_observed | 出报告时当前轨迹是否仍与所查历史在同一条可见链上。物体离场后仍可读取历史，此字段会为假。终端性中断会清空索引。 |

所有回执都带有 `diagnostic_only=True`、`requires_external_witness=True`、`identity_verified=False`、`metric_authorized=False`、`accuracy_verified=False` 和 `current=False`。不得用历史报告作为当前读数。即便观察连续，仍需把每段 LIVE 载荷 CRC 与实际选用的 8+3 帧核对，检查对应前景和当前几何投影是否属于同一目标。

摘要前缀为 ASCII 的 `turn_witness.v1`、零字节、`wire` 或 `offline`、零字节。随后按采集顺序为每张输入追加大端 uint32 序号和大端 uint32 数据 CRC。wire 使用已验 LIVE 载荷 CRC，offline 的 CRC 按展开左亮度、小端 Q6、掩码置信顺序串行计算。两者不可比较。CRC 仅用于完整性和保守去重，无法认证采集方。

## 几何依据

1. [scene.py](../software/host_pc/geometry_v11/v20/turn_witness/scene.py) 在 8 像素间隔的原生点上用鲁棒拟合建立支撑平面。有效视差为 `d = Q6 / 64 − d_cx`，要求为正、原生可信且双眼可容纳 11×11 窗口。在三维平面上，d 对像素坐标是仿射函数，由该函数及内参恢复支撑面法向。前景要越过支撑面不确定带和地面有效最远范围，剔除远墙、孤立误匹配和多个相近主体。粗掩码只供筛选。
2. [flow.py](../software/host_pc/geometry_v11/v20/turn_witness/flow.py) 在半分辨率亮度上最多保持 112 个前景角点，进行前后向 LK、局部亮度和相关性复核。运动门限在静置去抖前计算。静止帧仍逐帧验光流和原生 Q6，坐标停止积分以防抖动累积。深度来自邻域 3×3 个原生样本中的有效中位观测，至少 3 点，缺失保留为空。新出现的角点有新编号，不能补接消失的旧轨迹。每步至少 12 条分布充分的同帧双目链接。另对支撑面有纹理区域做固定机位位移否决。
3. [rigidity.py](../software/host_pc/geometry_v11/v20/turn_witness/rigidity.py) 在每个停稳段只保留贯穿全部 11 张图、超过半数有深度的轨迹。相邻两段的共有点先估计绕竖直方向的旋转和地面内平移，再最小化像素与视差的鲁棒重投影误差。以 1.5 像素观察误差和 0.35 像素视差误差作固定归一化，消去各源点深度误差这一干扰项。每次至少 12 个且至少 70% 刚性内点，转角绝对值 15° 至不足 90°，转角线性化不确定度小于 3°。它只用于拒绝病态几何，不能解读为校准过的真值误差界。
4. 用相邻刚性内点的几何变化估计投影局部伸缩，在两个停稳姿态的左图纹理块内取共同范围。亮度输入仅来自左图，双目几何输入来自可信 Q6。每个候选只比较已随时间追踪的原点和终点，不用亮度重新搜索近似角点。每次转动至少 6 个分布充分的独特匹配，相关度大于 0.55 并比双向最强竞争图案高 0.035。两个转动合起来至少 6 条共有刚性轨迹，其中至少 3 条两段都有印刷匹配且能区分近似图案。
5. 固定由两端估出的转动中心，对中途**每张**图求单独转角并检查几何残差。逐帧要求至少 65% 的内点和 6 个直接双目支持，转动至少经历三次实际运动，不能跳变达到 12°。最后检查两个转动中心的一致性，拒绝多次停在相同朝向。单纯移动箱子和明显改变底面旋转中心，均不适用这个固定转轴检查。

## 可复核试验

执行入口为 [check.py](../verification/v20_verify/turn_witness/check.py)，光学夹具为 [laboratory.py](../verification/v20_verify/turn_witness/laboratory.py)。只读本地 Python 软件和该目录。通过解析投影生成相机、支撑面、远墙和随机印刷盒，逐张独立加入量化和置信噪声。求解器只接收相机、序号和实际生成的像素。模拟的姿态和尺寸没有作为求解输入。

```powershell
Set-Location D:\FPGA
python -B -X utf8 verification/v20_verify/turn_witness/check.py --group contract
python -B -X utf8 verification/v20_verify/turn_witness/check.py --group all
```

日常复核默认不覆盖回执。显式追加 `--record` 且组为 all 时才更新 [receipt.json](../verification/v20_verify/turn_witness/receipt.json)。回执记录代码 SHA-256、每个场景的通过与失败、轨迹、耗时和工作集。测试环境为 Python 3.12.7、NumPy 2.0.2、OpenCV 4.10.0，OpenCV 与 BLAS 单线程。

| 试验 | 观察 | 结论 |
| --- | --- | --- |
| 4 组独立打印图案，每组 86 帧 | 三姿态共有 79 至 110 条轨迹，具区分性的 26 至 33 条 | 4 组全部保留。其中 1 组以真实 OSH4 位序封装、调用 wire.unpack，再核对全部 CRC 索引，不包含 UDP 传输。 |
| 2 组叠加 4×4 相关深度异常 | 在原噪声上另加 0.2 像素标准差、22% 低置信区与 2% 随机错码，共有轨迹 75 和 64 条 | 两组保留。 |
| 1 组长时转动，共 578 帧 | 静置段每段 176 帧，全程可见，103 条共有轨迹，33 条具区分性 | 保留三段。 |
| 1 组不转动，共 410 帧 | 410 帧可见，409 次连续静止转移 | 拒绝把静态图当三次转动。 |
| 换印刷物、消失、遮挡、无印刷、单步深度错位 | 光流损失、缺前景、角点不足或深度不一致 | 5 组全部拒绝。 |
| 转动中途拉伸后恢复、整体平移 | 端点看似完整，中途残差或两转轴冲突 | 两组均拒绝。 |
| 两次模拟带纹理支撑面的整体画面偏移 | 独立支撑面跟踪触发 camera_moved | 两组均拒绝。 |

首次检查有一次整体画面平移误通过，见 [初版回执](../verification/v20_verify/turn_witness/receipt_camera_gap.json)。等强的地面格点经强度排序后，前 48 点落在只有 50 行高的窄带，导致机位检查缺席。修订只改变取点分布，先按 8×6 网格分散选点、再用高响应点补齐 48 个位置。原例与新增独立例均被拒绝。保留初版结果以便复查，不把修复样本计作盲测。

**负载边界**。单个 OSH4 载荷解包后的 86 帧测试中，observe 耗时 P50 为 8.35 ms、P95 为 9.81 ms、P99 为 11.42 ms。578 帧长段的单帧 feed P95 为 10.58 ms，末次报告用 118.63 ms。所有场景进程峰值工作集 115 MiB。深度压力例单帧曾到 24.05 ms，略超过 41.62 Hz 的一个帧期。保留有限排队和独立求解线程，避免在收包、显示线程内执行此项。上述时间不含造帧、解码、网页、上位机主求解和真实板端，不能据此承诺联运帧率。

**适用边界**。7 个正例的转角绝对误差最大 1.575°，仅限本组解析场景。浅纹理、严重遮挡、过快转动、临时换手、同款替身、背景随动、非常远小目标、光照大变或遮住全部原有印刷面的转动都可能使证据不足或不可区分。完全无纹理的支撑面无法靠背景角点检查平移。真实设备的量化、空间相关误匹配和遮挡边缘还需独立验证。该工具不替代光学曝光、板端深度或实物测量实验。

## 720p 全帧校验改造后，同一段转箱的对照

[新版逐帧入口](../software/host_pc/geometry_v11/v20/turn_witness/__init__.py)用一张 1280 × 720 的 8 位临时图顺序检查三个平面。灰度必须为 17 的倍数，状态位不得超出 LIVE 掩码，视差 6144 至 65534 含端点均拒绝。0 和 65535 仍允许在协议里出现，几何有效性另查。结果不依赖另一线程的预检，不改传入图像或另存临时图。

[同帧对照](../verification/v20_verify/requested/verify_raster.py)逐帧交换新旧入口先后顺序。单线程解析运动场景，随机种子 811，86 帧 OSH4 解包后逐帧状态、最终轨迹、停留区间与裁决相同。工作集峰值 114.6 MiB。以下是本次同进程计时，上方旧回执保留原代码指纹。

| 完整的单帧 observe | 中位数 | P95 | P99 |
|---|---:|---:|---:|
| 旧 NumPy 校验 | 8.870 ms | 10.834 ms | 14.499 ms |
| 单临时图全帧校验 | 5.814 ms | 7.133 ms | 8.258 ms |

按 40 帧/秒的 25 ms 帧期换算，跟踪 P95 占用约从 43% 降至 29%。此处计工作线程耗时，未串加后台任务，也不推算整机帧率。场景使用解析 Q6，不能据此判断实拍准确率。29 个平面样例和既有 27 个负向契约通过，覆盖末像素、跨行步长、非法标志位、连续性及计数器回绕。

```powershell
python -B -X utf8 verification/v20_verify/requested/verify_raster.py --motion
python -B -X utf8 verification/v20_verify/turn_witness/check.py --group contract
```
