# V19 运动中跟随轮廓，静止后重测三边

当前实现将运动姿态和尺寸计量分开。移动时可给屏幕一条经当帧检验的线框。停止后，只有新的稳定观测满足三边测量门槛，才显示长、宽、高、中心距和体积。目标移出画面、发生遮挡、深度与图像冲突、帧号或时钟异常时，当前帧撤下相应结果。

本页记录默认运动控制器的接口和离线对照。原有帧契约、测量模式、首建和静态门槛见 [V19 自动建模](V19_AUTOMATIC.md)。目前的转动、平移和故障注入使用独立解析曝光，尚缺同机位实物运动的端到端记录。不能从这里推断板端实测帧率或实物测量精度。

## 用两种传输格式回放同一段动作

[合成双目输入](../verification/v19_verify/exercise_chain.py)每帧独立生成灰度、Q6、支撑位和帧证书。[OSR3 打包器](../verification/v19_verify/osr3_fixture.py)与逐符号参考核对了 2 × 1,067 个报文，另测 10 个非法编码。放置、平移、停稳、遮挡、搬走、放回和单眼异常共 7 种状态，两版解码后的原字节、证书、三维点槽、帧校验和支撑方向逐项相同。

[运动回放](../verification/v19_verify/exercise_motion.py)用独立浏览器绘制 491 个输入，按约 42.02 Hz 的节拍投送。包括 10 帧连续平移、15 帧遮挡、12 帧单眼错误和 64 帧空场。各跑一次，生成过程在内存完成，绕过物理网卡、光学曝光和真实副屏。两次投送均通过节拍检查，但不是相同系统负载。不能把两列之差视为传输协议单独带来的改善。

|本次观测|OSR2|OSR3|
|---|---:|---:|
|不同绘制帧数|471|469|
|绘制平均帧率 / 最差十秒帧数|40.33 / 400|40.14 / 399|
|首次放置、平移停稳、重新放回到首次三边，ms|1313 / 203 / 820|1142 / 153 / 761|
|以上三段各扣去一秒后的有效三边绘制率|35.20 / 38.59 / 40.61|36.95 / 39.06 / 39.64|
|10 个平移输入中独立姿态绘制数|6|8|
|最长撤销时间，ms|94.02|80.02|
|错误场景误发完整三边 / 渲染错误|0 / 0|0 / 0|

两版在三段静止的检测窗口都超过 30 帧/秒，但首次放置都未达到一秒内成模。OSR3 的最差十秒差一帧达到 400，不能四舍五入宣称通过。移动轮廓未算入静止三边更新。两次测试都未检验毫米精度。

在能解析 Playwright 且已安装 Edge 的环境，从仓库根目录逐条执行，不要同时运行两个回放。

```powershell
python -s -B -X utf8 verification/v19_verify/osr3_fixture.py
python -s -B -X utf8 verification/v19_verify/exercise_motion.py --mode OSR2 --workers 1
python -s -B -X utf8 verification/v19_verify/exercise_motion.py --mode OSR3 --workers 1
```

本地两份 `generated_motion` 回执依次为 `20261226_212551_808293`、`20261226_212702_233396`，SHA-256 前 16 位为 `08fc1e77c4331e3c`、`da2be6a3eb82fcce`。

## 工作站接入

[正式工作站](../verification/v11_verify/contest_studio.py)的 `--trial19` 默认使用 `refine`。当 [Stream](../software/host_pc/geometry_v11/studio/stream.py) 收到正确的注册网格后，已调用 [track_session.Automatic](../software/host_pc/geometry_v11/v19/track_session.py)，同时启用前后半窗检验。选择 `seed` 或 `six` 时仍可用 [session.Automatic](../software/host_pc/geometry_v11/v19/session.py) 做对照。接收、帧证书、活动窗口和关闭方式保持一致。

运动链路已跑过 491 帧合成集成回放，相关结果属于软件集成检查。下文单参考、运动故障与按时投送实验分开统计，不能把这几组数据相加当作同一次物理拍摄。

```python
from geometry_v11.v19.track_session import Automatic

controller = Automatic(geom, registration_grid, refinement="refine",
                       uprights=True, compact=False, temporal_guard=True)
try:
    result = controller.update(ring, meta, data)
    diagnostics = controller.report()
finally:
    controller.close()
```

实际工作站在整段采集期间共用一个控制器，每次收到一帧完整新观测调用一次 `update`。上面的示例用于说明对象生命周期。配置变化、断流或采集来源改变时按原协议 `reset()`。持续采集中不重复构造控制器。原来的普通入口仍可以作为对照。

| 当帧结果 | 允许展示 | 禁止沿用 |
| --- | --- | --- |
| `state == "live"` 且当前帧号、CRC 与返回的 `frame`、`crc` 一致 | 以 `box` 绘制三维框、尺寸和体积，保留 `accuracy_verified` 的真实值 | 上一个位置的量值 |
| `state == "checking"` 且 `pose` 在当前帧有效 | 两眼投影、坐标轴或线框，文案建议“姿态跟随中 · 尺寸待稳定” | 尺寸、中心距离、体积或精度徽章 |
| 缺少有效结果、无新曝光或其他状态 | 显示当前相机和拒测原因 | 任一旧模型、量值、角点和位置 |

核对当前帧的示例。实际发给浏览器的键名以传输层映射为准，CRC 和帧号都应按原始 32 位值比较。浏览器应先清除旧叠加，再按当帧结果绘制。接收中断时要服从原超时撤销逻辑。

```python
def preview_for(frame, result):
    pose = result.get("pose")
    if result.get("state") != "checking" or not pose or "box" in result:
        return None
    if (pose.get("fresh") is not True or pose.get("metric_ready") is not False or
            pose.get("frame") != frame["frame_id"] or
            pose.get("measured_frame") != frame["frame_id"] or
            pose.get("crc") != frame["crc32"]):
        return None
    return pose
```

### 跟随结果字段

| 键 | 解释 |
| --- | --- |
| `frame`、`measured_frame`、`crc` | 本次独立新曝光的帧号和负载校验值。两个帧号应相等 |
| `initial`、`key_frame` | 初建 8 帧窗口的末帧和之后建立光学参考的帧，只作来源追溯 |
| `fresh`、`metric_ready` | 跟随结果固定为真、假。后者为假时只能跟随 |
| `left`、`right` | 两个校正画面的 8 个二维角点，按原立方体索引。不要直接套在原始畸变图上 |
| `xyz`、`corners` | 左相机坐标系中的中心和 8 个顶点，单位 mm，仅用于定位与线框。隐藏面按刚体几何推算，`hidden_inferred` 为真 |
| `source` | `local_stereo` 为原双目局部配准，`stereo_reprojection` 为双目光流和刚体重投影，`stationary_reprojection` 为稳定位置重新检验 |
| `evidence.measured`、`lines` | 各面本帧可信 Q6 探针数、双眼共同检出的线段数。至少两个支持面和四条线 |
| `evidence.native_px`、`contour_px`、`fold_gain_px` | 绝对原生视差误差中值、轮廓距离误差中值、双向留出验证相对于单平面的最低改进量，单位均为像素 |
| `evidence.pair_count`、`vertex_count`、`flow_px` | 仅在本帧执行独立光流并通过重投影后提供。两眼共同接受的点数、其中的角点数、配对重投影误差中值 |
| `evidence.span_px`、`step_px` | 相对于固定光学参考的最大投影移动、相对于本帧光学搜索起点的最大投影移动。没有执行光流时省略 |

`pose.evidence.native_px`、`contour_px`、`fold_gain_px` 在 Python 中是有限浮点数，传到浏览器后是 JSON 数值。`measured` 在 Python 中是含两个或三个非负整数的列表，传到浏览器后是数值数组。它按支持探针面的内部顺序排列，某个面在本帧未通过会记为 0。前端应统计正值个数，不能把数组长度当作通过的面数，也不能从下标猜长边和短边。旧静止路径的 `box.evidence` 可以没有 `fold_gain_px`，应保留缺失状态。

三维线框沿用 `measure.EDGES`。索引 0–7 中，逐个翻转位 1、2、4 得到三个相邻顶点，每条边仅绘制一次。隐藏边可用虚线。跟随字段不含 `dims`、`volume_cm3`、`rig_range_mm`，前端不得通过顶点差自行恢复这些数字。

## 设计与边界

1. 原始 8 对通过校验的双目数据负责首建。原控制器至少再验两次独立曝光后才能发布。此时才允许安装一个固定的光学参考。图像只在内存里短时使用。参考帧任一眼的重放都会触发已有拒测机制。若初建有需要隔离的背景运动，继续使用原有区域检查。
2. 短位移走原有的灰度配准与双目重测。只有对应关系不足才寻找更远的投影。明确的遮挡、过期、证书冲突和不同来源的信号不会切到较宽的备用通道。
3. [track_rigid.py](../software/host_pc/geometry_v11/v19/track_rigid.py) 按两眼共同可见的角点和面内特征寻找对应。每只眼睛都须通过独立的正向与反向 Lucas–Kanade 检查。前一姿态只用于提前摆放搜索区域。新点都从固定参考重新验证，无逐帧图像链式变形。共同特征不足、覆盖集中成一条窄带、投影不相容、可见面变化或目标超出搜索区都会退出。
4. [track_remeasure.py](../software/host_pc/geometry_v11/v19/track_remeasure.py) 将刚体姿态作为采样提案。两眼分别重读灰度轮廓，左目在去重后的整数地址读取本帧原生 Q6 和可信度。灰度可插值，深度不插值。使用当帧有效数据重估三个位置、三个转角和三个尺寸自由度。局部灰度遮挡、与目标亮度接近的更近表面均有单独否决。
5. 贴图平板可骗过二维配准。用每个支持面互不重叠的两个像素子集轮换拟合和检验，以单个任意仿射视差平面作为竞争模型。该检验纳入支持面上的全部可信探针，包含因与提案相差过大而被拟合降权的探针。投影提案的非平面分量须有足够幅度，实测方向一致，并在两个留出方向上都改善超过 2/64 px。这个检查验证一帧内的空间一致性，和首建时的前后四帧深度一致性属于两种证据。
6. 质心漂移仍按原来 0.125 px 的运动门处理。绕中心旋转还会触发投影角点检查，单次超过 0.65 px 或累计超过 0.90 px 都要重新等待稳定。运动时只允许输出通过当帧门禁的 `pose`。需要三次连续稳定观测才恢复尺寸。稳定后可以缓存采样几何和雅可比矩阵，后续测量每次重新读取当前图像、Q6、置信度和当前残差。

控制器使用 `report()` 记录 `track_keys`、`reproject_attempts`、`reproject_measured`、`pose_exposures`、`parked_measured` 和 `boundary_settling`。发布的三边计数仍为 `published`。统计时不得将跟随帧加到尺寸测量帧中。拒测原因可从 `routes` 的 `track_reject_*` 和 `pose_reject_*` 查到，耗时可读 `stages_ms` 中的 `track_key`、`track_optical`、`track_measure` 和 `track_attempt`。

### 限制与退场

* 光学参考固定在已确认的第一帧。两次验证之间的投影变化达到 36 px、刚体转动超过参考姿态约 20°、任一个关键可见面切换或视野不足时，不继续使用本次注册。近似正对镜头、侧面太薄或纹理不足都可能导致撤下。
* 某一帧不可信时立即停止绘制。下一帧仍可以上次可信姿态作搜索起点，但对应点、轮廓、原生 Q6、平面反证必须来自新的测量。连续失败时由旧控制器撤销整个光学参考并重新首建。
* 外观、投影和两面视差都无法区分的相同物体没有身份识别保证。要判断是否更换过实物，需查看连续采集记录或增加独立标识。当前输出不声明跨遮挡身份连续。
* 图像辅助线全部来自校正坐标，几何拟合仍以 FPGA 的 Q6 为深度来源。没有从图像预测深度，也没有按物品名称查尺寸。

## 首建候选的等价提速

[track_seed.py](../software/host_pc/geometry_v11/v19/track_seed.py) 保留原有光学拟合、原生证据和单平面反证。只改变多候选的八帧复核顺序。先按原分数稳定排序，直到第一个通过逐帧原生验证的候选。如果原 `facets.choose` 在假定下一候选也通过的条件下仍然选择当前候选，下一候选的额外八帧重读就不会改变结论。凡存在竞争、异常或矛盾，都执行原始复核，最后仍由原选择器判定。

诊断中 `witness_checked` 为真正访问八帧的提案数，`witnessed` 为其中通过的数量，`witness_skipped` 为不会改变选择的次要候选数。没有执行的检查不记通过。保留实际胜者全部原始测量信息。

单核边界测试枚举 1,280 种组合，涵盖同分顺序、竞争阈值两侧、微小尺寸或位置冲突、平板反例与逐个候选证据缺失。原选择与延迟复核均为 744 通过、196 冲突、260 平板、80 缺失，胜者证据逐项相同。原先 5,120 次八帧复核中省去 1,512 次。在独立解析的一组 8 帧中得到 3 个几何提案，完整光学评价后仅 1 个需要逐帧复核。交替执行两次，原复核阶段为 51.94 与 59.23 ms，延迟复核为 15.36 与 12.85 ms。这些耗时仅包含候选复核阶段。

## 本地复现

Windows x64 新工作区先按 [自动建模依赖](V19_AUTOMATIC.md) 准备光学计算库。下面的测试单进程、单核，仅读解析场景，在内存里逐帧生成两眼和 Q6，无需相机、网络、走廊档案或评分标签。

```powershell
python -s -B -X utf8 -u verification/v19_verify/test_track_seed.py
python -s -B -X utf8 -u verification/v19_verify/test_track_geometry.py
python -s -B -X utf8 -u verification/v19_verify/test_track_motion.py --rate 42
python -s -B -X utf8 -u verification/v19_verify/test_track_motion.py --rate 30
python -s -B -X utf8 -u verification/v19_verify/test_track_motion.py --part history
python -s -B -X utf8 -u verification/v19_verify/track_paced.py --rate 42
python -s -B -X utf8 -u verification/v19_verify/track_paced.py --rate 30
```

| 测试文件 | 检查项目 |
| --- | --- |
| [test_track_seed.py](../verification/v19_verify/test_track_seed.py) | 候选复核等价性。加 `--logic-only` 跳过光学样本 |
| [test_track_geometry.py](../verification/v19_verify/test_track_geometry.py) | 贴图平面、证据方向、缓存雅可比与全量重算等价性，以及主动改变原生 Q6 后中心距离是否响应 |
| [test_track_motion.py](../verification/v19_verify/test_track_motion.py) | 默认含移动、停稳和反例。用 `--part trajectory` 或 `--part faults` 单独运行。另有 `--part history` 检查超过 64 对曝光后重放早期关键帧的单只眼 |
| [track_paced.py](../verification/v19_verify/track_paced.py) | 对独立曝光按时投送。26 个输入负载在计时开始前生成，仅驻内存。分别记录解码、决策和排队迟到。首建工作耗时另列 |

两种控制器各自拿到同一个经完整初始化验证的 8 帧候选，随后接收相同的新曝光。为单独观察这一参考能覆盖多远，两侧都暂缓后续首建任务。该测试反映一个固定参考的跟随范围，不能把原控制器在该条件下的等待时长解释成开启重新首建后的实际耗时。没有重复发布一个图像，参数和计数不用于修改光学真值。

### 如何区分“测到了”和“画面跟上了”

`test_track_motion` 中的 `move_remeasured` 只统计运动时内部得到了有效新拟合的次数。旧版在候选过大时撤下界面，因此比较时还需看 `move_pose`、`move_lost` 和 `settle_live`。任何运动曝光产生 `live` 都算测试失败。解析现场按固定相机模型生成，位移参数指相机横向归一化的像素当量，透视使各角的实际投影位移不同。

`track_paced` 输出为单行 JSON。先看 `period_ms` 和 `missed_next_deadline`。即使所有曝光都有线框，若交付时已错过下一帧的截止时刻，仍要记作迟到。每次运行单独打印 `stimulus_sha256`，方便核实两次使用同一组输入。测试不经过 UDP 收包、真实曝光、网页或显示器。

时间戳按计划到达时刻记录。排队超过 250 ms 的刺激必须被撤下，处理到它时不能再将其标为新到达。`coverage_ok` 要求 16 次移动至少 12 次姿态、7 次停止至少 3 次测量。`meets_period` 还要求全部 26 次输入都在下一帧之前完成。两者分开验收。

实机验收应另测持续到达的曝光数、完整帧接收数、当帧有效姿态数、稳定尺寸发布数、撤销延迟和最坏处理时间。既要报告运动中的有效姿态，也要报告静止时的尺寸误差。没有可见第二面、近距离遮挡、突然丢失深度、超出局部配准范围时应主动撤下。

## 2026 年 12 月 26 日验收记录

### 独立新曝光的功能对照

两档分别按 E99 与 E97 的帧号和计时证书运行。此表按每一档分别计算；两档均得到同一组计数。该项同步逐帧检查，允许每次处理完后再投送，不能直接换算成连续视频帧率。

| 同一光学参考的运动片段 | 旧版内部重测 | 新版有效姿态 | 移动中尺寸发布 | 停止后 6 次曝光发布三边 |
| --- | ---: | ---: | ---: | ---: |
| 横向至 120 px 当量 | 1 / 24 | 24 / 24 | 0 / 24 | 5 / 6 |
| 横向至 60 px 当量，偏航变化 9°，沿地面纵向移动 30 mm | 3 / 20 | 20 / 20 | 0 / 20 | 5 / 6 |

* E99 的 27 种无效输入均在首个异常曝光撤下，无旧尺寸或旧线框。包含单眼冻结、重放、局部遮挡、错行、不同步、半帧拼接、旧深度、平板、缺深度、错证书、迟到和丢帧。额外经过 65 个全新曝光后再次注入早期光学参考的左眼，仍以 `not_a_new_frame` 拒绝。
* 理想平面、带噪平面、折面方向颠倒、折线太浅、仅半数探针有折面、单一支持面六种退化都拒绝。独立正例对单平面的最低改进量为 0.31947 px。
* 稳定后检验了 1,521 个互不重复的 Q6 地址。缓存方案与全量重算的雅可比、光学和原生残差最大绝对差均低于 1.14 × 10⁻¹³。给下一对新曝光的有效 Q6 加 7 码，测得距离缩短 8.265 mm。随后撤掉有效深度，读数和姿态都撤下。此项用于排除复用旧尺寸，不能当作尺量误差。

### 27 组走廊开发数据的光学参考可用性

只使用已封存的开发提案及其对应双目像素，使用前先校验文件名、摘要、分组、帧内容和重建所需模块的身份。每组 8 帧都参与过首建，因此独立后续曝光为 **0**。固定以第 8 帧建立参考、第 1 帧检查重投影可行性，不选择最好的帧。此项没有调用 `session.Automatic` 产生现场读数。

```powershell
python -s -B -X utf8 -u verification/v19_verify/test_track_geometry.py --dev-qualification auto_roll_20261226_122511_124646.json
```

27 组中有 19 个已封存的首建模型，另 8 组无模型。第 8 帧局部重测通过 18 个，另 1 个缺少第二支持面。这 18 个都能安装光学参考、完成两眼配准。重投影后的更强原生证据通过 13 个，撤下原因分别为更近遮挡 1、单平面 1、折面改进不足 2、第二面缺失 1。13 个通过项均完成 Python 类型和 JSON 往返检查，其中 `measured` 为两项的有 8 个，三项的有 5 个。

本机回执位于 `.sim_out/v19/track_qualification_20261226_184353_648547.json`，SHA-256 为 `a43e206e5739e6b4a49bdab070c966cb1fe9ca36db207d363688cd43a378aaf1`。回执仅保留统计量和代码摘要。

### 按时投送与过载边界

以下四次均固定逻辑处理器 15，单线程，使用相同 26 个独立曝光，输入摘要 `7e4857de23f43f51d26d3168eb8000f9454407f9f9bba1a531b54423fffde154`。18:40 一轮明显积压，18:45 原样再测一轮。未隔离其他进程，不能把差异归因于某一个进程。

| 本机时间与配置 | 移动姿态 | 停止后三边 | 错过下次截止 | 计划时刻至输出 P95 | 逐帧时限 |
| --- | ---: | ---: | ---: | ---: | --- |
| 18:40 E99，23.797 ms | 6 / 16 | 0 / 7 | 26 / 26 | 249.663 ms | 未过，触发撤销，覆盖检查失败 |
| 18:40 E97，33.333 ms | 16 / 16 | 6 / 7 | 25 / 26 | 202.759 ms | 未过 |
| 18:45 E99，23.797 ms | 16 / 16 | 6 / 7 | 2 / 26 | 24.683 ms | 未过 |
| 18:45 E97，33.333 ms | 16 / 16 | 6 / 7 | 0 / 26 | 17.788 ms | 本次通过 |

每轮最后 3 个无效曝光均未展示姿态或尺寸。当前功能对照足以支持继续做真实运动联调。按时投送仍有明显的主机负载敏感性，不能宣称连续 42 FPS 全帧建模，也不能用 30 FPS 档的一次通过替代实机长测。
