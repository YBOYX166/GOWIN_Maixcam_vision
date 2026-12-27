# 纸箱材质与同箱身份对照

本工具给同一套 720p 双目光学参数和已锁定的硬件仿真增加三个独立开发对照。它不读取实拍、旧箱体图、真实盲测或已评分的姿态。只生成左右原始 Y8。**唯一可供求解的视差和可信标志必须出自原 Verilator `trial.exe`。** 不能向求解器提供渲染光线、物体掩码、距离、箱体身份或评分文件。

## 先跑一组

在仓库根目录操作。下方第一条检查光学校准、驱动文件摘要及格网，运行小图和数值测试，不会启动仿真。其余步骤由硬件仿真负责人在独立空闲时段执行。

```powershell
$p = "verification/v20_verify/material_set/stage.py"
python -B -X utf8 verification/v20_verify/material_set/test_material.py
python -B -X utf8 $p init material_ready --tier 3000
python -B -X utf8 $p batch material_ready 0
```

每次实验只执行一次 `init`。可用名义中心斜距 1000、2000 或 3000 mm，三套控制组使用同一距离档。默认随机种子仅保存在本地评分方。若要复现相同的合成设计，可在新目录的 `init` 指令加上原来的 `--seed`。求解过程不可使用种子。目录名只能采用 `material_` 加一至二十个小写字母、数字或下划线。禁止覆盖已存在的实验。

`batch 0` 顺序完成全局编号 0、1、2、3，每一项生成 11 对光学图并运行一次现有 Verilator。前三项是三个姿态，最后一项是空场。空场只用于统计误建，禁止从空场相减找箱。批次完成后保管 `READY` 输出的回执名和 64 位摘要。

```powershell
python -B -X utf8 $p batch material_ready 1
python -B -X utf8 $p batch material_ready 2
python -B -X utf8 $p finish material_ready
```

后两批可分开执行，分别使用全局编号 4～7 和 8～11。也可以把 `batch` 细分为 `one material_ready 5` 等单项命令，最后重新运行对应批次生成该批回执。每项还可拆成 `prepare material_ready 5` 和 `run material_ready 5`。前者仅生成原图，后者检查已生成原图的字节及校验后才调用仿真器。`finish` 只核验并汇总全部十二项，不会补跑任何组。

* 仿真沿用原光学工程的进程、内存和磁盘检查，单进程顺序执行。脚本不会自动启动 PDS，不会接网口或操作设备。
* 对已封签的项，`batch` 和 `one` 检查文件后跳过。原图与 `data.json` 都已完备、尚未进入仿真的项可从 `run` 续接。中断造成半写的原始图、日志或仿真流时会停下，不主动覆盖，保留现场后另建新实验。
* 每项原始图 20,275,200 字节，硬件输出 70,963,200 字节。4 项约 348 MiB，12 项约 1.02 GiB，另有少量日志与回执。输出位于 `.sim_out/v20/optical_warp/material_ready/`。不要提交这些文件。

## 三组在检验什么

[合成设计](recipe.py) 只在创建实验时使用，随机排列三个组号与 A/B/C 的对应关系。相机架、焦距、光照、公称三姿态与底中心小偏移保持匹配。每个眼睛、每个时刻产生独立噪声，即使基础材质相同也不能复用图像。

| 对照 | 物体及印刷 | 希望观察 |
| --- | --- | --- |
| A | 同一个印刷箱，表面有非周期图形和笔画 | 一组可靠对应关系能否修正单视角误差 |
| B | 几何与 A 相同，换成周期性印刷 | 多个相似局部图案下能否避免错误对应和错误尺寸传播 |
| C | 主要印刷与 A 同款，第二或第三姿态换成另一只箱子，长、高相同，底宽不同 | 能否拒绝错误的整组三姿态合并，同时保留各姿态独立测量 |

同一批内才允许研究对应关系。三批相互独立，不能拿 A 的尺寸或身份补 B、C。**不要在一次中间评分后调整算法再把剩余组算作未见集**。建议冻结一次求解代码和门槛，在全部 12 项上一次性封存结果。它们属于控制变量开发实验，共 9 个实物姿态、3 个空场，不能外推成新分布通过率。

## 光线与传感器模型

1. [光学接口](protocol.py) 调用既有 `trial.verify("optics")`。再次核对 `packets.bin` 与 `warp.datagrams(ref.grid, 1)` 的每个字节。锁定该可执行文件、格网、校准及输入代码的摘要，不修改旧工程。
2. [辐射渲染](radiance.py) 使用既有 `render.eyes(ref, "fitted")` 的两个实际畸变模型。从每只传感器原生像素的四个子位置独立调用 `eye.unit_z`。射线从各自的光心出发，转换到同一地面坐标系。长方体沿三条正交轴分别求交区间，取进入时间的最大值与离开时间的最小值，和地面及远墙比较，最近的正向交点决定亮度。交点深度临时用于遮挡，未交给求解器。
3. 纸板、印刷、接缝、胶带和墙地纹理以实物表面毫米坐标采样，再施加照明、接触阴影、暗角及两眼独立模糊。阴影和曝光为近似模型。每个姿态在 11 个时刻独立采样读出与亮度噪声。它们是静态观察，不是对运动同步的考核。
4. [调用脚本](stage.py) 将左右眼按行交织为 `uint8[11,720,1280,2]`。原 Verilator 由 `pairs.bin` 和 `packets.bin` 得到 `stream.bin`。沿用驱动固定日志格式，前十次行长 1728，最后一次 1280。旧日志末尾虽写 dense repeat，此处第 11 对原始字节仍须独立。每项检查 22 个单眼摘要不重复，所有输入与输出内的原图逐字节一致，最后汇总跨项去重。

## 只读求解入口

将当前目录加入模块搜索路径后，导入 [material_reader](material_reader.py)。`group=0` 使用对应的 `receipts_0.json` 的摘要。全量回放时去掉 `group`，传入 `receipts.json` 的摘要。回执来自上游冻结记录，应单独保存。传入错误摘要时读取器拒绝工作。

```python
from material_reader import load

for index, frames, cam, slot_sha in load("material_ready", receipt_sha, group=0):
    # 索引和摘要只在调度器中用于核对，不进入几何求解
    candidate = single_visit(frames[:8], cam)
    confirmed = verify_fresh(candidate, frames[8:], cam)
    save_prediction(index, slot_sha, confirmed)
    del frames
```

这里的三个处理函数由验收方提供。读取器只返回全局序号、只读硬件帧、校正相机和匿名回执。每帧使用 7 字节 `wire.DTYPE`，包含两张原图、两张硬件校正图、Q6 小端字和一个可信度字节。不要拼接不同曝光，后 3 帧仅作独立复核。原始帧使用只读内存映射，应逐项消费。

## 评分方约定

仅在方案、输入回执、候选顶点及拒测原因均封存后，才允许评分方读取 `custody/plan.json`。先校验文件摘要与 `start.json` 中 `schedule_commit` 完全一致。求解入口不会加载此文件。

* `groups[g]` 含匿名组与材质对应关系、全程是否同一实物。`slots[i].object` 为空表示空场。实物观测提供 `identity`、`dims`（长宽高，mm）、`volume_cm3`、`rig_range_mm`、`range_mm`、`xyz`、`corners`。中心斜距以两物理光心的中点计，`range_mm` 仅作左眼距离对照。
* 三维坐标使用左眼校正参考系。角点索引位 0 为高度，位 1 为底长，位 2 为底宽。底中心实际偏移和偏角保存在评分侧，不能作为初始姿态。
* A、B 分开报告各姿态独立三边、五项和联合三边。C 逐姿态按该姿态的真实箱体评分，另计错误三姿态合并。C 正确拒绝合并时不能把三次独立拒测算成测量通过。三次空场分别统计误建。报告每一项的数量和分母，禁止只统计成功输出。

[本地自检](test_material.py) 验证匹配控制关系、三档视场、真实拟合镜头的小规模射线采样、错误路径、续跑保护、回执与重复曝光拒绝。这里只用稀疏原生光线做小图检查。完整 720p 验证必须另有真实 Verilator 回执。小测不代替它。

## 独立评分

在 `stage.py finish` 形成 12 组完整回执后依次执行下面的命令。已完成的输入收据和估计文件不会覆盖，换一个新输出名即可对照另一种方法。

```powershell
$p = 'verification/v20_verify/material_set'
$raw = 'material_ready'
$out = 'material_prediction_01'
$seal = (Get-FileHash ".sim_out/v20/optical_warp/$raw/receipts.json").Hash.ToLowerInvariant()
python -B -X utf8 "$p/material_predict.py" $raw $seal $out
$id = (Get-FileHash ".sim_out/v20/optical_warp/$out/triad.json").Hash.ToLowerInvariant()
python -B -X utf8 "$p/material_grade.py" $out $id
```

`sequential.py material_ready 0 1 2 3` 是只读复用现有仿真可执行文件的可选入口，按指定编号顺序生成并校验，不编译、不做 PDS，单独检查磁盘、物理内存和可提交内存。每个位置只能有一个写入者。全部封签后仍需用 `stage.py finish material_ready` 生成完整回执。已存在部分仿真输出时拒绝覆盖，原始文件和校验规则与默认入口一致。
