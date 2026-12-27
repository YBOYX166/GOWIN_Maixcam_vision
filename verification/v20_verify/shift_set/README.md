# 同一纸箱在地面平移并转动的 720p 对照

这是一组 **2 米档合成开发实验**。相机和支撑面固定，同一个非周期印刷纸箱在转动时允许箱底中心自然平移。三次停稳各取 8 对估计帧和另 3 对验证帧。第 4 项是独立空场，也有 11 对。共 44 对、88 张单眼原图。四项之间不模拟连续搬运，不能用于反推运动同步、实物准确率或盲测成绩。

目标是检验共用三边、各姿态拥有独立中心和朝向的算法。设计中三次真实斜距的合格区间不存在公共交集。沿用同一个距离的算法一定有至少一个姿态失败。求解器不能读取随机种子、真值、生成器、角度、物体掩码或用于评分的文件。

## 1. 准备和执行

在仓库根目录使用 PowerShell。**只检查代码时运行第一条测试即可**。它检查几何、投影、稀疏原始光线、错误绑定、体积、空场顺序等，不启动 Verilator 或访问相机。其余步骤留给负责人在空闲时段执行。

```powershell
$p = "verification/v20_verify/shift_set"
python -B -X utf8 "$p/test_shift.py"
```

[创建入口](shift_stage.py) 只使用已锁定的合成光学和 Verilator 文件。使用尚不存在的 `shift_` 加 1～14 个小写字母、数字或下划线作为套件名。每个套件只需一次 `init`。创建后保留 `INITIAL` 摘要。记下最后的 `READY` 回执，另行交给预测方。

```powershell
$suite = "shift_walk"
python -B -X utf8 "$p/shift_stage.py" init $suite
python -B -X utf8 "$p/shift_stage.py" all $suite
```

输出在 `.sim_out/v20/optical_warp/material_shift_walk/`，四项原图和硬件输出合计约 348 MiB。所有预测都用同一份已封存输入。生成程序没有种子参数，新的 `init` 会另取独立场景。不要为试不同求解器反复生成样本。禁止上传生成物、真值和图像。

- `all` 逐项调用现有 `trial.exe`。不编译、不开 PDS、不驱动设备。复用原光学工程的 PDS、内存和磁盘检查。
- 分段执行可用 `work $suite 0 1`、`work $suite 2 3` 和 `finish $suite` 替代 `all`。同一项只允许一个写入者。`raw $suite 0` 可单独生成第一项原图。恢复时保留已封存数据，发现部分仿真输出会拒绝覆盖。
- 若需对照随机设计重新核实所有原始字节，使用 `verify-rays $suite`。这会独立重绘光学输入，逐张比对左右两眼原始亮度，不重复仿真。

## 2. 如何确认是同一设备、同一箱体和对应姿态

1. [公开读取器](shift_reader.py) 使用旧 [material_reader](../material_set/material_reader.py) 的匿名第 0 组协议。旧版的 `slots=12` 表示格式容量。本套件只启用四项，`instrument.active` 明确列出 0～3，不填假帧。其余组和没有分组的旧全量入口不可用。
2. 初始收据引用合成标定审核、拟合内外参、Q4 格网、校准数据报、RTL 模型参数、25 份 RTL 源、模型目标文件与已构建驱动的校验链。沿用原始 [光学驱动验证](../optical_warp/trial.py) 和 [材料协议](../material_set/protocol.py)。这些证据对应 Verilator 模型，不表示已烧录某个物理固件。
3. [生成器](shift_motion.py) 只从全新随机设计取单箱非周期印刷分支。固定真实双目光心、镜头、场景、地面、印刷和三边，在地面内改变箱底中心。检查底面共面、左右原生镜头逆投影、D96 范围和双目视场。每项预先承诺同一机位及该项独立姿态和噪声源的 SHA-256。只有生成与评分流程可读本套件新建的 `truth/sealed.json`。
4. [原始光学模型](../material_set/radiance.py) 逐眼渲染 `Y8`，不输出深度、裁剪框、标签。原硬件路径处理整幅 1280 × 720。每项核验 11 个硬件帧序、921,600 个像素和输入原图逐字节一致。第 11 帧虽沿用早期驱动固定日志，仍需独立采样。最后核验 88 个单眼摘要均不同。
5. 预测输入由回执摘要、初始摘要、四个有序封签和各自的真值承诺绑定。预测读取器只返回索引、11 帧只读数组、校正相机参数和该项摘要。原始左右眼、校正左右眼、Q6 和可信度完全来自同一帧七字节硬件流。禁止使用空场做差，独立空场在联合结果冻结后才读取。

## 3. 接入候选算法

[预测程序](shift_predict.py) 动态加载 `geometry_v11.v20` 下指定模块，默认调用 `estimate(shots, cam)`。脚本应单独启动，禁止在同一进程导入生成或评分代码。候选模块对三项输入使用相同相机，每个 `shots[i]` 是 11 帧的只读元组。模型只用前 8 帧估计，后 3 帧仅复核。第 4 项空场独立处理。`upright` 与平移分支用 `upright.acquire`，其余基准用 `perimeter.propose`。

| 入口参数 | 调用约定 |
|---|---|
| `--api plain` | 只传 `shots, cam` |
| `--api confirmed` | 另传 `confirmed=True`，表示同一实物 |
| `--api rig` | 再传 `fixed=True`，仅当新算法明确约定它指相机支架固定才使用 |
| `--api ground` | `translation` 要求 `confirmed=True, same_support=True`，支撑面相同，中心可平移 |
| `--api pivot-control` | 仅允许原 `faceprint` 或 `upright`，刻意施加错误的固定底心假设。结果标注为对照，不可作正式方案 |

函数返回字典，沿用 `faceprint.estimate` 的键。必须有 `accepted`、`reason`、`diagnostic_only=True`、`accuracy_verified=False` 和 3 条 `seeds`，每条含独立 `model` 或 `None`。接受时还应有三条 `views` 和至少四条独立的 `detail.print_check` 记录。拒绝时不能携带 `views`。不要传图像或整幅残差。各 `views[i]` 均使用 `measure.geometry` 的同姿态格式。三边和体积共用，中心、角点、左右投影和距离必须逐姿态重新计算。

仅需读数据时，`shift_reader.load("shift_walk", seal)` 与 `material_reader.load("material_shift_walk", seal, group=0)` 返回相同顺序。前者额外核对场景承诺、格网和新工具摘要。正式预测用前者。以下命令可直接运行原算法对照。试验换新算法时将 `faceprint` 改成新模块名，例如 `my_solver`，选择匹配的 `--api`，并使用新的输出名。输出名采用 `prediction_` 加 1～16 个小写字母、数字或下划线。

```powershell
$suite = "shift_walk"
$seal = (Get-FileHash ".sim_out/v20/optical_warp/material_$suite/receipts_0.json").Hash.ToLowerInvariant()
$out = "prediction_pivot"
python -B -X utf8 "$p/shift_predict.py" $suite $seal $out --estimator faceprint --api pivot-control
$report = (Get-FileHash ".sim_out/v20/optical_warp/$out/triad.json").Hash.ToLowerInvariant()
python -B -X utf8 "$p/shift_grade.py" $out $report
```

## 4. 独立评分

[评分程序](shift_grade.py) 首先核实提交预测、实际求解模块指纹、相机、每个封签、输入原图与硬件曝光次序。每个已接受姿态的 3 张新 Q6 都须重新支持该姿态。立式几何用 [全窗口复核](../../../docs/V20_UPRIGHT.md)，另以 `original_q6` 及 `original_pass` 单独报告旧检查，绝不以几何诊断替代原始验收。只有公开检查通过后才单独读取新合成设计，按最初承诺重建每一姿态和各自距离。不会输出随机参数或绝对尺寸真值。

- 每一姿态单独比较长、宽、高、体积和双目中点到该姿态箱体中心的斜距。沿用 2 米档原门槛，五项相对误差各自严格小于 2%。真值用双目真实光心中点，测量用拟合双目中点。左眼光轴深度、左眼斜距和三姿态平均斜距均不可替代。
- 从 8 个角点重新计算三边、体积和中心，并核对声明、投影和共享尺寸。不接受人为独立填报的更好体积或距离。角点编号的低位是高度，再两位是两个底边方向。
- `shift_grade.json` 按顺序写入各项误差、三维中心偏差、单视角与联合结果。缺测保留分母。三个姿态五项全过且空场未误建，才得到 `joint_pass=true`。只有一个箱体，不可将三个视角解释成三只独立箱体，更不能据此声称达到真实场景通过率。
