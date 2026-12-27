# 从原生灰度重新定位双眼长棱

本实验只在独立的 720p 合成双目开发输入中使用。原生灰度图和视差都来自 8 对静止输入，左右图用于定位光学边界，深度来自对应的硬件 RTL D96 Q6。后 3 次新曝光只作否决。没有访问实拍或保管中的盲测，也没有把合成相机注册到实机。

## 如何接入

[入口与适配器](../software/host_pc/geometry_v11/v20/edgephoto/__init__.py)支持只测试单姿态，也可将新种子交给原有的多姿态流程。调用方须先确认网格、相机、会话和时间顺序。示例仅适用于已授权的公开合成标定。

```python
from geometry_v11.v20 import edgephoto, upright

grid = edgephoto.Map.read(grid_bytes, expected_sha256)
initial = upright.acquire(visit, cam)
item = edgephoto.refine(visit, cam, initial, grid=grid)
solver = edgephoto.Bound(grid)
# 直接单次起模等价于上面两步
item = solver.acquire(visit, cam)
# 固定中心三次转动。若见证的是同物同地、中心可移，改为 same_support=True
packet = solver.estimate(shots, cam, confirmed=True, fixed=True)
```

`confirmed` 必须来自操作者对同一实物的见证。相似图案不能确认实物身份。固定中心与允许平移两种约束不能同时开启，也不能在得到两份结果后挑选看起来更好的一份。

## 计算原理

1. [网格与逆映射](../software/host_pc/geometry_v11/v20/edgephoto/warp.py)使用 81×46 个有符号 Q12.4 控制点，每个网格跨度 16 px。校验摘要、上下行预算与局部可逆性。双眼分别投影，沿候选棱线在各自原图枚举整数采样点，解出校正域射线及局部雅可比。双线性插值的对象是已测网格坐标，测量强度直接取传感器像素。连续表面几何与 RTL 节点间的末级舍入有差别，不能把 1/16 px 存储分辨率当作精度保证。

2. [整数像素条带](../software/host_pc/geometry_v11/v20/edgephoto/strips.py)在两眼取同一段物理棱线。投影线段上的比例 λ 对应空间比例 `u = λ Z₀ / ((1−λ) Z₁ + λ Z₀)`。对每个入选的原生像素，分别计算前 4 次和后 4 次曝光的均值，保留明暗变化。
3. [边界光度模型](../software/host_pc/geometry_v11/v20/edgephoto/optical.py)把明暗阶跃、点扩散和方形像元积分合成一个前向模型。两眼独立拟合亮度和对比度，并允许局部照度斜坡。先按 0.25 px 步长搜索 ±4 px 范围，以 0.50、0.80、1.15 个原生像素为候选扩散宽度，另以 2 px 检查宽缓阴影。精化使用 3×3 高斯积分。并行检查同向复线、相反极性和两段曝光稳定性。
4. [整条竖棱](../software/host_pc/geometry_v11/v20/edgephoto/vertical.py)允许每段文字或图案上下翻转亮暗关系，通过的行组须双眼极性一致，且至少覆盖四成高度。使用 0.75 px 的名义扩散宽度。棱的位置只有一个整体自由度，各高度的位移遵从 `Zmid / Z(u)`，保持竖直消失点。照度只作局部干扰处理，未尝试反推现场光源方位。
5. [刚体优化](../software/host_pc/geometry_v11/v20/edgephoto/model.py)固定已观测的地面法向和接触平面，联合求地面内两维平移、偏航角和三边。至少要有两条竖棱、一条其他方向的棱、两面原生 Q6 支撑。每个参与拟合的 Q6 像素取有效样本的上中位数，至少有 5 帧在 ±24 码内且前后两半各不少于 2 帧，距初始平面投影不超过 0.75 px。每面至少 12 点，分布在 4×4 划分的至少 4 个格子中，按格子限制权重。目标下降且正规方程可解才产生新顶点。
6. 薄边重叠时，一束灰度过渡可能对应相邻两条棱。把分不开的观测当作区间，落在两线之间的残差与雅可比置零。对由暗到亮的外侧底边，允许每只眼有独立的向外投影阴影，消去正方向、随深度倒数变化的位移，降低把投影长度量成箱体的风险。

## 如何理解结果

`initial` 保留原提案和原始全窗口检验，进入光度求解前重做检验并要求一致。输入必须有 8+3 个相互独立的图像缓冲区。新提案须仍然可见同一组面，最大投影移动不超过原有 `faceprint.LIMIT`，重新执行原版 `upright.verify`。两次窗口结果都通过才保留 `legacy_ok=True`。遇到拒测时 `model=None`，拒测理由在 `reason`，不自动用旧顶点冒充修正结果。

`window` 描述新提案的硬件全窗口支持。`detail` 给出入选棱、落选原因、投影位移和条件不确定度。该不确定度以初始支撑平面、局部光度模型和估计权重为条件，不包括棋盘印刷、标定和地面法向误差。两条多姿态路径均为诊断候选，`identity_verified`、`accuracy_verified` 始终为假。联合解成功后另查印刷纹理连续性，证据不足时不能据此自动合并不同箱子。

## 开发证据和局限

[解析单测](../verification/v20_verify/edgephoto/test_raw.py)用独立 9×9 像素积分、0.80 px 原生扩散、两眼不同增益和沿高度变化的照度合成条带。注入 −2.65、−0.41、0.18、1.74 px 位移时，各眼中位位移的最大绝对误差为普通斜边 0.01095 px 以内、极性反复变化的竖边 0.00116 px 以内。双眼对比方向相反、双边印刷带、缓慢阴影均被两套检测器拒绝。平面视差和刚体顶点导数通过有限差分检验。该单测隔离理想成像，帧内核复用同一解析条带，不检验相机、时间独立性和实物毫米精度。

在 `material_ready` 的 9 个实物姿态和 3 个独立空场中，一开始沿整根竖棱要求同一明暗方向，只得到 3 个可用单姿态，另 5 次缺少方向、1 次重投影冲突。按高度分开拟合明暗后恢复到 8 个，仍有一次最大位移 4.557 px。检查观测发现某条由暗到亮的下边相对初模向外约 2.74 px，因此增加单向投影阴影消元。所有改动依据几何和光度证据，保留原投影门槛。

冻结前对最终算法的诊断运行得到 9/9 个单姿态提案，3/3 个空场均拒绝，最大顶点修正量在 1.350～2.348 px 之间。**同时满足原版和修正版本的历史校验仅 5/9，顶面具有独立全窗口支撑为 0/9。** 不能把模型导出的薄面厚度描述为直接测得，也不能将 9/9 解释为尺寸合格率。

| 预先选择的操作约束 | 三姿态联合解 | 联合拒绝 | 图案连续性判定 | 三次求解耗时，毫秒/组三姿态 |
| --- | --- | --- | --- | --- |
| 同一支撑平面，允许平移 | 2/3 | 1 次投影冲突 | 2 次边界证据不足，1 次上游拒绝 | 2326.3、2336.4、2380.2 |
| 固定中心转动 | 1/3 | 1 次投影冲突，1 次图案冲突 | 1 次边界证据不足，2 次上游拒绝 | 2127.6、2308.2、2289.5 |

时间为单进程单线程调用 `estimate`，不含读文件和保存。此项适合静置复核，不能宣称实时 40 FPS 逐帧交付。两行共用相同输入，不累计分母。没有一种配置自动证明了身份一致。尺寸、体积和距离的合格率应以独立封签评分为准，不能用拟合目标下降或成功产出提案替代。

## 复现与隔离评分

从仓库根目录启动 PowerShell。开发输入 `material_ready` 的 SHA-256 为 `6495c31d150ed7c5f7d73fc1dac3a9038d131adcdfd67eb5e8069f0ddb819472`，原生畸变校正网格为 `60dd49d818ddfdf10eae17a9a96d5b7bb77a9e6aa269fed5ede361ead89d847c`。这两者只供合成测试。读入边界见[单次诊断](../verification/v20_verify/edgephoto/diagnostic.py)。[预测器](../verification/v20_verify/edgephoto/edge_predict.py)在运行前后核对源文件摘要，输出目录须不存在。去掉 `--output` 和其值可只看诊断汇总，不生成评分文件。

```powershell
$p = 'verification/v20_verify/edgephoto'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -X utf8 "$p/test_raw.py"
```

按实际采集契约预选下列一条流程。每条的第二个 Python 进程必须使用第一步打印的对应摘要，不用其他实验的摘要。

### 同地允许平移

```powershell
python -B -X utf8 "$p/edge_predict.py" moving --output edge_mov01
$seal = Read-Host '粘贴 edge_mov01 的 MEASUREMENT 末尾 SHA-256'
python -B -X utf8 -c "import sys;sys.path.insert(0,'$p');import edge_predict as e;sys.path.insert(0,str(e.HERE.parent/'translation'));import verify as g;g.score('edge_mov01','$seal',source_check=e.sources)"
```

### 固定中心转动

```powershell
python -B -X utf8 "$p/edge_predict.py" pivot --output edge_fix01
$seal = Read-Host '粘贴 edge_fix01 的 MEASUREMENT 末尾 SHA-256'
python -B -X utf8 -c "import sys;sys.path.insert(0,'$p');import edge_predict as e;sys.path.insert(0,str(e.HERE.parent/'upright'));import score as g;g.score('edge_fix01','$seal',source_check=e.sources)"
```

## 接入其他开发输入和轮廓模块

内置入口锁定上述数据，不提供任意路径或直接切换数据的参数。其他经过授权的独立输入由外部包装脚本调用库。须先确认物理相机、校正表、时序、曝光数、完整性与原生 Q6 来源；与开发表不一致时不得复用 `chart()`。下例只说明接口，不在本实验打开额外输入。

```python
import edge_predict as e

bound = e.ep.Bound(e.chart())  # 仅限已核查完全相同的合成网格
source = e.stream.frames(suite, source_sha256)
# 固定中心，含独立空场
pack = e.displaced.control.execute(source, solver=bound)
```

若采用同地允许平移，复用 `edge_predict.execute` 的顺序、相机、独立空场与分组三次逻辑，把读取器替换成已核验的 `source`。三姿态调用 `bound.estimate(shots, cam, confirmed=True, same_support=True)`。每个独立空场也要走 `bound.acquire`，旧 `translation/displaced.execute` 的空场走原版起模，直接照用会混淆两种方法。包装脚本必须保留实际的 `suite`、`source`、`contract`、`raw_grid`，把包装文件摘要加入 `e.sources()`，另进程评分时传同一来源校验函数。

若轮廓模块已有以 `upright.acquire` 结构交付的初模，调用 `e.ep.refine(frames, cam, initial, grid=bound.grid)` 即可。要求 `initial["model"]["method"] == "walls"`，八个顶点沿用原坐标系和角序，`initial["window"]` 必须能被原验证函数逐项复现。联合求解之前保留每次初模、拒测和窗口证据，不能将无支撑的外轮廓改标成可测立面。

## 补充独立评分

先封签两条预测，再在两个独立进程中运行现有评分器。以下只适用于同一批 3 米合成输入。9 次单角度含故意换箱组各自的观测。A、B 各只有 1 组三角度，误差取三个姿态每一项的最大值。误差列依次为长、宽、高、体积和双目中点斜距，单位为百分比。

| 分支 | 单姿态五项 | A 非周期印刷 | B 重复纹理 | C 中途换箱 | 空场误报 |
|---|---|---|---|---|---|
| 原立面估计，可平移 | 5/9 | 0.175、0.939、0.522、1.629、0.117 | 0.068、0.672、0.018、0.722、0.050 | 拒绝 | 0/3 |
| 原始光学边，可平移 | 8/9 | 0.145、1.080、0.527、1.744、0.100 | 0.010、0.559、0.058、0.511、0.023 | 拒绝 | 0/3 |
| 原始光学边，固定中心 | 8/9 | 0.879、0.863、0.630、1.108、0.026 | 投影不一致，拒绝 | 拒绝 | 0/3 |

精测改善了单角度独立估计，不能保证联合后每组都改善。可平移 B 的三边与体积均改善，但 A 的宽和体积退化。三组均未通过同箱可观测性检查，旧顶面判据也未全过，未向默认工作站开放出数。没有为 A/B 分开选算法。

| 模式 | 预测 SHA-256 | 评分 SHA-256 |
|---|---|---|
| 可平移 | `7e69044ffd969741a21915249f65a85f84dbe3a4b75e74cd670788527ca1f976` | `4a1044fa06af88c17a401a9e48a60783aa0c9bdbef2dfb4b14525d8de4c53240` |
| 固定 | `9da8df3c084dac7097c166a572f9c6925eb5578a087bbfdbba53ad307e6a703b` | `e7e8a29e1b37b20c727cea563193818bd8443a3bd9621c34dc5f5cae73623023` |

## 2 米迁移

[组合算法](../software/host_pc/geometry_v11/v20/edge_blend/__init__.py)将 [外沿内界约束](V20_TRANSLATION.md)接在原始棱边求解之前，使用相同 Q4 双眼校正表。只核 `material_mid` 的本机合成输入，三组共 132 对。与同样带内界约束但不做原图精测的基线比较，单角度五项 **5/9 → 5/9**。B 新增 1 个通过角度，C 损失 1 个。A、B 联合均通过数值门槛，C 仍拒绝，三个空场全部拒绝。A 的原始视差检查通过，B 仍有原始冲突，同箱证据都不完整。

| 方法 | A 三姿态最大误差 L / W / H / V / 斜距 % | B 三姿态最大误差 L / W / H / V / 斜距 % |
|---|---|---|
| 内界 + 平移 | 0.249 / 0.802 / 0.423 / 1.468 / 0.010 | 0.178 / 0.569 / 0.848 / 1.587 / 0.054 |
| 再加原图精测 | 0.231 / 0.723 / 0.480 / 1.427 / 0.037 | 0.222 / 0.496 / 0.900 / 1.610 / 0.050 |

[预测](../verification/v20_verify/edge_blend/inspect_edges.py)用时 6.64、6.55、4.14 秒，含每组三姿态完整求解，不含读盘，上机存在并行负载。仅适合异步候选。回执 `cbb6f7ba51d5be2404363a6666485fe4c42fcab64b8d07713af5d988e5323c08`，[独立评分](../verification/v20_verify/edge_blend/grade_blend.py) `514ebfb528b39b1dcfe8a9e01bb551eb5820ccd82a1984d6255e3571ac1c0dc1`。

```powershell
$p="verification/v20_verify/edge_blend"
python -B -X utf8 "$p/inspect_edges.py" material_mid 2dcd4dabc9f78191a848255eb506a2115505d587f59158707428a37219545194 material_retry01
python -B -X utf8 "$p/grade_blend.py" material_retry01 (Read-Host "本次预测 SHA-256")
```
