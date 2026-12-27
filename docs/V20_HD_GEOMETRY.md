# V20 原生 720p 双目建模与视差复核

同一箱体在近处登记两个姿态后如何核对远处的缺面姿态，请看[跨姿态几何实验](V20_PARTIAL_GEOMETRY.md)。两处使用同一套按传感器分辨率计算的投影。下述单姿态矩阵与跨姿态实验分别计分。

本页记录独立的离线几何实验。所有图像来自解析射线投影，视差是物理交点经加噪和 Q6 量化后的模拟值。实验没有读取走廊实拍、队友开发数据或封存盲测，也没有验证传感器曝光、FPGA 匹配器、网卡带宽或显示帧率。

## 接入位置

| 场景 | 入口 | 边界 |
| --- | --- | --- |
| 8 帧静置自动建模 | [hd.reconstruct](../software/host_pc/geometry_v11/v20/hd.py) | 8 个完整 STILL，经同一份 1280×720 标定校正，双目原图、校正图、Q6 和置信度齐全 |
| 已有模型逐帧复核 | [hd.prepare_q6 / hd.check_q6](../software/host_pc/geometry_v11/v20/hd_probe.py) | LIVE 的原生 Q6 和可信布尔掩码即可。有一致性证据才能继续显示既有模型，不能据此更新尺寸 |
| 自动地面测量 | [hd_evidence](../software/host_pc/geometry_v11/v20/hd_evidence.py) | 双目原图逐眼重放检查、静止性、三段时序投票和两半独立平面校验 |
| 兼容既有 VGA | [measure.geometry](../software/host_pc/geometry_v11/measure.py)、[joint.uprights.accumulate](../software/host_pc/geometry_v11/joint/uprights.py) | 未声明尺寸的旧六参调用仍按 640×480。显式 sensor 优先。1440×768 接地投票表仅供 720p 使用 |
| 可复现输入 | [hd_scene.py](../verification/v20_verify/geometry/hd_scene.py) | 解析光学交点、独立噪声和弱纹理，逐眼原生采样。没有插值放大 VGA |

### 上位机使用约定

- 标定字典必须含 width、height、fx、fy、cx、cy、baseline_mm、d_cx。焦距和主点取自当前模式校正投影矩阵，单位为像素。基线单位为毫米。d_cx 等于左、右校正主点横坐标之差。求深度时使用 Z = fx × B / (q / 64 − d_cx)。
- 上游核实 CRC、序号、时戳、摄像头顺序、同一会话与标定编号的绑定。模式和标定变更均释放旧模型。只要发生丢包、跳帧、不同曝光、模式切换或事件超时，就不能把之前的观测拼进新的八帧。
- STILL 的 pixels 是只读 C 连续数组，形状为 (720,1280)，沿用 udp_contest_v9.DTYPE。每个像素 7 字节，依次为 raw_left、raw_right、left、right、disp_q、conf。LIVE 的 4 位预览亮度不可充当双目边缘观测。
- 建模在独立工作线程或进程执行，收到新场景时淘汰过时的建模结果。端到端低延迟路径只取最新完整 LIVE。切换模式后若要复核静置时的模型，须确认标定、镜头、支架、左右顺序和拍摄会话均未改变，再对新曝光单独复核。复核仅说明深度相容，仍须通过目标关联和时效检查。

~~~python
from geometry_v11.v20.hd import reconstruct, prepare_q6

# still_batch 是接收端已经认证的 8 帧，cam 来自本模式标定。
box, audit = reconstruct(tuple(frame.pixels for frame in still_batch), cam)
if box is not None:
    probe = prepare_q6(cam, box)
    status = probe(live_frame.q, live_frame.trusted)
    # status["ok"] 为 False 时须撤掉旧测量结果。
else:
    print(audit["reason"])
~~~

prepare_q6 对非法几何或标定抛出 ValueError。一次性复核可调用 check_q6(q, trusted, cam, box)，失败时返回包含 ok=False 与 reason 的字典。原生 q 类型为 uint16，可信掩码为同尺寸 bool。接收器按 0 < q < 6144 且 (conf & 0x12) == 2 筛选。每个可见面最多取 768 个内部原始像素，依据原生射线和面方程预测其视差，检查残差与平面内的二维分布。单个面或一条折线不足以确认。无论通过与否，复核均不补齐盲区或生成深度。

## 做了哪些几何改动

1. 八个曝光在相同地址做次序统计。1280 × 720 正好是 3 × 307200，利用现有逐像素时域核，将每帧分成三个 240 行段独立投票。投票不读邻域，之后立即还原原网格。图像投影、时序挑战和三边拟合始终使用原始坐标。相邻窗口操作不能使用这种分段技巧。
2. 候选地面网格每 2×2 取一个实测像素，射线恢复到原始整数像素中心，保持真实焦距、视差单位和基线。24×24 原生像素构成一个密度单元，共 1,620 格，落在历史地面核每批最多 307,200 射线、2,160 格的界内。全八帧和两个互不重叠半组分别取不同采样相位，算出平面后用 720p 下半场的四角做独立一致性检查。
3. 上盖与立壁两种假设在全分辨率下独立提名。两者不一致不强行合并。已有算法中的受约束旋转、支撑面接触、两眼轮廓、外部延伸、遮挡和前后半组冲突检查仍然有效。当前帧缺乏两面支持时拒发结果。
4. 对左右眼全部八角点检查真实画幅和 11×11 支持窗的五像素边距，另查视差码是否落在 1～6143。名义中心距离符合赛程不能保证最近角仍在 D96 内。

## 复现

从仓库根目录执行，使用现有受校验的 Windows x64 几何核。几何代码不自动编译。若本地没有 rays 库，先通过 [build_optics.py](../verification/v11_verify/build_optics.py) 生成并校验。缺少 AVX2 投票库时可由原标量核复核。每轮使用独立目录，已完成的实验不会被覆盖。

~~~powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
python -B verification/v20_verify/geometry/test_hd.py
python -B verification/v20_verify/geometry/test_hd_wire.py
python -B -u verification/v20_verify/geometry/hd_predict.py native_local
$seal = Read-Host "粘贴上一条输出的 prediction_sha256"
python -B verification/v20_verify/geometry/hd_score.py native_local $seal
~~~

[预测脚本](../verification/v20_verify/geometry/hd_predict.py)只给求解器传图像数组和相机字典，记录每组原生像素的 SHA-256，并在返回后核对输入未变。记录生成器、拟合器、评分脚本和数值库的摘要，输出到 .sim_out/v20/geometry/对应试验名。[评分脚本](../verification/v20_verify/geometry/hd_score.py)复核封签、相机、样本数和三维投影后才关联真值。需要逐组重新生成原始像素并核对哈希时，可增加 --rerender。预测文件与评分文件均不含图像。

### 联调输入

从仓库根目录执行以下片段，可以在内存获得一组可直接进入 OSH4 STILL 模拟发包器的高清双目数组。仅 verification 测试代码依赖模拟场景。真实工作站不能将其作为断流替代。

~~~python
import sys
sys.path.insert(0, "verification/v20_verify/geometry")
import hd_scene
from geometry_v11.v20 import hd

cam = hd_scene.camera("hd_crop")
example = list(hd_scene.matrix(pilot=True))[1]
frames = tuple(hd_scene.frames(example, cam))
box, audit = hd.reconstruct(frames, cam)
~~~

[联调测试](../verification/v20_verify/geometry/test_hd_wire.py)在内存中组装 8 帧 STILL，通过完整包校验、解码、建模，再用新噪声独立生成同姿态 LIVE 和撤箱 LIVE。三边均不传给求解器。另有 [7 项输入测试](../verification/v20_verify/geometry/test_hd.py)覆盖显式标定、双眼投影、时序段缝、单眼重复、运动、掩码、面冲突、D96、无地面和裁切。

## 离线对照记录

每个模式含 40 个有箱场景和 4 个空场。三种物体分别为 315 × 137 × 166、315 × 46 × 166、432 × 192 × 264 mm，大箱只用于 2 米和 3 米。印刷与弱纹理各半，正对和偏航 32° 各半，支撑面距双目中心高 345 mm，瞄准箱体中心。每组原生像素独立渲染，没有将一幅 VGA 放大。两种 HD 假定镜头采样策略用于区分光学效应，实板使用哪种必须由校正投影矩阵决定。

每档严格要求长、宽、高、体积和到双目中点的距离相对误差分别小于对应门槛。0.5、1、2、3 米依次用 1%、1.5%、2%、3%。拒测计失败，每档分母包含出画和超视差。三边同时通过的次数与五项同时通过的次数在这轮相等。

| 模式 | fx | 成模 | 0.5 m | 1 m | 2 m | 3 m | 五项通过 | 空场误报 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| VGA 现有 refine | 623 | 20/40 | 6/8 | 5/8 | 2/12 | 0/12 | 13/40 | 0/4 |
| HD 保横向视场、裁上下 | 1246 | 22/40 | 4/8 | 5/8 | 4/12 | 3/12 | 16/40 | 0/4 |
| HD 保纵向视场、左右变宽 | 934.5 | 25/40 | 6/8 | 7/8 | 3/12 | 2/12 | 18/40 | 0/4 |

**画幅与匹配范围要分别看。** 0.5 米常规箱斜摆时，保横向视场的 HD 最近角需要约 113 px，最小画幅余量为 −66 px。薄箱斜摆时画幅还有约 19 px，但最近角需要约 103 px。两者均超过 D96。换成保纵向视场的采样后，最近角分别需要约 84.8 px 和 77.2 px。对近处仍须核验实际标定与有效校正区域。

**配对精度**只统计两种模式都报了尺寸的同一组物体，便于剥离检测率差异。最大单边误差指每次三边相对误差中的最大值。配对集不能替代全量表。

| 保留场景 | VGA 五项通过 | HD 五项通过 | 最大单边误差中位数 | 最大单边误差 P90 |
| --- | ---: | ---: | ---: | ---: |
| VGA 与保横向 HD 均成模的 15 组 | 9/15 | 15/15 | 0.857% → 0.345% | 3.529% → 0.525% |
| VGA 与保纵向 HD 均成模的 19 组 | 13/19 | 15/19 | 0.580% → 0.376% | 3.072% → 1.701% |

**失败项不能省略。** 各模式全部已成模样本的最大单边误差 P90 依次为 2.96%、5.99%、4.10%，远大于部分配对结果。原本无法建模的正对薄箱在 HD 下可能被报出错误厚度。1 米正对的印刷薄箱在保横向 HD 下宽度误差约 9.57%。该模式下正对 6/20、斜摆 10/20，保纵向 HD 下正对 6/20、斜摆 12/20。3 米常规箱正对时有效上盖带极窄，增加像素仍不能证明隐藏厚度。建议优先取得斜侧观测并把前后两次姿态独立关联。印刷组的三种模式依次通过 7、9、9 组，弱纹理组依次为 6、7、9 组，每种材质分母均为 20。

| 计算环节 | 中位耗时 | P95 | 计时口径 |
| --- | ---: | ---: | --- |
| VGA 八帧静置 | 710 ms | 1584 ms | 40 组含拒测 |
| 保横向 HD 八帧静置 | 1167 ms | 2264 ms | 40 组含拒测 |
| 保纵向 HD 八帧静置 | 1212 ms | 2441 ms | 40 组含拒测 |
| 保横向 HD 预投影后复核 | 0.370 ms | 0.699 ms | 176 次同组逐帧复核 |
| 保纵向 HD 预投影后复核 | 0.471 ms | 0.740 ms | 200 次同组逐帧复核 |

同组复核用于计时，不能当作独立追踪成功率。独立包链路测试中，合成 1.2 米、282 × 132 × 159 mm 的试样经 8 个完整 STILL 得到 281.945 × 131.780 × 159.098 mm，随后独立 LIVE 通过，撤箱 LIVE 被 q6_plane_conflict 拒绝。该测量与 40 FPS 整链路验收是不同实验，不能把 CPU 复核耗时直接倒数为帧率。

本轮输出位于 .sim_out/v20/geometry/native01。共 132 组，预测与评分分离，预测阶段对原始输入做前后哈希，评分阶段未重新光栅化。预测 SHA-256 为 fb1b63d2a32bc18e34bc84364880a9ebd16b13816df10f84638e045c519cb22e，评分 SHA-256 为 808a9b8c24820deb1dd7c5d465cae2fab6b5eb4c92d6fc75d21b78f4708d97e1。全部 132 组都进入已观测地面分支。其后独立修复了[无地面立墙提名](../software/host_pc/geometry_v11/v20/hd_walls.py)的 VGA 网格别名问题，已有矩阵未覆盖该分支。新增的右下角完整单墙反例单独通过，确认没有将该墙报成箱体。若从当前源码复现，请使用新目录和新封签。
