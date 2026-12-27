# OmniStereo 文档导航

[仓库首页](../README.md) · [历史报告与旧文件名对照](reports/README.md) · [中文变更日志](../CHANGELOG.md) · [全部 Git 提交](https://github.com/canyu12343/-FPGA-/commits/main/)

更新工程时先查[旧目录和启动器对照](REPOSITORY_LAYOUT.md)。模块入口按[硬件](../hardware/README.md)、[软件](../software/README.md)、[验证](../verification/README.md)分组。

**第一次接手先看 [V20 当前进度与接手步骤](V20_PROGRESS.md)。** 再按需要查 [V19 进度与门槛](V19_PROGRESS.md)、[现场链路与速率](V19_CHAIN.md)、[实拍尺量结果](V19_PRECISION.md)和[复验步骤](../verification/v19_verify/README.md)。历史对照见 [V18](V18_STATION_REVIEW.md)。V 编号表示开发阶段，E97、E98、E99 区分数据和固件配置，选择镜像前务必核对本机记录。

### V20 分工

* 采集同学按[任务 #2](https://github.com/canyu12343/-FPGA-/issues/2)选择[采集机对应的入口](../verification/teammate_field_kit/v20/README.md)。[取景建议](V20_CAPTURE_ENVELOPE.md)和[尺量交叉检查](../verification/teammate_field_kit/v20/10_Reference.html)用于减少重拍。
* 算法同学核对[实拍多视角](V20_TRIAD.md)、[中心距误差](V20_REAL_JOINT.md)、[720p 联合求解与拒测](V20_CONSTRAINED.md)和[姿态关联](V20_CONTINUITY.md)。
* 联调同学从[实机自动转面](V20_MULTIVIEW.md)、[原生离线测量](V20_OSC9_SOLVE.md)、[转动与撤销](V20_IN_MOTION.md)、[网页绘制验收](V20_REQUESTED.md)进入。

### V19 分工

* 硬件同学核对[双目启动、时钟与紧凑传输](V19_SILICON.md)，区分内部收敛、外部时序和屏幕实测。
* [实拍选型与工作站测量结果](V19_REAL_GEOMETRY_SELECTION.md)列出各方法实际收益、拒测案例、定量取景说明与开发组回执索引。
* 算法同学先读[首建与拒测](V19_AUTOMATIC.md)和[运动姿态](V19_TRACK.md)，再看[开发组逐项误差](V19_PRECISION.md)、[双目顶角及尺度上限](V19_SHAPE.md)、[箱底位置、旋转与三边联合求解](V19_POSEFIT.md)和[每只眼独立找棱线再配对](V19_RIDGEFIT.md)。
* 演示同学用[一键入口](../software/README.md)，按[测量记录](V19_CHAIN.md)区分现场、历史回放和合成压力测试。

## 现在要做什么

| 工作 | 先看 | 做完要回答的问题 |
|---|---|---|
| 演示工作站 | [实时与回放操作](V11_CONTEST_STUDIO.md) · [热图、运动与模型](V17_WORKSTATION_AND_MOTION.md) | 当前显示的是实时帧还是本地开发回放，测量用的帧号是多少？ |
| 测量、建模 | [静止与移箱](V17_MODEL_AND_MOVEMENT.md) · [三维几何](reports/README.md#三维定位与箱体几何) | 箱体几面可见，有没有遮挡，输出的是可见面还是完整三边？ |
| 接板与换电脑 | [整机链路](V11_LIVE_CHAIN.md) · [同机 E97 源码重建](V11_SAME_CAMERA_BUILD.md) | 摄像头是否仍是同一套，标定与接收端配置能否对应当前镜像？ |
| 调试副屏 | [已观察到的取景表现](V16_DIRECT_PANEL.md) · [V17 深度候选](V17_DIRECT_DISPLAY.md) | 实屏是否闪黑，图像是否更新，板端新帧和屏幕扫描如何区分？ |
| 看双目或旧版量测 | [独立取景及单帧纸盒](V11_FIELD_PARCEL.md) | 使用哪个接收进程，是否已有程序占用该端口？ |
| 队友采集 | [同机换电脑手册](../verification/teammate_field_kit/README.md) · [走廊拍摄记录](V11_HALLWAY_CAPTURE.md) · [原电脑补拍说明](V11_ISSUE1_CAPTURE.md) | 用哪台接收电脑、哪种协议、哪组标定？开发组与盲测是否隔离？ |

## 按症状找证据

| 现象 | 对照材料 | 阅读重点 |
|---|---|---|
| PC 卡顿或画面断续 | [收包对照](reports/transport/V13_RECEIVER.md) · [发送时序](reports/transport/V13_TX_TIMING.md) | 同一时间窗核对采集、整帧、呈现和测量次数 |
| 移走箱子还有读数 | [跟踪与撤销](reports/README.md#自动建模与跟踪) · [固定机位测量](reports/motion/V11_VERIFIED_DESK.md) | 旧结果何时失效，换箱后是否重新获取几何证据 |
| 误把印刷线当成后沿 | [后沿与折边](reports/optics/V11_ROOF_PROJECTION.md) · [双目轮廓](reports/optics/V13_SILHOUETTE.md) | 两眼是否都支持该条边，Q6 是否存在相应的深度变化 |
| 点云与尺量有偏差 | [光学误差审查](reports/geometry/V13_OPTICAL_AUDIT.md) · [地面参照](reports/measurement/V13_GROUND.md) | 把标定、地面、视差和轮廓误差分开看，保留拒测与反例 |
| 硬件点云与回放功能不同 | [E99 片上 XYZ](reports/board/V12_HW_XYZ.md) · [可见面核验](reports/measurement/V13_SURFACE_POINTS.md) | E97 回放不提供 E99 的片上坐标通道 |

## 验证工具

| 范围 | 目录与说明 |
|---|---|
| 当前工作站与板级联调 | [V11 验证工具](../verification/v11_verify/README.md) · [独立 HDMI 试验](../verification/v11_verify/hdmi_guard_notes.md) |
| 标定和整机演化 | [V10](../verification/v10_verify/) · [V9](../verification/v9_verify/) · [V8](../verification/v8_verify/) · [V7](../verification/v7_verify/) |
| 算法内核与旧版回归 | [V6.1](../verification/v61_verify/) · [V6](../verification/v6_verify/) · [V5 验证](../verification/v5_verify/) · [V5 复核](../verification/v5_audit/) · [V4](../verification/v4_audit/) |
| 早期评审 | [原始评审](../verification/arch_review/FINAL_REVIEW.md) · [当时的证据目录](../verification/arch_review/) |

## 为什么还有报告留在顶层

当前操作手册和阶段总结使用固定链接。另有部分报告由脚本按文件名读取、生成或逐字校验，保留其路径及必要的原文。**旧报告中标为“本机”的路径只在留有当次结果的电脑上可用**，尤其是 `.sim_out/`、本机实拍结果和采集审核。缺少原始证据时只能引用历史结论。独立的报告已汇入[八个专题](reports/README.md)。

<details>
<summary>早期计划、基准与固定路径报告</summary>

- 早期设计约定见 [PROJECT_GOALS](PROJECT_GOALS.md) 和 [PROJECT_PLAN](PROJECT_PLAN.md)。部分早期位宽、节拍和目录已变化，应核对具体版本。
- 历史算法与板测见 [仿真基准](BENCHMARK_REPORT.md)、[V5 性能计划](OMNISTEREO_V5_PERF_PLAN.md)、[V6 评审](OMNISTEREO_V6_ARCH_REVIEW.md)、[V6 证据](V6_SPRINT_EVIDENCE.md)、[V7 外部评测](V7_EXTERNAL_AND_REAL_BENCHMARK.md)、[V8 联调](OMNISTEREO_V8_BRINGUP.md)及[早期采集安排](OV5640_REAL_CAPTURE_NEXT.md)。
- V9 硬件见 [内核](V9_SILICON_EVIDENCE.md)、[板级接口](V9_BOARD_IO_REVIEW.md)、[LIVE](V9_BOARD_LIVE.md)、[GbE](V9_BOARD_GBE.md)和[整机集成](V9_BOARD_INTEGRATION.md)。
- V9 模式见 [OSV8 采图](V9_NATIVE_PREVIEW.md)、[OSV9 深度](V9_DEPTH_PIPELINE.md)和[OSC9 整机](V9_CONTEST_STATION.md)。
- V9 实验见 [开发集](V9_DEVELOPMENT_BENCHMARK.md)、[几何迁移](V9_GEOMETRY_TRANSFER.md)、[支撑面](V9_SUPPORT_TRANSFER.md)和[跨环境复核](V9_DOT_RESULTS.md)。

</details>

<details>
<summary>哪些旧证据需要原机才能查阅</summary>

整理时按 Git 中的实际文件逐条检查。下表统计的是页面上指向本机材料的链接出现次数，同一文件可能出现多次。为保留旧版报告生成和内容校验行为，这些文件没有重写。若其他电脑打开下列链接出现 404，请核对原批次记录是否可用，不要补传原始数据或把缺失项计为通过。

| 固定报告 | 引用次数 | 依赖的本机材料 |
|---|---:|---|
| [V7 外部与实拍评测](V7_EXTERNAL_AND_REAL_BENCHMARK.md) | 13 | `board_test_kit/results_v7/` 及当时的采集审核报告 |
| [V9 板级整合](V9_BOARD_INTEGRATION.md) | 8 | `board_test_kit/results_v7/`、`.sim_out/v9/` |
| [V9 深度](V9_DEPTH_PIPELINE.md) | 6 | `.sim_out/v9/` |
| [V9 跨环境核对](V9_DOT_RESULTS.md) | 1 | `board_test_kit/results_v8/` |
| [V9 几何迁移](V9_GEOMETRY_TRANSFER.md) | 1 | `.sim_out/v9/` |
| [V9 双目预览](V9_NATIVE_PREVIEW.md) | 15 | `.sim_out/v9/` |
| [V9 时序证据](V9_SILICON_EVIDENCE.md) | 3 | `.sim_out/pds_v9/`、`.sim_out/v9/` |

</details>
