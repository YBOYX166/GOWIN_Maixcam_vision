# V20 八帧精测的并行几何求解

## 结论与使用范围

建议把 `LookaheadStation` 放进同机网页的对照组。原三姿态几何计算合计 **7.472 秒**，当前同一组输入合计 **4.559 秒，减少 39.0%**。加上提交、复制、校验和取回结果，总计 4.757 秒。三姿态 24 个完整曝光的主结果、7 个候选、像素投影探针和去掉耗时后的审计记录逐项一致。另有 8 帧空场，两版都拒绝算出纸箱。

这是合成双目输入经 Verilator 产生的硬件视差，用本机原版求解器与并行版做的软件对照。没有重跑 RTL，没有接板、摄像头、物理网络或浏览器，没有使用盲测或个人照片。**表中毫秒值仅代表历史帧到齐后的处理，不能等同于触发到建模完成、实际测量精度或网页刷新率。**

| center_near 姿态 | 原算法几何 ms | 并行几何 ms | 并行含邮箱及复验 ms | 候选数 | 三进程峰值保守加总 MiB |
|---|---:|---:|---:|---:|---:|
| 00 | 2034.67 | 1538.73 | 1615.00 | 1 | 678.20 |
| 01 | 2756.13 | 1452.35 | 1509.49 | 3 | 679.44 |
| 02 | 2681.30 | 1568.15 | 1632.65 | 3 | 678.05 |
| 12，空场 | 938.08 | 575.03 | 630.13 | 0 | 656.67 |

每组只在同一进程中先运行一次 `branch.candidates`，再用完全相同的曝光走一次并行版。两项都不计冷启动，同机有其他构建，尚未做随机交替的多轮统计。保守峰值将三进程各自峰值直接相加，重复计入同一物理映射。单次有箱组的两名工作进程 CPU 时间合计约 3.16～3.31 秒，因此网页同时运行时仍须检查耗电、温度和调度争用。未从以上数字推算全链路 FPS。

## 为什么不能凭实时图提前解锁精测

[板级仲裁](V20_HD_INTEGRATION.md)先录 8 次双目曝光，保留逐帧证据，随后每个 LIVE 周期最多回放 192 个 STILL 包。8 × 5040 ÷ 192 要 210 个周期，在 41.6226 Hz 下，回放本身就约 5.045 秒。录制和回放加起来约 5.238 秒，另有设备、接收、复核及调度时间。[节拍测试](V20_CADENCE.md)说明了各个计时点。

[FPGA 打包](../hardware/pds_board_vga64/contest_v20/osh4_stream_v20.v)保留 Q6、置信字节第 7、4、1 位和左校正图高 4 位。普通可信位能从 LIVE 得到。进一步看 [ZNCC 控制逻辑](../hardware/fpga_core/zncc11_refine_v6.v)，本版能精化时必然通过纹理检查，所以第 7 位成立时，第 6 位也应成立。该关系可以用于下一步提名试验，仍须用回传原字节逐项核实。现行算法所需的两眼校正图 8 位边缘和两眼原图静止检查都无法从 LIVE 完整恢复。此次不缓存历史 LIVE 图像，不用 4 位预览补左右眼，也不在最后一次 STILL 校验前输出任何测量。

在一个带剖析的姿态里，原来耗时 4.276 秒。三次重复平面拟合约 419 ms，三次静止检查约 237 ms，五次时序证据约 179 ms。顶面提名和立墙提名各约 800 ms，上盖拟合约 542 ms，独立轮廓拟合与复核又接近一秒。这些时间来自另一轮 CPU 采样，包含嵌套调用。它们说明只提前做深度投票很难解决主要等待，优先共享完整证据并行计算收益更大。

## 已落实的计算与失效边界

- [graph.py](../software/host_pc/geometry_v11/v20/lookahead/graph.py) 只接受一批只读的 8 个原始 STILL。检查双眼重复、移动、完整形状和 720p 标定，分全窗口与前后半窗口做原位投票，复核实测地面。以上只计算一次。缺地面或预处理数值失败，回到原 `resection.branch.candidates`，保留原无地面策略与全部拒测条件。
- [parallel.py](../software/host_pc/geometry_v11/v20/lookahead/parallel.py) 在采集开始前创建两个常驻计算进程。主进程内部将顶面和立墙提名分开做，副进程同时拟合独立外轮廓及上盖。每个求解进程最多增加一个工作线程。共用 51,609,600 字节原始曝光窗口和 13,824,000 字节只读证据。没有将 720p 图像通过 Python 管道序列化。
- 副进程可提前算候选，主进程按原来的 primary、independent、surface 顺序审议。必须通过原准入、遮挡、上方空间、独立半窗、当前 Q6 和边缘复核，不根据完成先后改变获选框。没有通过原入选条件的支路即使先算完也不参与选择。单进程 `candidates` 的立墙投票可复用，双进程版各自独立计算立墙投票，不复制该中间列表。
- 收包仍由 [CompiledDuplex](V20_INTERLEAVE.md) 和 [Join](../software/host_pc/geometry_v11/v20/link.py) 校验。八个真实 LIVE 逐一关联全精度回传，核对时间、全帧及重打包 CRC、失效数、相机和配置。两个计算进程在处理前后分别检查原始载荷 CRC。主副之间的回执还绑定作业序号、连续段、标定数值、逐曝光身份、原始 CRC、提交拍数、接收时间及中间证据 CRC。空洞、失序、错组、主副回执不符一律不能通过。
- 不允许因副进程慢或失效就只采用主进程结论。进程错误截断收集段并清空当前结果和历史关联后抛出，由调用者释放并重建。原先的 120 ms 失效、激活边界、三次连续独立 LIVE 确认和多姿态组合仍归 [Station](../software/host_pc/geometry_v11/v20/link.py) 与 [DeferredJoint](../software/host_pc/geometry_v11/v20/cadence/merge.py) 管理。处于异步计算期间的上一张框不能成为新确认。

## 可选接入

在独立测试程序中使用以下构造器替代 `IsolatedStation`。必须沿用已经核准的绑定、实际标定和原处理循环，子进程从受 `if __name__ == "__main__"` 保护的入口启动。设置 OpenBLAS、OMP、MKL 和 OpenCV 仅在本次试验进程内单线程运行，避免嵌套抢占。测完用 `station.close()` 释放。

```python
from geometry_v11.v20.lookahead import LookaheadStation

station = LookaheadStation(
    binding, s.camera, calibrated_id=binding.calib_id,
    solver="panel", defer_joint=True,
)
# 原有 station.accept / station.expire / station.begin_turns 等继续使用
# 在对照报告中保留 list(station.fit_history) 并将 lookahead 目录纳入源码摘要
```

`fit_history` 的 `prepare_ms` 是主进程共用静止检查、时序证据和地面拟合。`secondary_ms` 是独立轮廓及上盖的并发时间，已经计入 `fit_ms`，不能重复相加。`total_ms` 从接收侧提交算起，包含排队、复制、验证、拟合、回执。这个构造器与原 `IsolatedStation` 一样只是计算部件，不直接授予设备或物理标定资格。设备接入仍要先经过 `LiveStream.verified` 的安装回执和会话检查。

## 复现与升级条件

从仓库根目录使用已校验的本地 Windows x64 几何库和既有合成工程 `.sim_out/v20/optical/center_near`。几何库见 [HD 计量环境](V20_HD_GEOMETRY.md)。下面的构建命令用于初始化本机收包扩展，不编译 FPGA。

```powershell
python -B -X utf8 -c "import sys; sys.path.insert(0,'software/host_pc'); from geometry_v11.v20.interleave import build_accel; print(build_accel())"
python -B -X utf8 verification/v20_verify/lookahead/test_guards.py -v
foreach ($view in 0,1,2,12) {
    python -B -X utf8 verification/v20_verify/lookahead/differential.py $view
    if ($LASTEXITCODE -ne 0) { throw "view $view failed" }
}
```

[18 项故障短测](../verification/v20_verify/lookahead/test_guards.py)覆盖缺包造成的缺帧、重发、跨段、回绕、关联 CRC、回执错配、超时、进程错误撤销、原图重复及共享布局。逐包错误与合法包内重排由 [19 项收包测试](V20_INTERLEAVE.md)单独覆盖。

[差分程序](../verification/v20_verify/lookahead/differential.py)只读已有的合成 RTL 产物。校验输入、仿真器、图像、Q6 和事件摘要，分开打包解码，对照所有候选的几何值、顺序、主框、剔除耗时字段后的审计、稀疏 Q6 复核探针的每个数组。时间戳为本地已缓冲包的逻辑单测时间，不计算包速。程序读取工作进程的未发布结果，并注入超时检查不会恢复旧候选。未送后续独立 LIVE，不声称已经获得最终多视角确认。

| 视角 | 输入回执 SHA-256 前 16 位 | 全候选摘要前 16 位 |
|---|---|---|
| 00 | `f8b7e1706a4e031c` | `9c2d5966a0c2f603` |
| 01 | `8ca4e5fb9a36173d` | `78a6a2fc53a41a7c` |
| 02 | `78e066b2b025b2ee` | `81f1769c9ac23f0d` |
| 12 | `903a232678988977` | `4f53cda18c2baa0c` |

当前为可选分支，复用现有运算并单独编排决策顺序。上游 `hd`、`continuous`、`envelope`、`roof`、`joint_turns` 或 `resection.branch` 的准入条件变化后，需要重做差分，不能默认它们会自动同步。升为默认前还需在同一网页回环下验证 2,500 个新帧不遗漏、最差 1 / 5 / 10 秒分别达到 40 / 200 / 400、三组触发到确认缩短、空场十帧全撤销、完整来源与所有候选不变。当前代码不修改任何默认配置。
