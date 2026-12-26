# Dim42 低光候选的离线构建和核验

后续已有一份候选完成布线、SRAM 下载、双眼逐帧读回和网页测量，见[实板记录](V19_DIM42_LIVE.md)。

**两份独立候选都通过了布线前核查。** 本文记录[相机调档](V19_DIM42.md)完成后的输入核验。两份工程均按下述限定条件复用原 Guard42 合成曝光 84 次，新完整曝光仿真数为 0。短测和离线输入核验不能证明新板时序、传感器画质或持续交付帧率。

## 改动与回退

[独立构建入口](../verification/v19_verify/board19_dim42_stage.py)从原 OSR2 Guard42 的 67 份输入重新计算映射，并核对回退位流、资格回执和源清单。[相机变换](../verification/v19_verify/dim42_source.py)只修改 `contest_path_v9.v` 中的测光器和 `ov5640_dual_init_sync.v` 中 `S_DONE` 的运行期命令接纳条件。另有 `depth_profile.vh` 两个内存初始化路径改指新目录，反向替换后必须与原文件逐字节相同。

- 原增益阶梯仍在 248 封顶。双眼连续偏暗、曝光已达 15,680 Q4 即 980 行、当前增益为 248 时，测光器可发出 372 的单步请求。亮场回落先从 372 返回 248。两种跨档命令都要求当前和目标快门为 15,680。启动夹紧仍为 248，VTS 优先级保持不变。
- 保留 VGA、D96、E99、OSR2 v4、Q6、每包 240 像素、每帧 1,280 包、12,792 个 XYZ8 槽、原七字节像素 CRC 和末包证书。发送仍为每 2,160 拍一个常规时隙，32 槽队列在 26 槽进入应急排空。两个摄像头、网络、HDMI 和 UART 的顶层文件及物理约束均保持原样。
- 旧版工程 `osr2_guard42_20261226_124022_957014_s1` 可独立复核。其位流和资格摘要分别为 `820ce4dcaca7a81c92c392f0e388e9949df89ee6c506703bad35f382ed2f4fb3` 与 `b597513656d61127735ece009595f7f52eac0c460b94ad8cd8e96a7ef339dc13`。新工程不会改写旧工程或切换默认接收器。

## 新执行的检查

[交接与等价检查](../verification/v19_verify/board19_dim42_logic.py)保留完整板级 RTL，Icarus 展开全部 62 个 Verilog 单元，未出现诊断。厂商原语使用原封存桩模型。短测加速了上电等待和测光统计，直接设置已完成的感兴趣区采样数与亮度和，未驱动测光决定、增益请求输出、VTS 仲裁结果或放行结果。196 个时钟沿覆盖了 84 组简化的测光提交状态、6 次曝光交接和 1 次 VTS 抢占。这些状态不能计入完整像素帧。

| 项目 | 结果与限制 |
|---|---|
| 常规光、单眼暗和双眼暗 | 原曝光上升、普通增益封顶、双眼暗升至 372、372 保持、亮场回退至 248 再至 186 均符合预期。单眼卡在阈值 60 时不升档 |
| 故障与互斥 | 少 1 个采样或取消均清除连续偏暗计数。待交接时 VTS 抢占，错误标志阻止调光和放行。启动故障拉低两路复位，复位后可恢复 |
| 原 DVP 固定边界 | Yosys 比较原版和候选测光器，保留高光检测。同步复位后首个活动拍的 SAT 基例通过，组合检查和一步归纳合计 558 个等价点全部通过 |
| 旧上限反例 | 把两端固定到 15,680 和 248 后，复位后输出比较能找到 SAT 反例，557 个等价点通过，唯一未能证明的是 `grow`。该用例用于验证比较器能辨认新增分支 |
| [独立 SCCB 引脚试验](../verification/v19_verify/dim42_check.py) | 11 个场景全部通过，含原版对照、候选、左右读回失败、瞬时错误恢复、快门、模式、翻转、NACK、超时和 VTS。候选正常序列为 372、248、186、248、372 |

SCCB 试验使用合成从机和加速时间参数。[回执核验](../verification/v19_verify/board19_dim42_evidence.py)将候选的两处初始化路径还原后，逐一比对全部 67 个输入、测试脚本、从机模型、派生夹具、编译器和每个场景的完整事件记录。单靠脚本返回码或孤立的 PASS 行无法通过。

## 为什么允许复用原 84 帧

原 `tb_dvp_v11` 明确将 `exp_q4` 固定为 4096，`gain_q4` 固定为 32，并在相机初始化完成处注入信号。该夹具没有例化运行期 SCCB 控制器。变更的测光器在这一固定条件下已通过独立等价检查，`contest_path_v9` 的测光器定义以前的内容、原顶层、驱动、像素数据路径与发送器均未改变。核验入口检查原始源码、生成模型、驱动、合成时序及报文摘要。只要条件、脚本、模型、工具或记录发生偏移，就拒绝沿用输入回执。

| 原 Guard42 合成证据 | 有效曝光 | 拒绝 | 扫描 | 报文 |
|---|---:|---:|---:|---:|
| 8 个短场景 | 34 | 6 | 55 | 46,427 |
| 连续场景 | 50 | 0 | 71 | 64,000 |
| 合计 | 84 | 6 | 126 | 110,427 |

短场景的报文数包含坏行中止前送出的前缀，不能将前缀记成完整帧。复用的连续场景中首个完整计数窗为 42，最大 FIFO 在用槽为 24。复用范围仅涵盖上述固定条件。不能从中推断真实传感器升至 372 后的画质、放行中断时长、恢复时刻或主机帧率。

原启动证明限于未改变的上电、ROM、时钟和唤醒流程，原总线时序扫掠限于未改变的 I²C 主控和 PHY。保留原 VTS、UART、计数回绕、DDR、HDMI 和完整 MAC 的数字证据。新的运行期调光与错误处理由本轮交接和独立 SCCB 试验覆盖。

## 本机回执

以下文件位于 `.sim_out/v19/`。程序只在新目录创建文件，已封存的文件不能原位刷新。下表前两项属于第一份工程 `dim42_20261226_213208_667583_s1`，它在综合中途退出，没有合格位流。不得复用该目录签发放行。

| 文件或独立运行 | SHA-256 |
|---|---|
| 候选 `assembly.json` | `c6f1d98bdea13012813d73dec89c1751519c0770e7e598642f23dd179679e5ce` |
| 候选 `tools.json` | `01a10942d87a9b645dfc492ee3e75d341a53e2c9431a18f9255df3a2826274e7` |
| `board19_dim42_logic_20261226_213208_667583_s1/logic.json` | `36390c0915100631479993767c47bf0f2d2ca79daa56d86ec1da82a057a4cdef` |
| `dim42_20261226_213048_954703/report.json` | `5bc32dee964ab1fd64e8b20e7f2a2d62e4bb4f1c5d5edea66a58bb32adc5201e` |
| `board19_dim42_receipts_20261226_213208_667583_s1/inputs.json` | `6467ce393a4d1885779a347eb9c7d82a381221b4a743f8ad9fa330e218123ce9` |

在第二份工程 `dim42_20261226_214117_146808_s1` 中重建源码，重新完成逻辑、回退和输入核验。脚本和 11 项 SCCB 证据相同，工程内的校准文件路径和工程身份各自独立。第二份 `logic.json` 和 `inputs.json` 的 SHA-256 分别为 `4da726523166d997636c119d8a24dd435d5760521d294b825b8619c1ba00a784` 和 `d1be3b2f081f6cda9494b17b4ff6a246be0d5b23b6d823f0a044e8be0b42acdb`。

## 分阶段命令

从 Windows 工程根目录执行。已有本次候选时，直接运行下面两条复核命令。`-CheckOnly` 会重新调用 [gate](../verification/v19_verify/board19_dim42_gate.py) 的 `--preflight`，不会启动 PDS。

```powershell
$v = 'verification/v19_verify'
$r = 'dim42_20261226_214117_146808_s1'
python -s -B -X utf8 "$v/board19_dim42_stage.py" --verify $r
if ($LASTEXITCODE -ne 0) { throw 'Dim42 工程复核失败' }
& "$v/route_dim42.ps1" -Run $r -CheckOnly
```

创建另一个独立实验时，按下列顺序执行。`--simulate` 负责短测和形式检查，`--seal-inputs` 在编译前绑定指定的 SCCB 回执。二者也可合并为 `--simulate --sccb $cam`。如更新相机变换或试验夹具，先独立运行 `dim42_check.py`，使用新回执名并重新审查受影响的锁定值。

```powershell
$v = 'verification/v19_verify'
$cam = 'dim42_20261226_213048_954703'
$r = python -s -B -X utf8 "$v/board19_dim42_stage.py" --stage 1
if ($LASTEXITCODE -ne 0) { throw '创建失败' }
Write-Output $r
python -s -B -X utf8 -u "$v/board19_dim42_gate.py" $r --simulate
if ($LASTEXITCODE -ne 0) { throw '短测失败' }
python -s -B -X utf8 -u "$v/board19_dim42_gate.py" $r --seal-inputs --sccb $cam
if ($LASTEXITCODE -ne 0) { throw '输入签核失败' }
& "$v/route_dim42.ps1" -Run $r -CheckOnly
```

下列阶段需要另行安排真实构建。[布线脚本](../verification/v19_verify/route_dim42.ps1)只在 `-Build` 下启动 PDS，固定种子 1。已有构建记录的目录不能重用。脚本在构建前后复核输入，保留一次性标记、状态与编译日志。

```powershell
& "$v/route_dim42.ps1" -Run $r -Build
if ($LASTEXITCODE -ne 0) { throw 'Dim42 实现失败' }
python -s -B -X utf8 "$v/board19_dim42_gate.py" $r --seal
if ($LASTEXITCODE -ne 0) { throw '时序或位流签核失败' }
python -s -B -X utf8 "$v/board19_dim42_gate.py" $r --inspect
if ($LASTEXITCODE -ne 0) { throw '资格复核失败' }
```

[实现核验](../verification/v19_verify/board19_dim42_sta.py)要求新位流及两处变更模块的映射均异于回退版。检查五个时钟的 30 项内部约束、8 项异步复位、80 个管脚、34 个 DDR 输出、双目和网口 Gray 同步链、484 个动态证书位、开漏与复位网络、PLL 位置、资源上限、OSR2 与 XYZ10 层次，以及原布线约束作用范围。板外检查从本轮时序表重新提取采样边界。`external_pass` 固定为 `null`，合成边界用例没有实测放行权。

`gate.qualify(run)` 仅在位流资格回执已存在后使用，调用方须先提供当前直连适配器信息。函数在复核前后比对适配器、已签回退帧头和候选封装。不查询设备、不加载 SRAM 或写入 Flash。返回的 `bit` 是候选工程内的相对路径，调用方须在 `.sim_out/v19/<run>` 下规范化，检查路径归属、文件名、位流与回执摘要。成功时仍保留 `programmed=False`、`verified_on_board=False`、`reused_exposures=84` 和 `new_full_exposures=0`。
