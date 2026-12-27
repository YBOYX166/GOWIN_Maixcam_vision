# V19 工作站、硬件和几何验收

[项目首页](../../README.md) · [当前进展](../../docs/V19_PROGRESS.md) · [实拍精度](../../docs/V19_PRECISION.md) · [接收与显示](../../docs/V19_CHAIN.md) · [硬件](../../docs/V19_SILICON.md)

先选能回答当前问题的试验。仓库包含工程与测试代码，原工位的标定、图片和上板凭证单独保管。以下 PowerShell 命令从仓库根目录执行。命令中 `$v` 指本目录，`$pred` 和 `$score` 用本轮实际打印的文件名。

|要回答的问题|运行入口|能证明什么|
|---|---|---|
|哪个建模方法适合静置按钮|[分支预测](duel_run.py)、[独立计分](duel_score.py)、[只读汇总](duel_table.py)、[接口检查](action_export.py)、[报告及命令](../../docs/V19_REAL_GEOMETRY_SELECTION.md)|27 组 E97 实拍的覆盖、误差和退化。多视角与复测实验另行报告|
|安装和路径是否齐全|[检查](../check_layout.py)、[本机库](../v11_verify/prepare_station.py)|项目入口、相机绑定清单、可加载的本机计算库|
|不接板能否跑完运动和静止|[运动回放](exercise_motion.py)、[软件链路](exercise_chain.py)|已知解析场景的首建、移动跟随、重测和撤销，不计入真板成绩|
|开启加速会不会改变尺寸|[同一曝光两份结果](fast_track_compare.py)、[核对说明](../../docs/V19_TRACK_SPEED.md)|对照移动与停稳判断、单眼篡改、遮挡和已知开发帧，同时记录线程周期和尾延迟|
|第一组静置能否更快出模型|[数值边界](cold_checks.py)、[逐组对照](cold_compare.py)、[首建报告](../../docs/V19_COLD.md)|独立加速两路候选，复核全部输出与拒绝原因。计时从八帧已收齐算起|
|同样的纸箱是否量得更准|[预测](precision_benchmark.py) → [独立评分](precision_score.py) → [展示](select_review.py)|只读 E97 开发曝光，比较各方法。没有未知物体泛化结论|
|板上电路送来的内容是否一致|[像素与点云](test_routed_rx.py)、[实板校验](prove_live.py)|前者送仿真包，后者逐帧核对专用网口和 COM9。两条链路要分开记录|
|低光时危险票是否有几何支持|[独立仿真](light_guard_check.py)、[五区光度旁路](../../docs/V19_LIGHT_GUARD.md)|原始危险等级和观测未知可同时存在。新逻辑只在仿真中运行，原板上证书保持不变|
|网页实际每秒出现多少个新帧|[独立客户端](present.cjs)、[对账](verify_chain.py)|按相机帧号、FPGA 时标和 CRC 去重，报最差连续十秒、停顿、板端计数与网卡统计|

## 1　换机与无板自测

参见[依赖和目录](../../software/README.md)。运行合成链路使用原生库。浏览器回归还需要本机已安装的 Node.js、可解析的 Playwright 和 Edge。测试开独立无头进程，不控制当前桌面。可选安装 Python `lz4`，只压缩合成输入在内存里的表示，缺失时要留更多可用内存。

~~~powershell
$v = "verification/v19_verify"
.\OmniStereo.cmd check
.\OmniStereo.cmd prepare
.\OmniStereo.cmd --dry-run
python -s -B -X utf8 "$v/test_station_selection.py"
python -s -B -X utf8 "$v/test_timing.py"
python -s -B -X utf8 "$v/test_wire_watch.py"
python -s -B -X utf8 "$v/test_terminal_wake.py"
python -s -B -X utf8 "$v/test_fragment_gaps.py"
python -s -B -X utf8 "$v/light_guard_check.py"
python -s -B -X utf8 "$v/test_compact.py"
python -s -B -X utf8 "$v/test_envelope.py"
python -s -B -X utf8 "$v/test_receiver_restart.py"
python -s -B -X utf8 "$v/test_track_motion.py"
python -s -B -X utf8 "$v/test_track_geometry.py"
python -s -B -X utf8 "$v/exercise_chain.py" --mode OSR2 --refine refine
node -p "typeof require('playwright').chromium.launch"
node verification/v11_verify/test_location_proof.cjs --xyz --pose --pipeline --motion --repeat
python -s -B -X utf8 "$v/exercise_motion.py"
~~~

`test_receiver_restart` 通过本机回环端口分别触发 IOCP 队列满、模拟套接字缓冲不足。预期只接收完整帧 20 和 22，帧 21 前后两段不能拼接。合成回放按一个物体的静止、平移、停稳、遮挡、搬走、放回和单眼异常顺序生成 491 个独立曝光。查看 `schedule_valid` 和 `wrong_models`，再看首建、撤销、平移姿态数与三个固定静止段的计量速率。程序执行成功本身不会把挑战线置为通过。

## 2　原工位复核开发组

仅当 27 组开发档案完整、标定和计算库均匹配时运行。求解器只读图像、原生视差、可信度和标定。它不读取卷尺记录、箱号、摆位类别或档位。先生成只增不改的预测和 SHA-256，再由另一进程读取独立标签。未提供数据的工位不能自行用生成场景替换。严禁把封存盲测接入以下入口。

~~~powershell
$v = "verification/v19_verify"
python -s -B -X utf8 "$v/precision_benchmark.py" --reference
$pred = Read-Host "粘贴上一步 precision_predictions_ 开头的 json 文件名"
python -s -B -X utf8 "$v/precision_score.py" $pred
$score = Read-Host "粘贴本次 precision_scores_ 开头的 json 文件名"
python -s -B -X utf8 "$v/select_review.py" $pred $score
~~~

只检查时到此停止。确需切换展示，先退出旧回放进程，再执行下列命令。选择器会重新校验全部 27 组、同源性与误差。原始模型和历史打分仍保留。

~~~powershell
python -s -B -X utf8 "$v/select_review.py" $pred $score --activate
python -s -B -X utf8 "$v/test_review.py"
.\OmniStereo.cmd review
~~~

`compare_decisions.py` 依次接收老预测、老评分、新预测、新评分四个文件名，用于核查等价优化。算法实质变化应保留 A/B 的差异。8 帧静态录制没有后续新曝光，不能拿它证明跟随速度。

## 3　实板与副屏

已选定并通过接收凭证核实的 E99 42 帧 OSR2 Guard、DIM42、OSR3 Guard，运行 `OmniStereo.cmd live` 会直接看到深度图与原生点云。三边没有充分证据时只显示已测的两个面。按提示让窄面更清楚，或抬高整副双摄俯看箱顶，保持两眼都能看到四周。屏上的像素宽度只用于摆位。

如需对照旧版单路显示，运行 `pwsh -NoProfile -File verification/v19_verify/station.ps1 -Basic`。用 `-Enhanced` 可要求必须具备增强显示资格，不能和 `-Basic` 同时用。其他档位保持原始入口。CPU 范围仅对本次进程生效，本机帧率复核的例子见[实测记录](../../docs/V19_CHAIN.md)。

保持两镜头相对位置固定。PG200 的 HDMI OUT 单独接显示器，电脑通过直连千兆网接收数据，通过 COM9 读取诊断。副屏无需电脑转发。板上 HDMI 扫描次数与双摄实际更新次数分别统计。屏幕的亮度、左右画面是否同步跟手、是否闪黑，仍需现场观察。

同一时刻只开一个网口接收程序。换网卡后重新生成匹配的工程与凭证。确认线材、同一工位和当前固件后，在下列入口中按任务选用。

|操作|用途与保护|
|---|---|
|`.\OmniStereo.cmd live`|打开现场页面。V19 工位按本地选择载入。校验失败会停止。未配置 V19 的工位仍使用原入口。|
|`.\OmniStereo.cmd confirm`|已有上板记录且只改了接收代码时，重验当前板上程序和完整帧，耗时约 20 秒另加工程核查。不会下载。|
|`.\OmniStereo.cmd bench`|启动独立接收器和无头页面做 60 秒短测，不保存图像。退出码非零时先看记录。|
|`.\OmniStereo.cmd restore`|仅限同一工位恢复已经核验的 SRAM。需手动确认，会中断画面。不写 Flash。不能用来选择陌生位流。|

连续测试前退出工作站与串口监视器。建议先在无综合负载时跑一轮，再单独记录压力环境。

~~~powershell
pwsh.exe -NoProfile -File verification/v19_verify/station.ps1 -Bench -Seconds 600
pwsh.exe -NoProfile -File verification/v19_verify/station.ps1 -Bench -Seconds 60 -View depth-xyz
~~~

`-View depth-xyz` 同时显示深度和 FPGA 输出的 XYZ。`depth-full` 用全场 Q6 隔行隔列取点。`xyz` 和 `full` 分别只显示上述三维视图。要求每次绘出的点云与曝光编号、CRC 一致，点数为空时不计入点云速率。

按任意连续十秒检查整帧、分析和浏览器，三者各至少 300 个不同帧，挑战线为 400。还要求串口凭证、板端更新与接收帧一致。发生进程间丢帧、套接字重开或接收恢复时单列失败。无目标时不能把视觉帧速当作三边更新率。

## 4　证据与交接

* `.sim_out/v19/` 下的 `chain_*.json`、`wire_*.json`、`panel_*.json` 记录整机、网卡和串口。用 `link_diagnosis.py` 加本地 `chain_*.json` 文件名，分别检查发生驱动丢包、未发生丢包的采样段及 CPU 占用区间。
* [停顿复核](cadence_audit.py)逐次核对新帧标识、64 位时标回绕与接收、分析、绘制数量，给出最长一次的跳帧阶段和三段耗时变化量。先跑 `python -s -B -X utf8 verification/v19_verify/test_cadence_audit.py`。指定链路记录后可离线重算，例如 `python -s -B -X utf8 verification/v19_verify/link_diagnosis.py chain_20261226_194224_271730.json`。需要同一台工位上原始摘要、跟踪和计数文件，缺失时停止。诊断只覆盖首尾绘制之间，正式达标判定仍看完整定时窗口。
* `board_test_kit/results_v11/` 保存原工位记录、上板清单与测量摘要。工程绑定不能跨电脑复制后直接上板。不要提交实拍、可识别信息、板卡地址或私有凭证。
* 交接记录包含提交号、协议和位流摘要、工作模式、采样时长、各环节平均值与最差窗口、失败原因、现场是否见到箱子以及下一步。新代码提交前在 [CHANGELOG](../../CHANGELOG.md) 写明影响、复验和限制。
