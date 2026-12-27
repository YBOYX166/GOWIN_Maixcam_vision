# V20 原生双目标定与 warp32 安装核验

**当前完成了离线闭环，未连接板卡、未拍实物、未写入任何生产标定。** 20 个合成姿态中有 4 个留作独立核验。它们经过原生 Q4 格网校正后，左右角点垂直误差 P95 为 0.095 px。另用实际 RTL 逐点比对了整帧双眼坐标、亮度和有效掩码，差异均为 0。真实镜头畸变、远距尺寸误差和持续帧率仍需上板测量。

## 下一次现场需要准备什么

1. 固定同一对 OV5640、焦距、左右眼接线和支架。先核对 1280 × 720 原生传感器窗口、曝光、左右顺序和预定固件。标定和后续测量使用同一传感器模式。
2. 下载 [A4 横向棋盘](../verification/v20_verify/calibration/target_A4_24mm.svg)，平整打印，选实际大小或 100%。黑白区为 10 × 7 格，内部 9 × 6 个交点。用尺量黑白区外沿到外沿的总宽和总高，单位毫米，纸边和圆点都不计。模板标称 240 × 168 mm，输入实际读数。两方向格距需在 12～35 mm，差异 ≤0.5%。
3. 镜头看过去，左上角是黑格，上方有一个黑圆点。旧版纯棋盘上下镜像后仍可得到整齐角点，重投影误差也可能很小。新流程用这一枚圆点确定方向。现有标准 24 mm 棋盘若左上为黑格，可在白边加直径 8.4 mm 的黑圆点，圆心在黑白区左边缘右方 12 mm、上边缘上方 11.04 mm。iPad 可直接显示 SVG，固定横屏、缩放和亮度，再量实际尺寸。
4. 两眼都要看见全部黑白格、圆点和周围白边。小格投影至少 12 px，棋盘横放。只移动棋盘，左右、上下分别倾斜约 15°～25°，加上近远变化。现场无人入镜，每次摆稳后再确认。程序不保存原图。
5. 收齐 20 个**不同姿态**。一次确认仅请求一个姿态的 8 对原生图。第 5、10、15、20 组预留给核验。其余 16 组在两眼中均需覆盖中央和四角，至少占 7/9 区，全部交点横纵跨度各 ≥68%，最大与最小表观宽度比 ≥1.30。程序逐组提示位置，并分别显示左右眼拟合组覆盖率。九宫格分界为宽高的 40% 和 60%。

每个姿态是一次独立观测。8 对静止曝光只用来消除角点抖动，不能当作 8 个姿态。留出组坐标不会参与内参、外参、裁切、输出焦距或格网选择。任何位置取景不完整、桌面震动或接口校验失败，本次都会停止，未保存的组号可重新开始。完成后若核验失败，保留失败证据，另起新批次，禁止用这 4 组反调参数。

## 现场操作

命令从仓库根目录执行。PowerShell 先做离线准备。工作机需有 Python、NumPy、OpenCV、Win64 MinGW。构建只写本地 DLL 缓存，可复用已校验的构建。

```powershell
$env:PYTHONPATH = (Resolve-Path software/host_pc).Path
python -B -X utf8 -c "from geometry_v11 import queued_reader as q; from geometry_v11.v20 import wire_native as w; print(q.build('iocp'), w.build())"
python -B -X utf8 -m geometry_v11.v20.calibration progress hall01 --width-mm 240 --height-mm 168
```

仅在**现场确认** OSH4 RAW_ONLY 固件、电脑 IP、板端源 IP、串口和实际尺寸后执行采集。下面从独立核对的 RAW 构建清单取得参数示例，实际构建名和串口应对应现场。`raw_dual` 清单为 MODE 0，目标 IP 是电脑地址，源 IP 是板端地址。清单用整数表示 IPv4，转换后请与实际网卡和已批准的固件核对。当前 `raw_y8` 使用文档网段，仅可离线测试，不能用于现场。

先用 [route.inspect](../verification/v20_verify/combo/route.py) 复核本次构建来源、目标地址与配方，取得与实际批准上板版本相同的 `recipe_sha256`（64 个十六进制字符）。不要从串口回执自行认领构建身份。默认仅一组，`--count 20` 只让提示连续出现，每一组仍须单独输入 `RAW 01`、`RAW 02` 等当次口令，其余输入退出。只有已批准固件明确交换左右目时才加 `--swap`。

```powershell
$raw = python -B -X utf8 -c "import sys,json; sys.path.insert(0,'verification/v20_verify/combo'); import route; import ipaddress; d=route.inspect('raw_dual')[1]; d.update(nic=str(ipaddress.IPv4Address(d['settings']['DST_IP'])), board=str(ipaddress.IPv4Address(d['settings']['SRC_IP']))); print(json.dumps(d))" | ConvertFrom-Json
if ($LASTEXITCODE -ne 0 -or $null -eq $raw -or $raw.profile -ne 'raw') { throw 'RAW 清单复核失败' }
if ($raw.settings.MODE -ne 0 -or $raw.settings.SWAP -ne 0) { throw '本例仅适用于 MODE 0 和未交换双目' }
$port = Read-Host "已确认板端 $($raw.board) 和电脑 $($raw.nic) 的直连配置后，输入当前板卡串口"
if ($port -notmatch '^COM[0-9]+$') { throw '未确认串口，退出' }
python -B -X utf8 -m geometry_v11.v20.calibration collect hall01 --width-mm 240 --height-mm 168 --nic $raw.nic --board $raw.board --port $port --count 20 --sensor-mode $raw.settings.MODE --raw-recipe-sha256 $raw.recipe_sha256
```

采集后离线拟合和验收分两次运行。第二步的指纹必须来自第一步。`hall01` 替换为本轮批次名。`progress` 只查看本地角点，不连设备。

```powershell
python -B -X utf8 -m geometry_v11.v20.calibration fit hall01 --width-mm 240 --height-mm 168
$stamp = Read-Host '输入刚才输出的 training_sha256'
python -B -X utf8 -m geometry_v11.v20.calibration check hall01 --training-sha256 $stamp
```

本机目录为 `.sim_out/v20/geometry/calibration/<批次名>/`。每次成功只新增 `poseNN.json`，含中值角点、时钟、序号、眼序、帧 CRC、每眼内容 SHA-256 和静止性统计。拟合后新增 `training.json` 和 `candidate_q4_le.bin`，核验成功后新增 `review.json`。使用独占新建模式，不覆盖旧文件。**此目录属于可清理的本地缓存。实拍结束后先将该批角点与回执放入本地受控备份，再清理缓存。** 不要上传原始现场记录或将其放入仓库。

## 传感器模式与标定绑定

[MODE 2 RGB565](../verification/v20_verify/core/sensor.py) 与 [MODE 3 Y8](../verification/v20_verify/core/sensor_y8.py) 的标称帧间隔是 648,686 和 647,179 个 27 MHz 周期，约相差 0.23%。单靠原有的 ±0.6% 时钟容差会把 Y8 视为 RGB 快档。原始 UDP 灰度字段也无法给出传感器接口格式。新入口因此增加独立的固件核验。

1. [binding.py](../software/host_pc/geometry_v11/v20/calibration/binding.py) 在发出本组请求之前、8 对接收并完成查询之后，各读一次 44 字节 OHG4。前后都必须符合批准的构建号、MODE、RAW 身份、原始 epoch、眼序和源地址，且不报告已安装格网、计量 ID、故障或残留网格状态。第一条错误会在请求曝光前停止，第二条错误不保存角点。
2. 两次回执、完整配方 SHA、格式、时间戳与角点一起封存，所有姿态同一构建。检查帧间隔中位数最接近指定模式，并且逐帧通过相应时序容差。旧 `PoseCorners.sensor_mode` 仅表示时钟组。实际格式由独立的 `binding.Pin` 与起止回执核验。命令不采信操作员单独填入的模式号。
3. [bound_review.py](../software/host_pc/geometry_v11/v20/calibration/bound_review.py) 是新角点封装的拟合和核验入口，沿用原光学求解、Q4 网格和独立留出。候选记录新增 `sensor_mode` 的硬件来源、`input_format`、`raw_recipe_sha256`、`raw_status` 与输入版本。原 [review.py](../software/host_pc/geometry_v11/v20/calibration/review.py) 保持旧合成回执可读。旧文件不续拍进新批次。
4. [commission.py](../verification/v20_verify/combo/commission.py) 对照完整 RAW 配方和格式。安装回执还必须独立匹配当前候选构建和模式。切换 RGB565 与 Y8 时请用独立批次重新标定，禁止只改模式号或使用相同 CRC 代替模式审核。32 位构建号只作快捷核对，OHG4 没有挑战随机数，本流程依赖现场可信的物理链路和独立审核的全长清单。

## 从 RAW_ONLY 到可审核候选

| 环节 | 实现与验收 |
|---|---|
| 接收 | [field.py](../software/host_pc/geometry_v11/v20/calibration/field.py) 先启动独占 UDP 接收，随后用 115200 8N1 发 OHC4 状态、单次 RAW 请求和完成查询。要求命令匹配、无板端故障、唯一非零会话、捕获和回放各 8、批次恰增 1。没有自动重试。 |
| 帧身份 | [observations.py](../software/host_pc/geometry_v11/v20/calibration/observations.py) 仅收同一 `wire.RawProfile` 的 8 个 `wire.RawPair`。`calib_id=0`，`cfg_epoch=1`，源地址、眼序和片段一致。每帧 5,040 个 OSH4 包，左右原始灰度在同一份只读 7 字节记录，校正和置信度为 0，视差为 65535。核对每帧 CRC、连续序号、27 MHz 时间戳、行周期与偏差，重复图像拒收。 |
| 物理节拍 | [sensor.py](../verification/v20_verify/core/sensor.py) 三档模式按 VTS=750 推算约 30.44、33.26、41.62 对/秒。七次帧间隔必须同档，最大偏差 0.6%，左右行周期差 ≤4 个时钟，相位差 ≤1 行。DDR 回放速度与曝光节拍分开。 |
| 角点 | 首尾双眼独立查找 9 × 6 个角点，中间 6 帧以第一帧为初值逐帧做亚像素精化。16 幅图均验左上圆点、其他三角无点、黑白极性、边界和间距。到中值的位移 P95 ≤0.45 px，最大 ≤1.15 px。不同姿态中值角点位移至少 10 px。 |
| 防伪分辨率 | 首尾图检验奇偶列的重采样关系。640 × 480 和 640 × 360 通过最近邻、线性、三次、面积和 Lanczos4 放大均被拦截。该方法无法独自证明传感器来源，重新加噪等处理可能掩盖插值关系，必须同时核原生时序及固件。 |
| 拟合 | [optics.py](../software/host_pc/geometry_v11/v20/calibration/optics.py) 独立估计左右内参、畸变，联合求解双目刚体变换。两眼水平和垂直法向分量均须跨越 ±0.15。单目和双目 RMS ≤0.40 px，基线 27.5～33 mm，平移方向、旋转、坐标极性均需符合装配。 |
| 格网 | [warp.py](../software/host_pc/geometry_v11/v20/calibration/warp.py) 在训练模型上搜索左右共用整数焦距和主点，最小化最坏垂直行位移。统一两眼校正主点、`d_cx=0`，重新生成 P1、P2、Q，`FB_MM_Q6=round(64 f B_mm)`。避免套用 VGA 内参或默认焦距。 |
| 独立留出 | 冻结训练结果后才打开保留角点。浮点纵差 P95 ≤0.35 px，按 RTL 整数插值展开、局部求逆后的纵差 P95 ≤0.40 px，最大 ≤0.75 px。各组两方向棋盘跨度误差均 <2%，相对左眼 PnP 的中值深度偏差 <1.5%，中值视差偏差绝对值 <0.40 px。另报 D96 范围内角点比例。 |
| 隔离 | [review.py](../software/host_pc/geometry_v11/v20/calibration/review.py) 冻结角点与关键源码指纹。真实和模拟记录分离，诊断 ID 为 0、`0x06000001` 或 `0x7f20xxxx` 均禁止注册。物理审核表为空。 |

## 格网运行约束

- 原生 1280 × 720 每 16 像素一个节点，含 x=1280、y=720 的真实边界求值。共 81 列 × 46 行，先行后列，每节点为小端有符号 Q12.4 的 `<hhhh`，依次为左 x、左 y、右 x、右 y。总长 29,808 B。
- 节点垂直位移 `y_q4 - gy × 256` 必须介于 −192 和 +191。禁止截断超界节点。双线性坐标与灰度插值均只在末级加 128 再右移 8 位。原图 2 × 2 支撑缺失则输出零，且有效位清零。双目共同有效区域至少 93%。相对浮点映射的逐点最大轴误差 P99 ≤0.10 px、峰值 ≤0.20 px。
- 调用原有 `calibration_pack_v9.grid_datagrams`。29 包各 1,024 B 加尾包 112 B。每包有 `AA 55`、`10`、epoch8、chunk16LE、length16LE、数据和 CRC16-CCITT 小端，初值 0xffff。含包头和校验共 30,108 B。全表 CRC32 只覆盖 29,808 B 数据。
- [grid_budget.py](../verification/v20_verify/core/grid_budget.py) 对此次模拟格网估计前读 7、回看 7，含余量需 17 行。`warp32` 固定编译前读 12、回看 12，连余量 27 行，使用 32 行缓冲。**编译预算必须按 12 行计算**。按 54 MHz 参考流量和 32,768 项 RAW FIFO 外推，7 行余 7,086 项、帧尾余 6,697 周期，12 行余 **686 项和 297 周期**。这是参考流量推算，未覆盖实机抖动和 41.62 Hz 输入，不能据此承诺整机帧率。
- 候选硬件须显式覆盖 [hd_depth_path_v20.v](../hardware/fpga_sys/hd_depth_path_v20.v) 的默认参数。启用传感器之前须独立核对模式、完整网格、眼序、固件指纹和装置。更换窗口、分辨率、镜头相对位置或 sensor mode 后，当前关联拒绝复用。

## 只读接入

`consume_raw(pairs, binding)` 仅返回 `PoseCorners`。`review.read(run)` 读取审核记录及格网。[installation.py](../software/host_pc/geometry_v11/v20/calibration/installation.py) 接收调用方取回的 44 字节 OHG4 状态，接口自身没有串口和网络 I/O。查询由 [command.py](../verification/v20_verify/combo/command.py) 的 `grid_request()` 生成。

```python
from geometry_v11.v20 import calibration

receipt = calibration.read(run)
audit = calibration.inspect_candidate(
    receipt, candidate_reply, expected_build_id=candidate_build,
    expected_epoch=candidate_epoch, review_sha256=pinned_receipt_sha,
)
# 仅在另行完成物理审核、正式构建并取得其独立回执后才尝试读取。
camera = calibration.bind_verified(
    profile, receipt, metric_reply, expected_build_id=metric_build,
    review_sha256=pinned_receipt_sha,
)
```

构建号、epoch、收据 SHA 和正式 `profile` 均来自独立审核清单，不能从回复自行认领。除消息 CRC 外还核对模式、眼序、源地址、硬件实算 CRC32、29,808 字节、30 包确认、无故障和已安装。候选回执必须为 `candidate`、ID 0，只返回只读状态并将 `can_publish` 固定为假。正式回执要求 `metric`，并经过独立 `review.bind` 审核。当前生产表为空，正式读取必然拒绝。CRC 与 SHA 只能验证一致性，不承担身份认证。安装状态也不能证明相机拍出的照片符合几何模型。

## 离线证据

[scenes.py](../verification/v20_verify/calibration/scenes.py) 从两套独立内参、畸变、左右姿态与棋盘平面反投影生成 20 个姿态。采用像素内 25 点采样、光学模糊和独立噪声，先打包 OSH4，再交给接收器和角点算法。拟合只读角点。比较程序最后才读取仿真外参真值。

| 本机批次 analytic02 | 实测 |
|---|---|
| 输入 | 160 对原生图，806,400 个包，拟合 16 组，独立核验 4 组，左右均覆盖 9/9 区 |
| 拟合 | 双目 RMS 0.04377 px，估计基线 30.40331 mm，与生成值相差 0.0103%，旋转差 0.01476°，平移向量差 0.02061 mm |
| 示例参数 | f=1143，cx=640，cy=360，FB_MM_Q6=2224063。仅本合成装置适用 |
| 216 个留出角点 | 浮点纵差 P95 0.06661 px，Q4 逆解 P95 0.09466 px，最大 0.15876 px，实际重映射图重新找角点 P95 0.10699 px |
| 留出棋盘 | 最差跨度误差 0.16424%，最大中值深度偏差 0.03303%，D96 内 100%。这些是棋盘几何自洽性，尚未测量实物纸箱精度 |
| 共同视场 | 901,808 / 921,600 = 97.85%。左 912,640，右 907,636。节点纵向位移 −112～+110 Q4 |
| 独立软件对照 | 与 [calib_and_lut.py](../verification/sim_python/calib_and_lut.py) 比较 3,686,400 个坐标和 7,372,800 个灰度值，差异 0 |
| RTL 整帧 | [tb_warp32_receipt.sv](../verification/v20_verify/calibration/tb_warp32_receipt.sv) 通过 30 包、1 次提交、3,726 节点，逐项比较 3,686,400 坐标、1,843,200 灰度值和同量有效位。缺行、冲突、毒化均为 0 |
| 启动 ROM 到 UART | [tb_grid_readback.sv](../verification/v20_verify/calibration/tb_grid_readback.sv) 经同步 ROM、实际帧解析器、格网保护与控制器，按 469 周期/位读取 44 字节 OHG4。正常表实算 `0x0e127129`，仅提交 1 次。篡改一字节并更新包 CRC16、以及末节点 +192 Q4 且全表校验也更新，均报告故障、提交 0 次。成功的合成回执依然不能获取真实许可 |
| 独立接收对照 | [cross_combo.py](../verification/v20_verify/calibration/cross_combo.py) 读取另一条 RTL 合成 GMII 流，40,320 包得到 8 对原始图，随机纹理拒绝为 `no_complete_9x6`，坏 CRC 拒收。未接网卡 |
| 反例 | 单元测试共 16 项通过，包含镜像、倒置、缺圆点、交换双眼、缩放、重放、异常节拍、丢帧、错 ID、错 CRC、会话切换、越界、重复姿态、取消采集与伪装收据 |

整帧 RTL 使用先前 `analytic01` 的格网。调整纯合成流的帧时钟以匹配传感器 mode 0 后，已逐字节确认 `analytic02` 格网完全相同，RTL 源和测试脚本指纹也相同。后续 ROM 和 UART 对照使用 `analytic02` 直接运行。以上均在离线环境完成，未执行 PDS，未改变工作站的默认部署。

### 复现

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$lab = "verification/v20_verify/calibration"
python -B -X utf8 "$lab/test_calibration.py"
python -B -X utf8 "$lab/test_installation.py"
python -B -X utf8 "$lab/capture_sim.py" analytic03
python -B -X utf8 "$lab/fit_sim.py" analytic03 <collection_sha256>
python -B -X utf8 "$lab/check_sim.py" analytic03 <training_sha256>
python -B -X utf8 "$lab/rtl_check.py" analytic03 <review_sha256>
python -B -X utf8 "$lab/readback_sim.py" analytic03 <review_sha256>
```

请换用未占用的批次名，把尖括号替换为前一步输出的对应摘要。最后两步均用 `check_sim.py` 的 `review_sha256`。Icarus 路径可由 `OSS_CAD_SUITE` 指定。额外执行 `cross_combo.py` 时，需预先生成合成 `.sim_out/v20/combo/raw.gmii`、`raw.uart`、`raw.json` 并构建 OSH4 接收 DLL。

### 独立 Y8 协议演练

[mode_sim.py](../verification/v20_verify/calibration/mode_sim.py) 用原独立棋盘渲染器生成灰度图，按 Y8 标称节拍封装 20 个姿态 × 8 对 × 5,040 包，共 806,400 个 OSH4 包。两端的 OHG4 和串口回复均由内存夹具给出，无设备访问。16 组拟合、4 组留出全部通过，得到合成基线 30.4033 mm、双目 RMS 0.04377 px、留出 Q4 垂直误差 P95 0.09466 px、最大 0.15876 px。

刻意使用与原模拟完全相同的光学输入来检验封装，得到相同格网 CRC `0x0e127129`。两份候选的传感器绑定和签收摘要仍须不同。这组实验仅验证协议、时序分档和光学入口，不能证明实物 Y8 与 RGB 的传感器行为一致，也没有验证实际 PCLK、有效行长度或曝光。原 analytic02 审核和源指纹保持有效。

[新增 5 项测试](../verification/v20_verify/calibration/test_binding.py) 核查相邻节拍误认、起止比对、传输损坏和格式隔离。原有 11 项标定与 5 项安装测试也全部通过。下列命令只运行本地模拟，每条拟合和验收均使用独立进程。

```powershell
python -B -X utf8 "$lab/test_binding.py"
python -B -X utf8 "$lab/mode_sim.py" capture mode3_demo02
python -B -X utf8 "$lab/mode_sim.py" fit mode3_demo02
$stamp = Read-Host '输入刚才输出的 training_sha256'
python -B -X utf8 "$lab/mode_sim.py" check mode3_demo02 --seal $stamp
```

| 本机记录 | SHA-256 |
|---|---|
| analytic02 collection | `2ebbd7dff3b10c414f87dadebac3b7b9840425aadc5a9f3b671f4d224db93da9` |
| analytic02 training | `596f8f128c172a28c1b8dc25844e863bbe7070492244abd9822141d92a36f260` |
| analytic02 review | `327bf2ee86629d92218ef904fe0b32c2d3e5a68509fdefb12576d4a4e38cc344` |
| analytic02 comparison | `1823d848953c742633745739647d52c96190838e4c11abccac15e0f4d1c2b559` |
| 两批格网 | `60dd49d818ddfdf10eae17a9a96d5b7bb77a9e6aa269fed5ede361ead89d847c` |
| analytic01 rtl | `9203ddfa2929b68852f1fbb1846fe0db20cdb24a3dbf714c93b5e75fee5dc8ad` |
| analytic02 readback | `e700b7a6ff1c0517bad88da8700793cbf9176ed34397059b5b76b98e4b47d691` |

新版绑定模拟的 mode3_synthetic01 拟合摘要为 `2ace5c0c2e51ae429308ade18678fb7a75cb5f98103dd2c5851bade57c080df7`，审核摘要为 `3ea0ed31c3eff6f022d49ff32a5c754109c41639a9c60df9d12214f16a91dad5`。新批次名、解释器或源码变更会改变记录摘要。应核对本次实际生成的摘要及逐项数值。
