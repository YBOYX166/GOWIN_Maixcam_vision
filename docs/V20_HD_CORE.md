# V20 双目 720p 深度链路与实拍准备

本页记录 1280×720、D96、Q6、五路径 SGM、11×11 ZNCC 的独立数字实验。硬件目标为 PG2L200H-6 FBB676。VGA 工程、既有标定和下载入口保持原样。

## 目前能证明到哪一步

- 双路 RGB565 按 94.4 MHz、每行 3024 个字节时钟、每帧 750 行输入。实际运行 Verilator 后，GMII 完整帧末包间隔换算为 **41.6226 FPS**。保守标定档在 86.4 MHz、3784 字节时钟、750 行下为 **30.4440 FPS**。每个正常帧输出 921,600 个像素，发出 1,800 个 OSH4 包。
- 这是**模拟两个相机时钟到 GMII 最后一个字节**的结果。测试用完整 RTL 和人工构造的双目纹理。每个试验共 5 次曝光，其中第 4 次故意破坏，只采前 3 次完整帧之间的两个间隔报告稳态节拍。4 个有效帧与 1 个拒收帧全部核对。长时间稳定率、真实传感器速度、点云重建和屏幕帧率仍需分开测。
- 正常 RGB 图的首包约在左目 VSYNC 后 1.092 ms 出现，整帧末字节约在 **24.065 ms**。当前协议要等双目下一次 VSYNC 确认上一组曝光完整，PC 端收到前缀不能先报尺寸。
- 找到并复现了一个会令下一帧也丢失的故障。右目**最后一行**少一个像素时，原 108,000 拍停顿保护长于实际场消隐。把直接 DVP 版的保护改为 16,384 拍后，下一帧完整恢复。4 个好帧的双目原始亮度、双目校正亮度、Q6 及置信度与正常节拍逐像素一致。该故障注入不包含独立的传感器失锁再捕获，后者仍需连续 4 个合格对。
- 暂无本机 720p 实测内参、外参和匹配的网格。本文所有演示网格均为合成，禁止拿示例焦距、合成 ID 或仿真误差填入比赛实测表。PDS 的数字顶层没有生成位流。

复核可从[小型回执](../verification/v20_verify/core/receipt.json)、[复核脚本](../verification/v20_verify/core/summary.py)和[数字顶层](../hardware/pds_championship/hd_timing_v20.v)开始。原始过程数据保留在本地 `.sim_out/v20/core/`。每次运行使用独立目录且拒绝改写同名证据。

## 数据路径

| 阶段 | 实现 | 本次改动与边界 |
|---|---|---|
| 双目 PCLK | [hd_dvp_rows_v20](../hardware/fpga_sys/hd_dvp_rows_v20.v) | 每眼 8 行异步槽，双口 RAM，行地址使用 11 位列号。旧 VGA 的 10 位列号会令 1024–1279 列覆盖前 256 列。每个槽校对 1280 像素、两字节格式奇偶、有效行数和 VSYNC 封口。 |
| 54 MHz 汇合 | [hd_ingress_v20](../hardware/fpga_sys/hd_ingress_v20.v) | 两组 Gray 指针同步，完整行发布。校对双方帧序、行号和公共时间戳。允许相差至一行、双方行周期相差至 4 个 27 MHz 周期。超限、错误描述符、切换会话、超时均放弃。 |
| 空间校正 | [hd_grid_guard_v20](../hardware/fpga_sys/hd_grid_guard_v20.v) | 在 V9 CRC、顺序和空闲校验之上增加两眼纵向有效范围和缓存检查。校验失败不会授予下一帧准入。 |
| 视觉核心 | [hd_depth_path_v20](../hardware/fpga_sys/hd_depth_path_v20.v) | 复用 23 个已有源文件的核，按 [V10 签名](../verification/v10_verify/qualified_octet.json) 还原 octet 最小值与局部代价曲线。`STRICT_MASK=1`、`STRICT_C63=1`、`FB_MODE_II2=0`、`USE_SWAP_BUF=1`、`USE_ZNCC=1`。原始双目用 32,768×16 位 FIFO，校正对使用 16,384 项。按成功接纳像素索引，空拍不推动坐标。 |
| 125 MHz 发送 | [osh4_stream_v20](../hardware/pds_board_vga64/contest_v20/osh4_stream_v20.v) | LIVE 512 像素/包，16 槽。每两像素发送 5 字节，完整 D96 Q6、可信/排除/精化标志和左校正高 4 位。保留无效码。静态通道另传每像素 7 字节。 |

`s_valid && s_ready` 才接纳一个像素，`s_sof` 和 `s_eol` 与像素同拍。`s_end` 由成对的 VSYNC 封口或完整 DDR 描述符产生。帧号、会话号、起始时间、左右顺序和时差在 SOF 锁存。时间戳是 64 位 27 MHz 周期，`m_dt_cyc` 为有符号左时刻减右时刻。`m_valid` 是不能无限回压的实时输出。若 `m_ready` 拉低，发生超时、短帧或计数错误，`m_abort` 否决整帧。`m_commit` 需要双目封口、输入输出精确计数、四支路完成信用和未发生故障。PC 还须独立校验末包、全局 CRC 和完整包序。

数字顶层保留可选探针、原图、框坐标、障碍警报、封口计数及拒收状态，以防综合裁掉目标路径。探针使用的合成平面不具备测量资格。后续使用载板工程时需重新审核连接状态和裁剪结果。

## 吞吐与丢帧恢复

| 测试输入 | 结果 | 限制 |
|---|---|---|
| 连续 3 帧，54 MHz，1728×750 拍 | 每帧 1,296,000 拍，接纳与输出均 921,600，内部完成于 1,264,279 拍 | 外部帧尾标记位于第 1,294,273 拍，保留消隐 |
| 模拟 DDR 请求间隔，64 像素突发 | 1,264,565 拍提交，与首帧逐像素相同 | 尚不包含 DDR PHY 仲裁和刷新 |
| 无空拍喂数 | 接纳连续 921,600 个像素，942,168 拍提交 | 54 MHz 对应 57.31 FPS 的核上限，连续输出会超过千兆链路容量 |
| HREF 故障注入，右目第 91 行 | 115,200 像素接纳后取消，RGB 发出 163 个无终帧前缀包 | 第 3 至第 5 帧末包间隔 48.050848 ms |
| 末行故障，右目第 720 行 | 接纳 920,320，发出 888,685 个结果，其中 1,735 个完整包，全部无终帧标记 | `fast32` 下一帧恢复，末包间隔 47.969536 ms |
| 入口独立压力 | Y8、YUYV、RGB565、交换左右、偏差超限、16 行强停顿测试通过 | 每轮 5 帧中 3 帧完整、1 帧相位拒收、1 帧溢出取消 |

### 为什么末行故障会连丢

`late_probe` 和 `tail_test` 使用 94.56 MHz、相差约 0.744 行，最后一行紧靠 VSYNC。以此档为例，30 行空白约为 51,807 个 54 MHz 周期。原保护等待 108,000 拍后才允许前一帧被冲刷。在 `late_probe` 的第 1 帧末行少了两个字节，先于核心冲刷，第 1,360,874 拍已经报告 `DVP FULL mask=1`。此时新一帧尚未接纳任何像素。

`fast32` 保留同一输入、深度核、时钟和网格，只在 `hd_depth_path_v20` 实例上指定 `.IDLE_LIMIT(16384)`。它约等于 303 μs，在 30 帧档相当于约 6.9 个行期，正常行空白和后处理排空可覆盖，留出了重新接纳所需的余量。DDR 上游可任意长时间阻塞时应按其实际仲裁上界重新确定。`fast32` 仿真与 `rgb32` 的物理时序分别记录，不能互相替代。

单独的 `hd_sensor_v20` 一旦发现格式错误会收回 `phase_ok`。恢复需连续 4 个周期正确且相差小于 9/16 行的对。故不能把上述单帧丢失恢复时间直接当作重新锁相时间。

### 数据预算

一帧 LIVE 的净数据量是 2,304,000 字节。按实测最短 IFG 14 拍、每包含前导码和 FCS 1,402 字节计算，41.6226 FPS 下约占 **848.70 Mbit/s**。理想 MAC 天花板约 49.04 FPS。40 FPS 的余量只有约 3.90%，还需测网卡、CPU 和应用队列。60 FPS 即使只看 20 位像素载荷也需 1.106 Gbit/s，当前编码无法实现。

8 帧全精度数据占 51,609,600 字节。41.6226 FPS 下写缓存至少需要 268.52 MB/s 的净带宽。单独回放 8 帧的理论线速下界约为 456.745 ms，每帧 5,040 包。采集、DDR 写入、回放和模型求解应分别打时间戳。上述下界未计仲裁、包间隔额外空闲、网卡和主机延迟。计算脚本见 [flow.py](../verification/v20_verify/core/flow.py)。

## 网格、对齐与标定门槛

- 16 像素步长，81×46 个节点，每节点按 `xl,yl,xr,yr` 存四个小端有符号 16 位 Q12.4 绝对坐标，共 29,808 字节。传 30 个连续块，前 29 块各 1,024 字节，最后 112 字节。每块检查 CRC16-CCITT，整张网格检查 CRC32。打包细节见 [joint.cpp](../verification/v20_verify/core/joint.cpp) 的 `boot`。
- `rgb32`、`fast32` 和 `y8` 使用 32 行校正窗口，向前和向后各 12 行，预留 3 行。任一眼的任意节点必须满足 `-192 ≤ y_Q4 - 256·gy ≤ 191`。正上限包含插值所需下一行。负方向不能只取绝对值对称截断。X 方向超出双线性邻域的像素保持无效。禁止靠裁剪网格超界值制造通过。
- [grid_budget.py](../verification/v20_verify/core/grid_budget.py) 的 `assess(payload)` 按 RTL 单次四舍五入枚举有效像素和纵向跨度。`fits_warp32_nodes` 是 32 行版的必要条件。`row_window_fits` 仅指历史 64 行资源。按连续喂数保守估计，前瞻 12 行时原图 FIFO 最高约 32,082，余 686。前瞻 13 行将超出约 594 项。真实网格还须按实际整帧时序验证。
- 本轮 32 行测试令两眼 `y'=11+31y/32`，右眼另加 1 个横向像素，节点纵移横跨 −11.5 至 +11 像素。最高原图占用 32,007，余 761 项。验证用计数器在每个输出像素上复算两眼原始灰度及四舍五入后的校正灰度。CRC 正确但首尾节点越界、容量不合法、后续完整重写等负例由 [tb_hd_grid_guard_v20.sv](../verification/v20_verify/core/tb_hd_grid_guard_v20.sv) 覆盖。
- 诊断恒等网格为 `5a0a959d / 06000001`，其 `m_calib_id` 置零并禁止有效坐标。参考测试网格为 `16742aa7 / 7f200020`，32 行测试网格为 `3fdd0e2f / 7f200021`。后两种 ID 仅供测试夹具走通数字协议，不能加入实机白名单。真实工程必须使用与同一物理顺序、视场、分辨率、读出档位匹配的网格、CRC、新 ID、内参和 `FB_MM_Q6`。底层历史端口虽称 `FB_MM_Q4`，本路径实际由 `FRAC=6` 决定位数。

## 双目 OV5640 启动档位

时钟来自板上 27 MHz 控制时钟与双摄模块的 24 MHz 晶振。参照[双摄模块原理图](datasheets/DOUBLE-DVP-OV5640-1113.pdf)、[OV5640 产品规格 v2.01](datasheets/OV5640_DataSheet.pdf) 第 22、25、86、103–106、123、131、140、166 页及[厂家 720p 窗口配置](../hardware/vendor/ov5640_fmc_demo/reg_config.v)。规格中的 720p60 能力没有给当前两字节 DVP 带来额外带宽。

| 档位 | 入端 | 寄存器 3036 | VCO 假定 | HTS × VTS | PCLK 假定 | 27 MHz 行周期 | 标称帧率 |
|---|---|---|---|---|---|---|---|
| 0 首次采集 | RGB565 高字节在前 | 36h | 432 MHz | 1892 × 750 | 86.4 MHz | 1,183 | 30.4440 |
| 1 只提高时钟 | RGB565 | 3Bh | 472 MHz | 1892 × 750 | 94.4 MHz | 1,082 | 33.2629 |
| 2 缩短行空白 | RGB565 | 3Bh | 472 MHz | 1512 × 750 | 94.4 MHz | 865 | 41.6226 |
| 3 单字节替代 | Y8 原生亮度 | 4Ah | 592 MHz | 1892 × 750 | 59.2 MHz | 863 | 41.7195 |

`MODE=0/1/2` 由 [sensor.py](../verification/v20_verify/core/sensor.py) 返回独立的 6 个 RTL 源，使用 `FMT=1`。`MODE=3` 必须单独选 [sensor_y8.py](../verification/v20_verify/core/sensor_y8.py) 返回的 6 个源并将 `FMT=0`。两套源内模块名相同，同一工程只能展开一套。禁止把 RAW Bayer 或 YUV422 的相邻字节直接当作相邻灰度像素。

共用 `3034=1A, 3035=21, 3037=03, 3108=01`。RGB 采用 `4300=60, 501F=01, 460C=20` 并假定按两字节自动分频。Y8 用 `4300=10, 501F=00, 460C=22, 3824=02`，按手动二分频推算。两种寄存器时钟关系、Y8 亮度顺序、2 档的最短行空白和真实 VTS 步长均须物理核实。以现有 84 MHz 除以 3784×740 只有 29.9983 FPS，连严格 30 的余量都没有。保持 1892×750 的两字节输出要达到 40 FPS 需 113.52 MHz，因此另给一字节路径。

### 供数与失锁

[hd_sensor_v20](../hardware/fpga_sys/hd_sensor_v20.v) 在 27 MHz 控制域上等待供电，逐总线检查器件 ID、ACK、PLL 及配置，先待机后选 PLL。第一路 AE 稳定后将曝光限制在 16 至 11,936 个 1/16 行单位，增益限制在 16 至 248。两眼各用一次 Group-0 事务，等待生效再读回。RGB 每眼核对 45 项启动读数，Y8 每眼 46 项，包含格式选择。两眼独立检查 720 行和每行有效字节数。失效时不允许给出有效测量。

[hd_phase_v20](../hardware/fpga_sys/hd_phase_v20.v) 先用公共时钟选择邻近曝光，再让较早一眼暂增 1–32 行 VTS，下一次恢复 750。每轮观察新的偏差。连续三次没有改善、SCCB 错误或命令超时锁存故障。入锁需要连续 4 个合格对，跟踪上限为 3/4 行。200 ms 不再收到新对时撤销。数字从机按每步 VTS 改变一个 HREF 的模型响应。

| 数字控制试验 | 初始偏差 | 校正次数 | 首次锁定，27 MHz 计数 | 故障后重新锁定间隔 |
|---|---|---|---|---|
| MODE 0 | 420⅓ 行，超过半帧，匹配相邻曝光 | 11 | 81,663,377 | 131.39 ms |
| MODE 2 | 110⅓ 行 | 4 | 51,381,695 | 96.10 ms |
| MODE 3 | 110⅓ 行，单字节 | 4 | 51,365,974 | 95.88 ms |

三档都在 VTS 复原到 750 后剩约 1/3 行。强制缩短右眼一行后撤销准入，随后再锁定，最后停掉两路时钟并核对失效。独立 Icarus 试验还覆盖反向偏差、错误 PLL 读回、VTS 或 Y8 格式读回错误、超时和无响应。上述通过只覆盖数字引脚行为。

## 布局布线证据怎么读

PDS 2025.2 build 211867，PG2L200H-6 FBB676，seed 2。两个数字工程都使用 18.518 ns 核心时钟、10.416 ns 双路 PCLK 约束和 8.000 ns GMII 时钟，四个时钟组互相异步。`hd_timing_v20` 在 D18 上假定已有 54 MHz，真实载板还需从 27 MHz 产生该时钟。没有配置 DDR3、RGMII、外部 PLL、SCCB 或 HDMI。独立 SCCB 数字仿真不在这里的资源统计中。

[物理报告复核](../verification/v20_verify/core/timing.py)读取 `.snr`、`.ror`、`.rtr`、`impl.tcl`、网表和最终引脚表。每个时钟核对 Slow/Fast 两角的 setup、hold 和 minimum pulse width。物理 LUT 包括路由占用，DRM 采用实际 grid。64 行参考配置超过项目 332 格的预算，因此另做 32 行并强制网格范围。

[网表结构检查](../verification/v20_verify/core/cdc.py)逐位检查三个异步 FIFO 的 26 个 Gray 指针源触发器、52 个同步级触发器、12 个帧/行采样触发器、12 个复位释放触发器与 3 个网络链路采样触发器。只检查网表结构与直接连接，不覆盖布线偏斜、MTBF、实际板线延时或双端口 RAM 的模拟碰撞行为。异步分组会使跨域时序不直接出现在常规 setup/hold 结果中。

固定了 23 个时钟和双摄端口，其他 70 个通用端口由工具分配。外部数据输入和输出延迟尚未约束，`Timing-4086/4087` 原始警告保留在回执中。`Adm-4097` 类同址读写提示仍应检查。入口只消费已完整发布且在退休前独占的行槽，原图 FIFO 检查空满和预取边界，数据完整性由回放逐点验证。外部布线、硬件采样裕量与多种子稳健性均须单独签核。

### Post-PnR 资源

| 配置 | 物理 LUT | 逻辑 LUT | FF | DRM grid /415 | APM /740 | LUTM |
|---|---|---|---|---|---|---|
| `hd_pnr`，64 行参考 YUYV | 92,384 | 84,121 | 77,871 | 342，82.41% | 431 | 0 |
| `rgb32`，32 行保护 RGB565 | 90,564 | 82,691 | 76,004 | 309，74.46% | 431 | 0 |

第二套的 DRM 少了 33 格，距项目 332 格限制还剩 23 格。两套配置同时改变了输入格式、校正行缓存和网格保护，不能把物理 LUT 的差值全部归给某一个模块。芯片剩余的 106 格也不等同于满足原预算时还能分配的空间。

### Post-PnR 时序

两套报告都为 `All Constraints Met`。每套的 4 个时钟 × 2 个角 × 3 项检查共 24 项，违例均为 0。两套都没有 `Adm-4096`，各有 46 条 `Adm-4097` 提示。表中 Fmax 为工具根据该次布线报告的单时钟上限，所有联合测试的核心仍为 54 MHz。

| 配置 | 时钟 | Slow Fmax MHz | Slow Setup WNS ns | Fast Hold WHS ns | Slow Setup 终点数 |
|---|---|---|---|---|---|
| 64 行 | clk | 59.7800 | +1.790 | +0.052 | 268,482 |
| 64 行 | pclk_a | 251.1301 | +6.434 | +0.092 | 289 |
| 64 行 | pclk_b | 211.3271 | +5.684 | +0.182 | 289 |
| 64 行 | tx | 135.2814 | +0.608 | +0.095 | 2,060 |
| 32 行 | clk | **60.0060** | **+1.853** | **+0.042** | 260,630 |
| 32 行 | pclk_a | 271.2232 | +6.729 | +0.066 | 289 |
| 32 行 | pclk_b | 212.4947 | +5.710 | +0.111 | 289 |
| 32 行 | tx | 131.3025 | +0.384 | +0.148 | 2,060 |

32 行版的核心最长路径从第一眼行描述符 RAM 的读口到左校正缓存写使能，发送域从包描述符 RAM 到 MAC 证书寄存器使能。将来若组合工程出现负裕量，应首先尝试在这两处分拍并同步锁存有效位和元数据。当前最小 Hold 余量仅 42 ps，单种子结果不支持把板级时钟直接设为 60 MHz。

## 精度与可见范围

`Z=fx·B/d`。用测试场的名义数值 `fx=1172 px`、`B=30.4 mm`，下表只说明成像误差的数量级。真实 720p 模式要用实际标定重新计算。

| 光轴深度 | 视差 | 0.1 px 偏差对应深度一阶变化 | 相对变化 |
|---|---|---|---|
| 0.5 m | 71.258 px | 0.7 mm | 0.14% |
| 1 m | 35.629 px | 2.8 mm | 0.28% |
| 2 m | 17.814 px | 11.2 mm | 0.56% |
| 3 m | 11.876 px | 25.3 mm | 0.84% |

D96 的数值搜索范围在该名义焦距下只能覆盖约 371 mm 以外的表面。箱体中心距 0.5 m 时，近角仍可能落在范围外。应在两个画面中检查完整前后角和地面，避免以为中心入镜即可。若 3 m 附近同一个静态平面有 0.1 px 系统偏差，增加帧数无法消除此偏差。平面法向、外轮廓和姿态的误差还会叠加。

旧的整数平移纹理只用于检查视差符号、帧序和拼接。分数视差实验另对四块斜面求连续纹理，左右眼独立采样。每块按 `d(x)=35628.8/Z₀ + 0.00095·(x-640)` 建模，`Z₀` 依次为 500、1000、2000、3000 mm。第 1 帧两眼光度一致，第 2 帧右眼增益 0.87、偏置 7、双眼加入有界噪声，第 3 帧再加右眼 0.20 px 竖直偏差。第 4 帧故意损坏，第 5 帧重复第 1 帧确认恢复。按 [planes.py](../verification/v20_verify/core/planes.py) 剔除每块上下 30 像素的交界，分别报告纹理及低对比区。记录可信覆盖率和可信点视差误差，拒收像素保留在覆盖率分母。

斜面误差直接从硬件 Q6 和解析视差计算。数字顶层的 CCL 探针沿用 `FB_MM_Q6=2250240`，对应 1172 px × 30.0 mm。若误用此探针去估计本表 30.4 mm 示例的尺寸，会引入约 −1.32% 的尺度偏差。探针的告警阈值也仅用于保持硬件路径。实装时必须从审核通过的双目标定取得 `round(64·fx·B)`，按目标距离重新计算阈值，并单独接出和复核告警、CCL 坐标及帧末有效标志。

### 两种读出方案的逐像素结果

对同一个连续场景，`fast32` 先合成彩色像素、打包 RGB565，再经硬件换算灰度。`y8` 直接送 8 位亮度。复核脚本逐点验证两眼的 RGB565 亮度是否与同位置单字节输入的量化结果一致。以下各区只统计 `0 < q6 < 6144` 且 `conf[1]=1`、`conf[4]=0` 的点。表格中两项均按 **RGB565 / Y8** 排列。第 1 至第 3 帧的纹理区覆盖率均为 100%。

| 名义光轴深度 | 同光度，纹理 MAE px | 同光度，低对比 MAE px | 增益与噪声，低对比 MAE px | 增益与噪声，低对比覆盖率 |
|---|---|---|---|---|
| 0.5 m | 0.0279 / 0.0274 | 0.0709 / 0.0512 | 0.3565 / 0.3447 | 87.54% / 93.76% |
| 1 m | 0.0241 / 0.0234 | 0.0476 / 0.0419 | 0.3564 / 0.3272 | 89.41% / 93.99% |
| 2 m | 0.0259 / 0.0254 | 0.0666 / 0.0516 | 0.3288 / 0.3172 | 89.19% / 94.15% |
| 3 m | 0.0271 / 0.0265 | 0.0751 / 0.0507 | 0.3346 / 0.3228 | 88.12% / 93.86% |

在 3 m 加入噪声、增益差与 0.20 px 竖向偏差后，纹理区的视差 MAE 为 0.0359 / 0.0356 px，光轴深度平均绝对相对误差为 0.305% / 0.302%。同一斜面的低对比区 MAE 达 0.3486 / 0.3272 px，95 分位绝对误差 0.9432 / 0.8858 px，深度平均绝对相对误差升至 2.805% / 2.635%。仅要求 `conf[7]` 精化成功时，低对比区覆盖率只剩 1.21% / 2.61%。此时若为了输出完整箱体而强行补齐空面，可能把不可靠的点当成尺寸依据。更合理的策略是用有纹理的点约束平面，在缺少第二个可见面时补充视角，并将未测出的尺寸标为未知。

这个结果支持把 Y8 列为同档实拍对照。它没有覆盖真实镜头模糊、传感器 ISP、遮挡边缘和物体轮廓。`z_mape_pct` 只描述所选斜面内点的光轴深度相对误差，无法直接推算箱体长宽高或体积。回执的 `integer_mae_px` 为真值舍入到最近整数的量化误差，未另跑整数 WTA 的基线。

| 数字输入 | 完整末包间隔换算 | VSYNC 至 GMII 末字节 | LIVE 线速估计 | 故障前后两次好帧末包间隔 |
|---|---|---|---|---|
| RGB565，94.4 MHz | 41.6226 FPS | 24.065 ms | 848.70 Mbit/s | 48.050848 ms，第 91 行短行 |
| Y8，59.2 MHz | 41.7195 FPS | 24.006 ms | 850.68 Mbit/s | 47.939208 ms，最后一行短行 |

两种读出分别复核 7,363 和 8,935 个 GMII 包。故障帧各有 163 和 1,735 个前缀包，均无成功封口。第 5 帧的所有评分分区恢复至第 1 帧相同的统计值，原图 FIFO 占用最高 32,007，发送队列峰值 11/16。此处采用 16,384 拍保护，两套都只有数字联合仿真。上文 PDS 数字时序只适用于列出的两次实际布局布线。

## 下一次上板顺序

1. 先用组合板顶的无标定双目模式，保持 `MODE=0`、`FMT=1`。核对供电释放、设备 ID、格式寄存器、每行 2,560 个有效字节和每帧 720 行，实测两眼 PCLK、HREF、VSYNC 及字节顺序。横坐标 1023/1024 处应连续。若无帧，先查寄存器读回和拍序。
2. 保持 HTS，切 1 档验证时钟裕量，再分别试 2 档与独立 3 档。2 档若有裁剪、错行或图像边缘失真，退回长行配置。3 档须验证每行仅 1,280 个亮度字节、格纹没有单双列交替的色度污染。观察 VTS 临时增加和恢复的实际行数，连续 4 组配对成功后再启动采集。
3. 在确定最终读出档位后，使用同一固定双目支架采集真实高清角点。先验证网格范围和极线残差，再独立生成 `GRID_ID`、参数、编译约束和专用工程。已换格式、裁剪或时钟的模式需检查视场与外参是否仍有效。未经验证的标定不得用于尺寸。
4. 同时记录 60 秒内传感器曝光对、入口接纳、核心提交、MAC 末包、PC 完整帧、实际显示的新帧以及可信建模次数。40 帧/秒门槛要求每个相应环节至少收到 2,400 个互不重复的好帧，另报最低 1 秒窗口、最长间隔、网络丢包、错误码和重新锁相耗时。静态 8 帧成组回放单列，不作实时帧率。
5. 如果后续冲刺 60 FPS，光靠提高主频无法解决传输。以每行 1280 个像素、750 行/帧计，行读出至少要 57.6 MHz，还需额外调度余量。保留当前包头并把 LIVE 降到 16 位/像素，每帧 1,440 包，线速上限也只有约 61.30 FPS。可以考虑本地显示完整灰度、实时网络只传 Q6 与可信标志，静态另传完整数据。需重新评估边缘定位、PC 输入与网卡余量后再定。

## 如何复现

在仓库根目录用 PowerShell 运行。工程固定使用本机 Python、NumPy、Icarus、Verilator、MinGW 和 PDS。默认工具根位置见 [run.py](../verification/v20_verify/core/run.py) 与 [chain.py](../verification/v20_verify/core/chain.py)。可通过 `OSS_CAD_SUITE`、`MINGW_BIN`、`PDS_SHELL` 指明其他安装位置。`PDS_SHELL` 填可执行文件完整路径。脚本只生成或读取 `.sim_out/v20/core` 下指定目录，不访问板卡。

已生成原始文件时只运行以下复核。只读模式不重新编译，也无需下载器。`--panels` 额外核对下方分数视差测试和单字节候选，忽略此参数可单独检查基础试验。

```powershell
$verify = 'verification/v20_verify/core'
python -B -s "$verify/grid_budget.py"
python -B -s "$verify/planes.py"
python -B -s "$verify/summary.py" --simulation
python -B -s "$verify/summary.py" --panels
```

从空目录首次生成证据时使用下列命令。已存在的输出目录不能重复指定，另起试验可以给单项命令改 `--name` 和 `--model`，总表按此处固定目录汇总。先完成控制器与源文件准备。

```powershell
$verify = 'verification/v20_verify/core'
python -B -s "$verify/run.py"
python -B -s "$verify/modes.py" --name modes_fix
python -B -s "$verify/check_sensor.py" --name sensor_final
python -B -s "$verify/check_sensor.py" --name sensor_y8 --modes 3
python -B -s "$verify/pins.py" --modes 0 2 3

python -B -s "$verify/chain.py" stage --name hd_pnr --profile reference
python -B -s "$verify/chain.py" stage --name warp32 --profile warp32
python -B -s "$verify/chain.py" stage --name rgb32 --profile rgb32
python -B -s "$verify/chain.py" stage --name fast32 --profile fast32
python -B -s "$verify/chain.py" stage --name y8 --profile y8
python -B -s "$verify/guard.py" --stage warp32
```

每对命令先跑 RTL，再逐包独立重算。`run` 表示复用已有 Verilator 模型、重新编译驱动与新刺激，运行前比对源和对象文件 SHA-256。旧归档中存在加测新工况前生成的 C++ 驱动。复核程序分别锁定其摘要、格式和工况，当前测试也可用最新统一驱动从头生成。

```powershell
python -B -s "$verify/joint.py" --stage hd_pnr
python -B -s "$verify/evidence.py" --stage hd_pnr --save
python -B -s "$verify/joint.py" --stage warp32 --model warp_model --name warp_test
python -B -s "$verify/evidence.py" --stage warp32 --model warp_model --joint warp_test --save
python -B -s "$verify/joint.py" --stage rgb32 --model rgb_model --name rgb_test
python -B -s "$verify/evidence.py" --stage rgb32 --model rgb_model --joint rgb_test --save
python -B -s "$verify/joint.py" run --stage rgb32 --model rgb_model --name cal30_test --cal30
python -B -s "$verify/evidence.py" --stage rgb32 --model rgb_model --joint cal30_test --cal30 --save
```

下面第一条特意复现旧保护的失败，预期退出码非零。仅当 `late_probe/simulation.log` 记录第 1 帧拒收和 `DVP FULL mask=1` 时才算复现。其他失败应查日志，不能计入本反例。

```powershell
python -B -s "$verify/joint.py" run --stage rgb32 --model rgb_model --name late_probe --tail --probe
Get-Content .sim_out/v20/core/late_probe/simulation.log
python -B -s "$verify/joint.py" --stage fast32 --model fast_model --name tail_test --tail
python -B -s "$verify/evidence.py" --stage fast32 --model fast_model --joint tail_test --tail --save
python -B -s "$verify/joint.py" run --stage fast32 --model fast_model --name planes_rgb --planes
python -B -s "$verify/evidence.py" --stage fast32 --model fast_model --joint planes_rgb --planes --save
python -B -s "$verify/joint.py" --stage y8 --model y8_model --name y8_test --planes
python -B -s "$verify/evidence.py" --stage y8 --model y8_model --joint y8_test --planes --save
```

PDS 只在需要新的物理报告时执行。每次只占用一个工程，使用 seed 2，命令止于多角时序。

```powershell
foreach ($run in 'hd_pnr','rgb32') {
    python -B -s "$verify/chain.py" route --name $run
    if ($LASTEXITCODE -ne 0) { throw "route $run" }
    python -B -s "$verify/cdc.py" --stage $run --save
    if ($LASTEXITCODE -ne 0) { throw "netlist $run" }
    python -B -s "$verify/timing.py" --stage $run --save
    if ($LASTEXITCODE -ne 0) { throw "timing $run" }
}
python -B -s "$verify/summary.py" --panels --save
```

总回执位于 `.sim_out/v20/core/receipt.json`。它只记录数字试验与报告校验信息。对比新旧结果时应同时检查 `profile`、时基、传输模式、故障注入位置、是否有真实输入输出约束及 `physical_fps`。新运行中目录、时间和日志摘要会改变，不能只对照一个文件哈希。
