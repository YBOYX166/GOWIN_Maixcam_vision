# OmniStereo-PG200

**双目立体视觉与三维实时测量系统**

第十一届全国大学生集成电路创新创业大赛 · 紫光同创杯 · 方向一

**[V20 当前进度与接手步骤](docs/V20_PROGRESS.md)**　用真机演示、采集同箱三视角、复核实拍精度与 720p 回放时，先按这里区分实板结果、开发组对照和合成验证。

[**最近改了什么**](CHANGELOG.md)　·　[逐条查提交](docs/history/README.md)　·　[文档导航](docs/README.md)　·　[队友协作](.github/CONTRIBUTING.md)　·　[整机实测](docs/V19_CHAIN.md)　·　[精度对照](docs/V19_PRECISION.md)

两只 OV5640 同步观察桌面或地面的纸箱。盘古 200 在板上校正双目图像、计算视差和可信度。上位机把同一帧里的观测投影到三维空间，估计位置、长宽高与体积。看不清厚度时，可单独核对可见面与像素距离。

## 第一次打开

Windows 下双击根目录的 [OmniStereo.cmd](OmniStereo.cmd)，按中文菜单选择工作模式。已有副本请先看[旧路径对照和升级提示](docs/REPOSITORY_LAYOUT.md)。同步本次整理无需重烧、重标定或重新采集。

~~~powershell
git clone https://github.com/canyu12343/-FPGA-.git OmniStereo
cd OmniStereo
.\OmniStereo.cmd check
~~~

`check` 只需 Python 3 标准库。新电脑要运行工作站时，先按[软件准备说明](software/README.md)配置依赖并执行 `.\OmniStereo.cmd prepare`。下载仓库即可查看设计和测试，真实画面仍需对应的板卡或本机开发数据。

## 按任务进入

| 入口 | 从这里开始 | 一页内能找到什么 |
|---|---|---|
| [**硬件**](hardware/README.md) | [匹配](hardware/fpga_core/) · [系统](hardware/fpga_sys/) · [实板](hardware/pds_board_vga64/) · [PDS 评估](hardware/pds_championship/) | 选择顶层和约束、查固件配置、核对直连副屏 |
| [**软件**](software/README.md) | [工作站源码](software/host_pc/) · [启动脚本](software/launchers/) | 装本机库、启动测量、区分实拍和回放 |
| [**验证**](verification/README.md) | [离线回归](verification/v11_verify/README.md) · [上板](verification/board_test_kit/) · [队友采集](verification/teammate_field_kit/) · [黄金模型](verification/sim_python/) | 跑单测、核查工程输入、按分工采集和提交摘要 |
| [**文档**](docs/README.md) | [当前进度](docs/V19_PROGRESS.md) · [专题报告](docs/reports/README.md) · [硬件手册](docs/datasheets/) | 查验收条件、结果和失败记录。具体改动看[提交记录](CHANGELOG.md) |

[01_code](01_code/) 是原始只读基线。老样例、早期位流和串口输出见[迁移前快照](docs/REPOSITORY_LAYOUT.md#去哪里找文件)。

## 现场演示和离线回放

| 目标 | 在仓库根目录运行 | 运行前确认 |
|---|---|---|
| [现场工作站](verification/v19_verify/README.md) | `.\OmniStereo.cmd live` | 已绑定本机网卡、相机和固件。按已选协议独占 UDP 52010，默认网页端口 18615 |
| [整机测速](docs/V19_CHAIN.md) | `.\OmniStereo.cmd bench` | 先退出工作站和串口工具。约一分钟，核对每个新曝光和最差连续十秒 |
| [当前固件复核](verification/v19_verify/station.ps1) | `.\OmniStereo.cmd confirm` | 沿用最近一次有效上板记录，重新核对当前接收程序，无需下载 |
| [走廊回放](docs/V17_WORKSTATION_AND_MOTION.md) | `.\OmniStereo.cmd review` | 仅限留有 E97 开发组及核验记录的电脑，网页端口 18616 |
| [经典工位与双窗口](docs/V11_FIELD_PARCEL.md) | `.\OmniStereo.cmd metric`，再选 `eyes` 或 `model` | 与 `live` 共用接收端口。两种接收器一次只开一个 |
| [采集同伴](verification/teammate_field_kit/README.md) | 进入采集工具目录，按 01～05 顺序使用 | OSV8 原图走 UDP 52008。先读已有 Issue 的分工与数据边界 |
| [换机重建整机](docs/V11_SAME_CAMERA_BUILD.md) | 先核对同一套双摄与分辨率，再按新网卡配置重建 | `restore` 只用于相匹配的旧工位，二次确认后会替换板上易失配置 |

## 一帧数据如何变成尺寸

| 环节 | 负责的工作 | 排查入口 |
|---|---|---|
| 双 OV5640 与 PG2L200H-6 FBB676 | 帧配对、网格校正、AD-Census、五路径 SGM、ZNCC11 亚像素精化 | [匹配内核](hardware/fpga_core/README.md) · [系统顶层](hardware/fpga_sys/README.md) |
| FPGA → HDMI OUT → 副屏 | FPGA 独立产生取景或视差画面，取决于当前固件。电脑不转发视频 | [直连实屏](docs/V16_DIRECT_PANEL.md) · [V17 深度候选](docs/V17_DIRECT_DISPLAY.md) |
| FPGA → 千兆网 → PC | 接收和核对帧号、原生视差与可信度。E99 还可传输片上 XYZ | [协议与固件](hardware/pds_board_vga64/README.md) · [片上点云](docs/reports/board/V12_HW_XYZ.md) |
| PC 工作站 | 从双眼轮廓、支撑平面和 Q6 观测求解几何，显示点云、可见边和估计尺寸 | [源码地图](software/host_pc/README.md) · [光学与几何实验](docs/reports/README.md) |

当前整机资料中，VGA 为 640 × 480，D96 表示 96 个视差候选，Q6 表示视差有 6 位小数。每码 1/64 像素是编码步长，物理误差另用尺量验证。

## 当前能证明什么

| 已有记录 | 结果 | 结论适用范围 |
|---|---|---|
| [副屏彩色双目](docs/V16_DIRECT_PANEL.md) | 每眼约 **42.03 FPS**，扫描 60 Hz | 实屏稳定的独立取景版关闭了完整深度和网口输出 |
| [整机深度接收](docs/V19_CHAIN.md) | OSR2 相机 **42.02 Hz**，深度与板上 XYZ 同屏，网页 60 秒 **41.78 FPS**、600 秒 **37.20 FPS** | 最差十秒分别 **414 / 229 帧**。长测未达标。现场偏暗，无三边速率结论 |
| [走廊实拍开发组](docs/V19_PRECISION.md) | 有箱 **19/21** 输出模型，空地 **0/6** 误报 | 10 组有完整尺量，三边过线 **2 → 5 组**，再含体积和中心距为 **0 → 2 组**。远距样本少且高度仍待复核 |
| [运动与静止](docs/V19_TRACK.md) | 双目移动时显示当前帧线框，停稳再给尺寸 | 491 帧合成链路已验证。仍需实物移动、遮挡和静止重测 |
| [下一轮验收](docs/V19_PROGRESS.md) | 关注自动建模等待、移箱撤销、分距离精度和连续整帧 | 团队目标与实测结果分开，未见集和正式盲测不能用于调参 |

## 参与协作

从[已有 Issues](https://github.com/canyu12343/-FPGA-/issues)确认任务，在独立分支完成并提交 Pull Request。按[交接规范](.github/CONTRIBUTING.md)写明改动、验证、失败项和队友操作。原始实拍、盲测标签、私有标定、个人网卡信息和本地生成物留在团队指定环境。
