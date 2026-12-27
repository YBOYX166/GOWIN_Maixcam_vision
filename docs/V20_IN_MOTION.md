# 连续 720p 转箱怎样考核自动建模

[自动选帧](V20_AUTO_POSE.md) · [转动跟踪](V20_TURN_WITNESS.md) · [连续光学开发序列](V20_MOVIE.md) · [三视角联合求解](V20_CONSTRAINED.md) · [工作站代码](../software/host_pc/geometry_v11/v20/auto_pose/timeline.py)

## 要回答的问题

同一只箱子进入画面，在三个角度各停一次再离开。操作员不用告诉程序哪一帧停稳，也不输入转角、距离或尺寸。程序必须在完整可见且稳定时自行发出请求，转动时立刻撤下旧结果。最后把连续观测、三维形状误差和是否有足够证据展示测量分开统计。

原始数据为合成双目光学曝光，每张视差经过 720p FPGA RTL 仿真，非真实摄像头。每个仿真任务处理 11 次曝光后重置。选择器和跟踪器跨文件保持同一个状态，不在每个槽重新初始化。每张图只计一次。生成端、读图端、预测端和评分端分开运行，正式盲测和实拍库都不参与。

## 时间和权限

1. [顺序选帧](../verification/v20_verify/in_motion/scan.py)只看左眼校正高四位、原生 13 位 Q6 和三位置信标志，按 LIVE 帧序逐一输入。包括找不到目标、未稳、历史忙、已撤下等状态，全部保留。第一次命令发在第 `n` 帧，则按本次环回的控制延时假设，第一个历史曝光为 `n+4`，记作 `s`。这个延时要在真板另测。
2. 第 `s` 到 `s+7` 帧双目原图及校正、视差、可信信息交给求解器。第 `s+8` 到 `s+10` 只允许后续检查使用 Q6 及三位 LIVE 标志。若最后一帧时纸箱已经移动也算失败。第 `s+90` 帧记为协议完成边界，另留 7 个周期给异步处理，未到时不能再发新请求。
3. 每次请求分配唯一编号。跟踪失效即撤下当前编号，即使后续纸箱回到同一位置，迟到的算完通知也不能恢复旧编号。只允许三次申请。中断、重帧、错序、未读完、历史重叠、录到转箱过程、未等到回放结束都不能靠挑另三帧修复。
4. [同输入对照](../verification/v20_verify/in_motion/predict.py)固定两种单姿态起点，分别比较共心转动与允许位移的四种组合。另对照共享支撑面、三边和各自位姿的几何联合，以及加入跨视角印刷配准的联合。先封存再检查。被拒绝的数值候选只允许在隔离的合成研究中诊断。连续跟踪只能追加否决，无法证明换了外观相同的实物。
5. [独立评分](../verification/v20_verify/in_motion/judge.py)先检查每张证据、方法清单、摘要绑定和几何自洽，再访问生成端真值。在三次不同停稳中各完整取一次才算成功。另列触发时是否静置、锁定超出静止区多少帧、空场保持多少帧、撤下时刻和后续失败。持有锁定表示选择器允许本代，实际是否绘出必须另查显示端。单独报告从双眼中点起算的距离相对误差、中心三维偏移、八角点最小代价配对 RMS 和凸多面体交的三维 IoU。三边、体积、距离五项逐角均低于 1.5% 是本次中距开发目标，拒测与选错时机算未达成。该数字不代表赛题官方评分或真机允差。

## 复现

从仓库根目录运行。先完成[生成端封存](V20_MOVIE.md)，下列标签须为未使用的新名称。每一步的 SHA-256 来自上一条成功输出的最后一行。

```powershell
$p = "verification/v20_verify/in_motion"
python -B -X utf8 "$p/test_motion.py"
$movie = Read-Host '完整输入 READY 后的 SHA-256'
python -B -X utf8 "$p/scan.py" movie_a $movie scan_own
$scan = Read-Host 'SCAN 行的 SHA-256'
python -B -X utf8 "$p/predict.py" scan_own $scan pose_own
$fit = Read-Host 'FIT 行的 SHA-256'
python -B -X utf8 "$p/judge.py" pose_own $fit
```

[前缀检查](../verification/v20_verify/in_motion/prefix.py)在长任务尚未完成时使用。按顺序传入从 0 开始的各 SHARD 摘要。加上 `--previous 前一次标签 前一次摘要` 检查早期的每个轨迹、锁定和撤下决策都没有因看到后续数据而改变。前缀结果不参与完整评分。

```powershell
$start = Read-Host 'INITIAL 行的 SHA-256'
$part0 = Read-Host '第 0 段的 SHARD 摘要'
python -B -X utf8 "$p/prefix.py" movie_a $start take_0 $part0
$t0 = Read-Host 'PREFIX 行的 SHA-256'
$part1 = Read-Host '第 1 段的 SHARD 摘要'
python -B -X utf8 "$p/prefix.py" movie_a $start take_1 $part0 $part1 --previous take_0 $t0
```

## 已核对的范围

自动请求连接真实本机 UDP 与后台画布时，另看[谁发出了申请、哪一帧真的出现联合标签](V20_REQUESTED.md)。完成一组停靠、收到数据、算出几何、允许发布和网页写入是不同的计数。

[11 项自动检查](../verification/v20_verify/in_motion/test_motion.py)通过，覆盖最后一个核验帧才移动、撤下后不复活、重复命令、伪造前缀、样本字段隔离、拒绝计分、角点置换及相切体积等。合成第 1～22 帧的两次独立读取中，20 帧无目标，2 帧候选，0 次请求，锁定记录与时间表逐帧相同。此段只够检验开场。

| 范围 | SHA-256 |
| --- | --- |
| 22 帧公开回执 | `eba19ac19f4500b837392c645676fe90c2e27c0b835b95cb426eed345e1e8812` |
| 单段扫描 | `b77f8758c473120ef0f520a3f6d38dae42c1a66a9e17162feaa82b285959344c` |
| 连续跟踪前缀 | `219a14617cd5a858399f59e62013b83cd38dd54c79ddaf169274f7966d65a0bc` |
