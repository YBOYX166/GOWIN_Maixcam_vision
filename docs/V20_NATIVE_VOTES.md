# 原生视差上的邻点复核

[进度](V20_PROGRESS.md) · [顶面冲突](V20_SUPPORT_AUDIT.md) · [三停联合](V20_CONSTRAINED.md) · [试验目录](../verification/v20_verify/paired_votes/)

**8 和 12 像素的对称点能降低合成立面的误差，却没有增加三停的通过数。** 本试验只在副本里替换已有观测，未改变原生点云、板上输出、拟合结果和工作站的拒测规则。

## 不提供模型深度的复核

[生成器](../verification/v20_verify/paired_votes/predict_votes.py)沿用前次合成对照的投影位置。每个曝光中的地址去重后只处理一次。同一帧只给原生 Q6 和 LIVE 能传的置信位，禁止使用全分辨率左右灰度、模型期望深度、后续帧及真实角点。先保存变化的原码和完整地址校验，再独立评分。七套共 63 个曝光、187,883 个地址，预测清单 50,665 字节。单帧地图和两眼原图均没有复制到新目录。

1. [双向邻点](../verification/v20_verify/paired_votes/opposite.py)利用平面视差沿直线近似线性这一性质，检查 8 个方向。近邻在 2、4 像素，远邻在 8、12 像素。距离指坐标差绝对值的最大值。两端差不超过 0.75 像素才投票。两个距离都要有票，合计至少 4 票、涉及 3 个方向、通过比例至少三分之二。距原码超过 0.75 像素时才考虑替换。中点只用于投票，最终码必须是实际观测到的邻点码。
2. 若近邻同一个方向在两种距离、正反两侧都支持中心，保留中心以保护细线。`both` 还要求近邻和远邻分别确认，且候选相差不超过 0.375 像素。
3. [周边连通检查](../verification/v20_verify/paired_votes/native_mode.py)考察中心 9 × 9 以外的 16 个小块。强多数还要接受连通性复核。`agreement` 要求这种检查和 `both` 都愿意改码，且彼此一致。真实的小斑块可能与局部误配不可区分，这些检查都不能代替边界真值。

## 两套独立判据

先用[固定模型重放](../verification/v20_verify/paired_votes/audit_votes.py)。各方案只在原检查地址替换，不改变其他像素。重查每停三帧的两次面检查及外沿，并复算父版本的整组结论。7 个空场沿用原记录，本次没有重测空场。然后[独立射线评分](../verification/v20_verify/paired_votes/ray_votes.py)才读取生成器的几何，求取两眼都能看见的最近表面。只评估 5 套同物的 45 帧，共 19,931 个顶面点和 116,766 个立面点。单位均为像素。

| 方案 | 顶面改点数 | 顶面 MAE | 顶面 >3 | 立面改点数 | 立面 MAE | 立面 >3 | 立面越过 0.75 界线的改好 / 改坏 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原始 | 0 | 3.131914 | 2,979 | 0 | 0.224782 | 495 | 0 / 0 |
| 近邻 | 56 | 3.130099 | 2,980 | 502 | 0.220750 | 493 | 423 / 3 |
| 远邻 | 26 | 3.130606 | 2,979 | 5,051 | 0.157723 | 270 | 4,799 / 0 |
| 两种距离都确认 | 1 | 3.131859 | 2,979 | 373 | 0.221453 | 495 | 364 / 0 |
| 连通检查 | 0 | 3.131914 | 2,979 | 0 | 0.224782 | 495 | 0 / 0 |
| 连通和两种距离均确认 | 0 | 3.131914 | 2,979 | 0 | 0.224782 | 495 | 0 / 0 |

远邻分支让立面 MAE 下降约 29.83%，但只改变了顶面 0.13% 的点。0 次改坏限于上表的 0.75 阈值及固定地址，不能推断所有点的误差都只降不升。各分支在同一批地址的逐帧结果都未变化。同箱三项同时通过 33/45 帧，整停 10/15，整组 1/5。换箱组也能过 15/18 帧，原有身份否决继续生效。两种情况的交付均为零。

两种距离合并计算的 Python 稀疏查询中位为 26.32 ms，连通分支另需 67.97 ms。这些是本机受负载影响的参考实现用时，尚未跑全图。即便去掉连通分支，也不能把它放在每帧 25 ms 的展示路径里。

## 放回 216 对实拍后是否值得换解

E97 开发组包括 21 次有箱和 6 次空场，每次静置 8 对。先[冻结预测](../verification/v20_verify/paired_votes/dev_compare.py)，再用另一个进程读尺量。在[求解副本](../verification/v20_verify/paired_votes/dev_refit.py)试用远邻，最终验收仍查原生观测。370,673 个待核像素中只改了 284 个，约 0.077%。19 个原模型中有 16 个采用了新提案。第四项是体积，第五项是中心斜距。拒测计入分母。

| 主解 | 三边，原 → 加远邻 | 四项 | 五项 |
|---|---:|---:|---:|
| 单次精测 | 9 → 9 / 21 | 4 → 4 / 21 | 2 → 2 / 10 |
| 转面后用斜率 | 10 → 10 / 21 | 6 → 6 / 21 | 2 → 2 / 10 |
| 转面后保留绝对视差 | 11 → 11 / 21 | 4 → 4 / 21 | 2 → 2 / 10 |

单次最差边的百分误差中位从 2.396% 变为 2.387%，P90 同为 10.176%。合成立面残差下降没有带来实拍合格数增加。停用邻点替换。[CPU 内核](../verification/v20_verify/paired_votes/wide_cpu.py)只做了四项等价性单测，未用于计分或工作站。

[亚像素周期试验](../verification/v20_verify/subpixel_phase/check_transfer.py)用前四帧地面拟合一像素周期的正弦偏差，后四帧换区检验。共有 14 组前后都能估计，只有 7 组同号。下表为各组中位绝对残差的中位数，单位 px。前后沿用同一个八帧区域，只能检验区域内重复性。保留原有标定和原码。

| 表面 | 可用组数 | 原码 | 试验校正 | 打乱相位 |
|---|---:|---:|---:|---:|
| 地面 | 15 | 0.2457 | 0.2464 | 0.2439 |
| 箱体立面 | 6 | 0.3439 | 0.3495 | 0.3458 |

本机完成 01 号实拍对照。复现只用新编号和已有 E97 开发缓存。

~~~powershell
$r = 'verification/v20_verify'
$id = '02'
python -s -B -X utf8 "$r/paired_votes/dev_compare.py" predict $id
if ($LASTEXITCODE) { throw '预测失败' }
$seal = (Get-FileHash ".sim_out/v20/dev_votes/$id/predictions.json").Hash.ToLowerInvariant()
python -s -B -X utf8 "$r/paired_votes/dev_compare.py" score $id $seal
if ($LASTEXITCODE) { throw '计分失败' }
python -s -B -X utf8 "$r/subpixel_phase/check_transfer.py"
~~~

- 预测 `b2e02e4b69ba83992592d1863a8b65742592420fd465755dd9ed2682d704ff6a`
- 评分 `60c242be13f1ba5c5b3f9077d57ddcebcd60cab0d50f76555a50eded505f6488`
- 周期试验输入版本摘要 `ea40effc9a530703752d990cbde21da96da5d8d1a5f0d82faa7c82a6208ed49c`

## 复核命令与记录

前四个测试不依赖实拍图片，合计 27 项通过。其后需原合成缓存和已冻结的 `prediction_constrained01`。示例编号 02 应选尚未使用的两位数。三个步骤分别检查输入摘要，文件已经存在时停止。

~~~powershell
$r = "verification/v20_verify/paired_votes"
$env:OPENBLAS_NUM_THREADS = '1'
$env:OPENCV_FOR_THREADS_NUM = '1'
foreach ($n in 'opposite','native_mode','predict_votes','audit_votes') {
    python -B -X utf8 "$r/test_$n.py" -v
    if ($LASTEXITCODE) { throw "未通过 $n" }
}
$id = '02'
$path = ".sim_out/v20/paired_votes/$id"
python -B -X utf8 "$r/predict_votes.py" $id
if ($LASTEXITCODE) { throw '无完整预测' }
$a = (Get-FileHash "$path/index.json").Hash.ToLowerInvariant()
python -B -X utf8 "$r/audit_votes.py" $id $a
if ($LASTEXITCODE) { throw '复核失败' }
$b = (Get-FileHash "$path/audit.json").Hash.ToLowerInvariant()
python -B -X utf8 "$r/ray_votes.py" $id $a $b
~~~

01 号预测、复核和独立评分峰值工作集分别为 121.67、143.81、122.16 MiB。对应 SHA-256 如下。

- 预测 `d2cef456e346fb747f7fa85b3200531ec712e84ebaa769592c4aa845a85cc616`
- 重放 `23c1bd0a79830da3704fd4d190e757e4930ced651debb185c18aa511fc315c4b`
- 几何评分 `87375941567562af2cc3106d9bfa028850e29ef079f64ce8678445dbe950ce3d`
