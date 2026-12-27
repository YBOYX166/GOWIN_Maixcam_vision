# 第三条边能不能从现有双目图中独立量出

最新的 [32 帧弱边复核](V19_DIM_CONTOUR.md)在 36 个窗口中获得 20 个静止观察，但仍没有一组在两眼里同时确认两条外竖棱。该分支只记录证据，没有给工作站增加尺寸值。

## 结论和调用范围

当前 E99 现场只能确认两个可见面。下列试验都没能证明第三条边可靠，不能把条件解或姿态放进尺寸栏。它们位于验证目录，工作站不会调用。测试不传入盒子编号、长宽高、摆放距离或真值掩码。开发评估只用先前许可的 E97 开发组和空场，未使用封存盲测。

## 同一张图上的四种假设

[真机实验](../verification/v19_verify/corner_bundle_live.py)在 DIM42 上收 6 组，每组 8 对连续输入和硬件视差。组间不重复，每组所有分支共享同样的 8 个真实曝光，执行前后核对程序及板卡凭证。仅保留数值回执。

| 候选 | 问题 | 六组结果 |
|---|---|---|
| [共享棱与外侧边](../verification/v19_verify/corner_bundle_study.py) | 每条线的双眼明暗跳变是否够清楚 | 5 组左侧缺跳变，1 组外沿有歧义 |
| [接触线约束](../verification/v19_verify/base_hinge_study.py) | 箱底边缘能否提供第二个独立平面 | 5 组窄面原生视差粗糙，1 组外沿有歧义 |
| [横线和转角](../verification/v19_verify/optical_hinge_study.py) | 可见线条是否在两个相机中共同闭合 | 3 组闭合冲突，另有缺横边、缺上角或外沿歧义各 1 组 |
| [局部二维端点](../verification/v19_verify/vertex_end_study.py) | 阴影中能否按局部模糊轮廓恢复终点 | 同上，没找到合格的独立补充约束 |

几次拟合中，接触线的视差残差可以小至 0.03 像素，可用假设的闭合差仍为 2.07～4.24 像素。单独一条线看似精确，无法证明它真是箱角。不能把同一条投影边衍生出的多个长度当成多份观测。回执 `live_fold_20261227_041115_810564.json` SHA-256 为 `d6e7c3e4f064fd86537b0b9796e7aba8c0ed799adb4025424115034ebc117a04`。

## 六边外轮廓与消失方向

[独立解法](../verification/v19_verify/vanishing_study.py)先从粗定位取量化搜索区，再用左右外轮廓和硬件视差解三组方向。搜索区依赖现有定位，不能称为从全图独立找箱。[预测](../verification/v19_verify/silhouette_compare.py)和[评分](../verification/v19_verify/silhouette_score.py)分进程执行，固定算法、动态库与输入编号。拒测占分母，6 个空场单列误报。

| 方法 | 尺量开发 10 组出数 / 三边达标 / 五项达标 | 较早开发 11 组出数 / 三边达标 | 空场误报 |
|---|---|---|---|
| 现有 refine | 10 / 5 / 2 | 9 / 4 | 0/6 |
| 只用六边外轮廓 | 0 / 0 / 0 | 0 / 0 | 0/6 |
| 两者均出数才用新解 | 10 / 5 / 2 | 9 / 4 | 0/6 |

27 组内，8 组没有初始定位。剩余 19 组里，6 组轮廓多解，9 组找不到合格轮廓，4 组看不全六边。尝试新解的中位耗时 762 ms。现有算法在尺量开发组的三边相对误差中位数依次为 1.39%、1.14%、1.15%，第三边 P90 达 10.34%。该结果不能代表盲测、现场实时跟踪或 3 米达标率。

- 预测 `silhouette_predictions_20261227_042211_475295.json` 的 SHA-256 为 `e5ab2b5c7b9b736a67b8b098491c1a3845ae44232863471cc6aa6b4d27073157`。
- 评分 `silhouette_scores_20261227_042214_415434.json` 的 SHA-256 为 `68b2484ac3556f09fb59ac51a33b9da6c9795a5e4cc3c76f2105ea7f035cb367`。

## 额外试验，利用被遮住的背景测竖边

[极线上的背景条](../verification/v19_verify/background_strip_study.py)只在独立研究分支使用。从外侧可辨的远景纹理估计左右对应，再沿极线测试对应在哪一处停止。上下多个高度带分别取证，另一只眼必须独立观测到真实竖边，远近顺序和曝光稳定性仍须成立。已有边不能覆盖，某一半时间窗的约束不能借给另一半。算法不根据箱体尺寸推断背景位移。

合成 [10 个反例与正例](../verification/v19_verify/test_background_strip_study.py)通过。背景有非重复纹理时，左右两种遮挡的中心端点误差约 0.10～0.13 px。重复条纹、全黑、纹理断带、前后景视差太近和运动均拒绝。

04:36 用 8 组互不重叠的真机曝光同时运行 5 条分支，第三边仍为 0/8。8 个走到该步骤的独立半窗里，左右两侧共 16 次都报 `insufficient_background_texture`。另有窗口更早因横线或转角证据不足终止。这表明本次黑盒旁没有足够的背景纹理用于逐行校验。与单次合成成功相比，真机拒测具有更高决策优先级。在现场条件未变时，不继续降低纹理要求。数值回执 `live_fold_20261227_043657_146071.json` 的 SHA-256 为 `7cde1c4d65fde824f5aa742df4cdfc01525772a95b7ee38fd5e9db9389bdfcbd`。

```powershell
python -s -B -X utf8 verification/v19_verify/test_background_strip_study.py -v
python -s -B -X utf8 verification/v19_verify/corner_bundle_live.py proof19_本机编号 --count 8
```

## 地面交线、有限箱面和双目纹理转移

[开发预测](../verification/v19_verify/finite_compare.py)只看八帧和标定。三种新方法从同一个未经精修的初始观测起步，不能用 `refine` 补答。保存预测和依赖摘要后，另起进程[评分](../verification/v19_verify/finite_score.py)。没有打开盲测集。各列分母包含拒测，早期组没有精确中心距离。

| 方法 | 尺量组出数 / 三边通过 / 五项通过，分母 10 | 早期组出数 / 三边通过，分母 11 | 空地误报，分母 6 |
|---|---|---|---|
| 原方法 refine | 10 / 5 / 2 | 9 / 4 | 0 |
| [地面与墙面交线](../verification/v19_verify/floor_rim_study.py) | 0 / 0 / 0 | 0 / 0 | 0 |
| [有限面射线](../verification/v19_verify/solid_ray_study.py) | 1 / 0 / 0 | 1 / 0 | 0 |
| [加左右纹理转移](../verification/v19_verify/solid_ray_geometry.py) | 0 / 0 / 0 | 1 / 0 | 0 |

地面交线方案在 27 组里有 8 组上游拒测，6 组未通过独立地面核验，10 组缺少两侧支撑，2 组顶面不可见，1 组墙面覆盖不足。有限面方案沿[物理投影线](../verification/v19_verify/solid_ray_profile.py)枚举候选，用真实射线检查各可见面的支持范围。只有已测地面和两面证据齐全时才允许从双面分支发起闭合试验。合成箱体能通过，但三种新方法在真机开发数据中均未增加三边通过数。保留实验，不接入默认测量。

05:14 的[独立实板诊断](../verification/v19_verify/finite_live.py)只跟踪六个可见角点。10 组中 4 组初始边界不明确，4 组原生内部测点不足，2 组所有外沿假设均受反证。能检查的 6 组各分两半，12 个半窗的短面投影宽度左右中位约 16.5 / 20.9 px，对照宽面约 283 / 272 px。两条底边都有强对比，宽面外侧竖边在两眼的对比中位数都只有约 0.3 个灰度级，未取得双目边缘配对。短面外侧竖边的配对比例约 11.5%。这能解释为何能跟随主面，仍无法独立确认纵深。对比度统计只适用于这次摆位。没有拿聊天里出现过的尺寸填入模型，也没有把数值诊断当成闭合测量。

| 本机数值记录 | SHA-256 |
|---|---|
| `finite_predictions_20261227_051923_151487.json` | `f0b0d0f27b5b369ec95dc1a9d12fe5460494bd04def1a3ae3ed11a428a200fba` |
| `finite_scores_20261227_051925_467868.json` | `e2d10880b1d6bab93130f57937d5e7645cb05939763ea73b040c7def013fee25` |
| `finite_live_20261227_051444_775779.json` | `37c240d92422510a4227b3a9654ae9a45b5eef5e1dc0b2761321dbbd4eb31576` |

```powershell
$v = 'verification/v19_verify'
python -s -B -X utf8 "$v/test_floor_rim_study.py" -v
python -s -B -X utf8 "$v/test_solid_ray_study.py" -v
python -s -B -X utf8 "$v/finite_compare.py"
python -s -B -X utf8 "$v/finite_score.py" finite_predictions_本次编号.json
python -s -B -X utf8 "$v/finite_live.py" proof19_本机编号 --count 10
```

## 用地面和两面交线检查第三边

本轮用的是新固件 Bank42 的同一静态场景和已有走廊开发组。目标是查清双面线框距离能出尺寸还差哪条证据。这三条路线独立诊断，均未接入工作站决策。

| 路线 | 输入与约束 | 结果 |
|---|---|---|
| 空场差分找落地边 | 27 组 E97 开发输入，共 6 组空场。按数组摘要剔除自身，先在前景外做配准，再检验双目遮挡 | 8 组缺视图（含 6 空场），8 组地面纹理不足，10 组没有独立参照，1 组双目覆盖不足。没有一个可用区间 |
| 沿箱底检查地面拐角 | 28 组实板，每组 8 帧。宽面脚线推导候选支撑面，检查转角正交、交点与沿线弯曲 | 3 组运动拒绝，5 组边界歧义，16 组转角不符，3 组拐角起点不符，1 组弯折 |
| 用窄面边缘核实宽面上下沿 | 同样 28 组，各眼分别在两个半窗拟合短边，不用宽面候选反选窄面 | 22 组未能佐证原判，5 组无解，1 组运动拒绝 |

实板共 224 个不同曝光，取样期间接收重置 0 次。两条实板路线共用标定和同组原始观测，不能把它们加起来称作 56 个独立场景。结果说明这次摆位的线段不足以安全闭合。纸面印刷或投影能形成很强的假边，不能拿拟合的交点直接换算箱宽。空场分支也保留了全部失败，不用箱体本身来修正配准。

本机只留数字诊断。下表的散列用于复核这次回执，改动代码后的重跑必须独立编号。右侧没有匹配的箱体真值，不能从中推导尺寸准确率。

| 本机回执 | SHA-256 |
|---|---|
| `contact_cover_20261227_055249_113900.json` | `50c09452bd7b52ea792e207d33d70868585b50f55a43abf4c710544ffad20337` |
| `contact_sole_20261227_055242_943797.json` | `b99774cb234ae20a48d6be09ca542ada87b225dd140eac5743ea35119dc8b320` |

```powershell
$v = 'verification/v19_verify'
foreach ($test in 'reference_cover','sole_contact','cross_seam') {
    python -s -B -X utf8 "$v/test_${test}_study.py" -v
    if ($LASTEXITCODE) { throw $test }
}
python -s -B -X utf8 "$v/contact_observations.py" --corridor
python -s -B -X utf8 "$v/contact_observations.py" --live proof19_本次编号 --count 28
```

## 复现

前五个脚本是合成单测，合计 55 项通过。开发比较需要本机已核验的离线数据和光学库。后两行用上一步打印的文件名及本机有效的实板凭证，最后一行独占接收端。新版代码不得套用旧摘要。

```powershell
$v = 'verification/v19_verify'
foreach ($name in 'corner_bundle','base_hinge','optical_hinge','vertex_end','vanishing') {
    python -s -B -X utf8 "$v/test_${name}_study.py" -v
    if ($LASTEXITCODE) { throw $name }
}
python -s -B -X utf8 "$v/silhouette_compare.py"
python -s -B -X utf8 "$v/silhouette_score.py" silhouette_predictions_本次编号.json
python -s -B -X utf8 "$v/corner_bundle_live.py" proof19_本机编号 --count 6
```
