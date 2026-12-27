# V20 · 用水平面补足近距箱体，检查假顶盖

[主光学基准](V20_OPTICAL_COMPARISON.md) · [三姿态链路](V20_TURN_LINK.md) · [实拍对照](V19_REAL_GEOMETRY_SELECTION.md) · [采集任务 #2](https://github.com/canyu12343/-FPGA-/issues/2)

## 选型结论

新增的 `surface` 是 **720p 离线候选**。在逐像素运行真实 RTL 的 12 个合成姿态中，五项同时过线由 7 个增至 10 个。提升来自半米这一只箱子的三个摆法。在已有 640×480 实拍上，新增分支未产生一例合格的新解。VGA 工作站保留原默认路径。禁止用这组 720p 数字代替真实相机成绩。

一组为一次静止摆放，含连续八次独立曝光。比较前固定合成投影、解析 Q6 扰动、RTL 输入和原模型。预测器与评分器分离。开发线在 0.5 / 1 / 2 / 3 m 分别要求每项相对误差严格小于 1 / 1.5 / 2 / 3%。单次五项为底长、底宽、竖直高度、体积、双目光心中点到箱心距离。三视角共用四项，三次姿态的空间坐标和距离各自保留。所有拒测都留在分母，空场另计。同箱不同摆放有相关性，样本很少。无盲测，无上板。

|输入与对照|单次建模|三边同时达标|单次五项达标|三次联合四项达标|空场误报|
|---|---:|---:|---:|---:|---:|
|720p 合成双目经 AD-Census、5 路 SGM、Q6、ZNCC11 的 Verilator，原选解|10/12|7/12|7/12|3/4|0/1|
|相同像素，加水平面候选|12/12|10/12|10/12|4/4|0/1|
|解析深度压力集 A，原选解|44/60|42/60|41/60|8/20|0/6|
|A 加水平面候选|45/60|43/60|42/60|8/20|0/6|
|解析深度压力集 B，原选解|40/60|35/60|35/60|9/20|0/6|
|B 加水平面候选|43/60|38/60|38/60|10/20|0/6|
|实拍 E97，原选解与新增候选两者相同|19/21|9/21|2/10|没有合格的连续三视角|0/6|

`base` 指旧的受限选择器，`preferred` 优先采用满足全部条件的水平面候选，`rescue` 只在旧解缺失时补。仅补缺在 Verilator 组为 9/12。联合结果分别取 `pair`、`joint`，两者都保留同一套可见性和替代解一致性检查。解析组的 Q6 由几何模型生成，不能给硬件记分。实拍中有 11 次只具备三边和体积参考值。有卷尺距离的 10 次另计五项。

### 720p 三次联合的误差

|标称距离|估计底长 × 底宽 × 竖高，mm|底长误差 %|底宽误差 %|竖高误差 %|体积误差 %|
|---|---|---:|---:|---:|---:|
|0.5 m|281.874 × 132.048 × 158.942|0.045|0.036|0.037|0.045|
|1 m|314.961 × 137.204 × 166.058|0.012|0.149|0.035|0.171|
|2 m|432.131 × 192.042 × 263.935|0.030|0.022|0.025|0.027|
|3 m|419.116 × 195.092 × 264.809|2.983|1.610|0.306|1.118|

3 m 长边只剩约 **0.017 个百分点** 裕量。单次失败仍有 2 m 的 40° 和 3 m 的 15°。直接追求四组全过会掩盖远端长边偏短。VGA 中单独用水平面会全拒。多数候选顶面在投影的短方向不足 12 像素，或可追溯的视差没有覆盖足够多的位置。降阈值会放过伪顶盖。

## 为什么先找顶面

1. [roof.py](../software/host_pc/geometry_v11/v20/roof.py) 把可信视差反投影为离支撑面的高度。竖直面上的点分散在不同高度，水平面的点集中在同一个高度。只把命中的原始视差地址用于求解，形态学连接只用于分组。高度峰和最小面积矩形提供起点。
2. 沿投影边的法向在左右眼分别找轮廓，对候选同步优化平面内四边位置、朝向和高度。`top` 要求顶面和至少一面竖墙。`facets` 只允许顶面提供初值，真正拟合要求两个独立竖面。双目遮挡、可见性、边界外延和末帧 Q6 都要核对。
3. [surface_policy.py](../software/host_pc/geometry_v11/v20/surface_policy.py) 保留原始否决。旧顶面 Q6 不足时，只有双竖面独立成立才能补。已有尺寸和候选任一边比例相差超过 1.08 倍时放弃替换。
4. 在 A 组第 25 号姿态，印刷横带曾让 166 mm 高的箱子看起来只有约 31 mm。[airspace.py](../software/host_pc/geometry_v11/v20/airspace.py) 用两个互不重叠的四帧集合交叉检验顶盖上方。视差向正负各扩 0.5 像素，保守计算整段射线对应高度。若整段仍在顶盖上方、且投影范围与底面竖直延伸区重叠，就统计该 8×8 像素格。两个集合都有至少四个共同占用格、跨行跨列，才判上方仍有实体。该例由此独立否决，保留旧解。这个检查只会拒测，不能证明尺寸正确。
5. [joint_turns.py](../software/host_pc/geometry_v11/v20/joint_turns.py) 允许为同一姿态保留多个有实测支持的候选。切至新姿态之前要在新鲜 LIVE 图中再次核实，三次完成后检查所有彼此兼容的解释。新增 `--solver surface` 由调用者显式选择。第 4、6、9、10、11、12 号六次直接调用在线求解入口，返回角点、尺寸或拒测均与分离评估吻合。新支路自身耗时中位约 381 ms，仅指这 13 个 RTL 样本的初次求解，不含原算法、空域复核、网络回传和显示。

## 怎样复现

从仓库根按[主光学基准](V20_OPTICAL_COMPARISON.md)先跑出 `optical_ab` 和 `turns_ab`。下面的大写参数均换成本机上一步输出的摘要。批名不能覆盖，开始前关闭其他重型任务。实拍脚本需要本机许可的 E97 和既存的原解回执。队友无需为复现上传实拍。

```powershell
$s = 'verification/v20_verify/surface'
python -B "$s/test_surface.py"
python -B "$s/test_airspace.py"
python -B "$s/surface_predict.py" rough_ab rtl optical_ab SHA_BASE turns_ab SHA_TURNS --native leftset rightset
python -B "$s/air_review.py" checked_ab rough_ab SHA_ROUGH optical_ab turns_ab --native leftset rightset
python -B "$s/surface_score.py" checked_ab SHA_CHECKED

python -B "$s/surface_predict.py" rough_more study fresh_a SHA_ROT fresh_extent SHA_SELECT
python -B "$s/air_review.py" checked_more rough_more SHA_ROUGH_MORE fresh_a fresh_extent
python -B "$s/surface_score.py" checked_more SHA_CHECKED_MORE

python -s -B "$s/vga_surface.py"
python -s -B "$s/vga_surface_score.py" LOCAL_VGA_FILE SHA_VGA
```

压力集 B 对应 `transfer`，使用同样步骤和独立批名。以下每行按初始预测、复核预测、复核后评分的顺序列本机摘要。旧预测中有耗时，重跑时以当次打印值为准。

```text
rtl b5e56567616fa240414defd70658d647e4f1ffd8968acaa0bdfbed6925e6148a a42d0f77cedc3cce92beef1c6d4f111b326f52a10ba27283afada521d9bb25db 4c8949b5372e1d8bca30ae41bd9663c67e60c7de5881d1611131c67a51bfe061
study 909b8e210cdba0c90c6888c3d0387877c0514518d146f6dfb9c4a4d145e360a8 bbd324965fdba79824b8153d00ac88ecda7cf3d2481a4a11f6543a143458fe9f 89c5eb03439b50099ba2c7cf1158db0e2410e777fccbc483f267bc57639ee08d
transfer 28c5303c3ae885266331f3e4b899cb4d960ea19b5f6f133a19637719df9c6eaf 2279385e0c3095885f9692ff889b86c6b5a29d5db7596047c583f16fc3f99c7b 363d315b352218c72c73b986df80862127732b814c14a763b0c6068cf08c5544
v20_surface_20261227_165740_118071.json 9b802fd31b689d3f0d06b743805edc51f20eff196753d4f2f9cf2d30225d3662
v20_surface_scores_20261227_165758_453273.json 8416c455d57fe3a122e88ae43748f6aafcfbbeee9691db63af339ad5590d251e
```
