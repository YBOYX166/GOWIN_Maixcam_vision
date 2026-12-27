# V20 · 720p 自动建模的横向选择

[数字核心](V20_HD_CORE.md) · [真实开发组](V19_REAL_GEOMETRY_SELECTION.md) · [三视角操作](V20_MULTIVIEW.md) · [实拍任务 #2](https://github.com/canyu12343/-FPGA-/issues/2)

## 哪条路值得继续

优先让同一箱子在三个方向都留下可信测量，最后再选相容的三维形状。近处要找准顶面后缘，远处要分清窄面末端与遮挡。只增加拟合次数，或把所有角度当成等精度的读数，收益有限。

|证据与输入|单次建模|五项同时过线|共同三边及体积|限制|
|---|---:|---:|---:|---|
|同一批双目图经过 D96 RTL，原解|8/12|4/12|未评|合成曝光，真实 RTL 软件仿真|
|上述输入，连续角度和边缘复核|10/12|6/12|1/4|表中共同量为三次结果的一致性复核|
|上述输入，单次保守轮廓，三次保留候选再选|10/12|7/12|3/4|两项独立实验，均未上板|
|同一批图改用带噪解析视差，连续角度 → 保守轮廓 / 三次选解|7 → 7/12|5 → 6/12|1 → 2/4|仅替换像素深度与标志，校正图一致|
|原生 VGA 真实开发，既有精测 → 另试轮廓|19 → 19/21|2 → 2/10|没有严格三视角|三边 9/21 不变。其余 11 组缺实测中心距|

单次计长、宽、高、体积、几何中心至双目中点的距离，每项绝对相对误差严格小于该档内部目标。0.5、1、2、3 米依次为 1%、1.5%、2%、3%。一次有 8 对曝光。三视角按同一箱子同一底面分组，三次任一缺失计失败。共同结果只比较三边和体积，不混合不同姿态的位置。拒绝计入分母。空场另算，RTL 1 组、VGA 6 组均无误报。

**边界**　本页 720p 都是开发实验。用虚拟内参、30.4 mm 基线和恒等校正格网。没有实物 720p 标定、实拍距离或未见集成绩。VGA 只读 E97 白名单的 27 组原图和片上视差，19 个模型中没有一组因新分支额外成功。单独的轮廓候选在 VGA 因 23 个双面证据不足、2 个单平面、2 个视差冲突全部被否决。保留现用 VGA 主解。

## 连续曝光进入真实 RTL 后发生了什么

[驱动](../verification/v20_verify/optical_core/optical.cpp)只向已编译的 [RTL](../hardware/fpga_sys/hd_depth_path_v20.v) 输入左右原始灰度、有效时序和帧信息。13 组共 104 对，1280×720。每帧严格检查 921,600 个输出，读取双目校正灰度、原生 Q6、标志。逐曝光核对左右输入。经历硬件计算的结果和直接生成解析噪声的结果分别计分。后者不能代替前者。每个姿态另有相同实物印刷和独立曝光噪声。

|距相机|生成尺寸 mm|联合估计 mm|结果|
|---|---|---|---|
|0.5 m|282 × 132 × 159|未完成|15° 顶面长边约 272.1 mm，40° 和 65° 缺独立完整模型|
|1 m|315 × 137 × 166|314.898 × 137.024 × 166.021|四项通过|
|2 m|432 × 192 × 264|432.131 × 192.042 × 263.935|四项通过。原有 40° 俯视解长边只有 416.73 mm|
|3 m|432 × 192 × 264|419.116 × 195.092 × 264.809|四项通过，长边短约 2.98%，接近上限|

只测了四种距离各一个三视角样例，角度为 15°、40°、65°。半米采用虚拟宽视场，横向焦距 934.5 px，其余 1246 px。生成几何与实际镜头不同。三米结果不能承诺换镜头或低对比场景也通过。

## 更换焦距、摆角与表面后的压力测试

[独立生成](../verification/v20_verify/optical_core/rotation.py)两组矩阵。每组 20 个箱体配置各 3 个角度，加 6 个空场。第一组 16°、39°、64°，第二组 19°、43°、70°，按场景交替方向。第二组全用宽视场，换印刷种子及噪声。普通、薄、大号箱及有图案、弱纹理分别统计。都用解析带噪 Q6。目标出画或视差超范围时仍保留在分母。两组均属开发集。

|方案|第一组 60 次中五项过线|第二组 60 次中五项过线|第一组 20 套中四项过线|第二组 20 套中四项过线|
|---|---:|---:|---:|---:|
|连续角度主解|33|32|7|8|
|只用两侧外缘|31|27|7|6|
|有可信顶面保顶面，其余轮廓优先|43|36|11|10|
|保留主解各项否决的保守轮廓|41|35|9|9|
|全部观测完成后再选相容解|—|—|10|10|
|再要求旋转中心近似固定|—|—|10|10|

- 第一组保守轮廓多过 8 个，原通过全部保住。第二组多过 4 个，损失 1 个。例为零起始 44 的 3 米摆放，长边误差从 1.595% 降至 1.432%，短边由 1.506% 增至 3.073%，造成整项失败。全部空场均未成模。
- 只看返回者，第二组短边 P90 从 2.138% 升到 2.704%，体积 P90 从 3.503% 降至 1.979%。额外采用上一姿态作初值，两套三视角结果仍各 10/20。
- 另用 0°、32° 正斜混合的 80 个目标和 8 个空场作对照。只加连续角度未改变 47/80 成模、34/80 五项过线的结果。
- 离线 `joint` 会枚举有效分支。实际连续接收还须独立证明各候选属于当前姿态，且不能穿过单平面、运动、标定或冲突否决。离线可行数量不等于实时可发布数量。

## 实现在哪里

1. [连续方向](../software/host_pc/geometry_v11/v20/continuous.py)从已有离散方向出发，在反深度上细化有支撑的立面。用两个时间半窗检查轮廓外是否仍有同一块墙。单平面足以解释时不得拟合为箱子。
2. [外缘估计](../software/host_pc/geometry_v11/v20/envelope.py)沿实际竖直方向分带，双眼检查边缘方向一致性、内外视差和共用竖棱。遮挡或无效像素不提供背景证据。[保守入口](../software/host_pc/geometry_v11/v20/cascade.py)保留已验证顶面。另报的 `extent_first` 可能跳过原有冲突判定，不能用它替换生产入口。
3. [独立姿态关联](../software/host_pc/geometry_v11/v20/association.py)要求确认同一实物，检查视角差、换轴、跨度和双眼角点重投影。不同可信组合若形状有实质矛盾则拒测。[旋转先验](../software/host_pc/geometry_v11/v20/rotor.py)只允许首个原生完整解为后续提供初值，不循环喂入预测值。[协方差](../software/host_pc/geometry_v11/v20/pivot.py)单测校对边缘化与数值导数。

## 在新目录复现

从仓库根执行。已有结果在 `.sim_out/v20/optical` 下，原始结果目录禁止覆盖。已有默认模型时先跳过 build。按[核心文档](V20_HD_CORE.md)配置 Verilator 和编译器，按 [VGA 开发实验](V19_REAL_GEOMETRY_SELECTION.md)准备本机构建和 E97 白名单。使用计算机本次打印的 SHA-256 替换下方各项占位，预测耗时也写入记录，异机摘要会变化。先完成预测再按签名评分。

```powershell
$src = 'verification/v20_verify/optical_core'
python -B verification/v20_verify/test_pivot.py
python -B verification/v20_verify/core/run.py build
python -B "$src/drive.py" leftset 0 1 2 6 7 8 12
python -B "$src/drive.py" rightset 3 4 5 9 10 11
python -B "$src/compare.py" optical_ab leftset rightset
python -B "$src/grade.py" optical_ab SHA_BASE
python -B "$src/optical_turn.py" predict turns_ab optical_ab SHA_BASE leftset rightset
python -B "$src/optical_turn.py" report turns_ab SHA_TURNS

python -B "$src/rotation.py" fresh_a study
python -B "$src/turn_predict.py" fresh_extent fresh_a SHA_ROT
python -B "$src/turn_resolve.py" fresh_extent fresh_a SHA_EXTENT
python -B "$src/turn_grade.py" fresh_extent SHA_SELECT
python -B "$src/compare.py" front_analytic
python -B "$src/grade.py" front_analytic SHA_FRONT

python -s -B "$src/vga_predict.py"
python -s -B "$src/vga_grade.py" LOCAL_VGA_FILENAME SHA_VGA
```

换角度试验使用 `transfer` 代替 `study` 并新建两个互异批名。第一个对比脚本 `primary` 指原始 HD 解，`complete` 含连续角度补测。后续转角试验表中的 `primary` 从 `complete` 起步。后续 `guarded` 是单次选解，`joint` 是三次几何关联，不能将两个数字相加。

### 本机本次回执

仅列无图摘要用于本机比对。预测输入、逐项否决、候选编号、投影差和评分文件均保存在本机。实拍原件和逐组内容不得上传。下表最后两个文件来自许可的实拍开发试验。

```text
analytical_a/grade.json 1f67447612ff6246486700c07b503271d6ebc93057b2ae44ecd52ca9b4bef7d9
analytical_a/predictions.json 6ae0c2390788b6f941267fd055aeb7658c3614750e78b48bacd8ae79ba2ef587
optical_pair_a/grade.json 671b221a1d33bdde84b5aab0d7275977339eb40e014ad5915eb8e0133998143a
optical_pair_a/predictions.json e29243d7c8a7449c439e26d4070ba0e20c622371932ff4cb1e8355be5d163e3a
turn_native_a/model.json 09ced2a9b2541385e3816ee085f4f11cc5d6650247f00dd752329ec72409c147
turn_native_a/score.json e28e6c76112ac8e2eaa4fe689d7235f64f9fe166f546bd3bc2c95a1a5257476a
rotation_a/predictions.json e042ec9229f24b1f98883d4ed09cdc88d127e864a533ec939c5fcc01c541b802
rotation_a/score.json 0b7ab6f750140cf9be174014c2b7bd99a968cb57bc42a1d78fef4bbc91aed4bb
extent_study/predictions.json 680e8170fb5f0ec48bd4691b331d974ec74bc63acb53d4849bee4208bcb70387
extent_study/score.json 29cc7a76134a50435cc969e8a9a54b4c5dd0a219cc26a2464d8a456af441f461
extent_study/selection.json b9a83ed666873fc4eb4191a3f50991fec3e531260fe27dfda567cf86604a04bd
rotation_b/predictions.json c2103a0416a271a46e5494a41cde88eaed159771a590e49fcb2787101363e9c0
extent_transfer/predictions.json c8ca88a07ee44d9126a199a756fcfb99d3e08158d43f0f791982040ca13ef034
extent_transfer/score.json 5726bf8ff9611dcd0da5636163e550b13761249f72dea067e03dc143966d8395
extent_transfer/selection.json c5981cc0130e346bcfb6634f15c1d96abecfbc59afaf514308c26bc02746e367
v20_extent_20261227_160252_960972.json 3ed1ee328ff41b065250d4a152b2dcf2d8634f54223daa3c13e880bc7f1f7487
v20_extent_scores_20261227_160318_718070.json d398669e5c2b8fec95483bbba003dc878d062998b79acc91dbc610d914559529
```
