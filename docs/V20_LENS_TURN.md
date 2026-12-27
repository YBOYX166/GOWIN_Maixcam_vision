# 720p 非理想镜头下的三角度对照

本轮专门检查早期容易被高估的成功率。只用开发用合成场景。没有读实拍盲测、使用神经网络、指定待测距离、设置识别框或按标签挑角度。控制算法只接收标定参数、采集组和本组的光学及 Q6 证据。场景尺寸、距离、姿态只供生成与独立评分。

## 输入与判定

[光线投射器](../verification/v20_verify/lens_turn/cartons.py)分别产生左右原始灰度。两镜头畸变不同，投射模型也有别于从独立合成棋盘估计的校正参数。箱面印刷随实物转动，另有易被误当外沿的印刷带。每个目标 3 姿态、1 空场。每组前 8 对估计，后 3 对检验。共 88 对，176 张单眼输入逐张校验互不重复。C++ 旧日志出现 dense repeat 字样，单独比对了原始字节、末两帧和全组摘要。校正走 32 行 Q4 网格，后续匹配来自 720p D96 Q6 逻辑的 Verilator 仿真。

2 米每项相对误差严格小于 2%，3 米严格小于 3%。单姿态检查 L、W、H、体积、距双目中点距离。早期三姿态对照仅评分共享 L、W、H、体积，拒测也留在分母。空场另外计误报。下表的样本单位不能相加。

| 方法 | 单姿态有模型 | 三边达标 | 五项达标 | 空场误报 |
|---|---:|---:|---:|---:|
| surface | 5/6 | 1/6 | 0/6 | 0/2 |
| panel | 5/6 | 1/6 | 0/6 | 0/2 |

2 米中间姿态的独立方法不一致。另两姿态给出范围后，第三姿态仍有多个互不相容的解，保留拒测。3 米的 surface 在同一批输入上可合并，旧版长、宽、高、体积误差依次为 **2.335%、5.866%、0.622%、8.636%**。换成共享中心、三角度独立求解，结果为 **2.106%、4.794%、0.522%、7.285%**。角度和中心约束有帮助，短边与体积仍然失败。panel 没有可合并的三姿态。保留这批数值作为后续不同方法的对照。

## 复现

在 Windows 项目根目录执行。先准备 [optical_warp](../verification/v20_verify/optical_warp/) 的 `optics` 校正与原生 Verilator 可执行文件，脚本会检查文件清单与网格。以下用新的空目录，所有摘要按自己上一条输出填写。各阶段写一次，原目录不覆盖。资源紧张时 `share.py` 按编号逐项运行，和 `optics_run.py ... run` 二选一。

```powershell
$dir='verification/v20_verify/lens_turn'
$job='lens_local_01'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -X utf8 -u "$dir/optics_run.py" $job setup
python -B -X utf8 -u "$dir/optics_run.py" $job prepare
python -B -X utf8 -u "$dir/share.py" $job
python -B -X utf8 -u "$dir/optics_run.py" $job finish
$raw=(Get-FileHash ".sim_out/v20/optical_warp/$job/receipts.json").Hash.ToLowerInvariant()
python -B -X utf8 "$dir/lens_predict.py" $job $raw local_seed_01
$one=(Get-FileHash '.sim_out/v20/optical_warp/local_seed_01/measure.json').Hash.ToLowerInvariant()
python -B -X utf8 "$dir/lens_grade.py" $job local_seed_01 $one
python -B -X utf8 "$dir/turn_predict.py" $job local_seed_01 $one local_turn_01
$turn=(Get-FileHash '.sim_out/v20/optical_warp/local_turn_01/turns.json').Hash.ToLowerInvariant()
python -B -X utf8 "$dir/turn_grade.py" local_turn_01 $turn
```

| 本机留存记录 | SHA-256 |
|---|---|
| lens_ring_b/receipts.json | `8803fa3712152e7665360bd32a55d32a42761bd1b7ffebfba8b0fbb1e7cb2d23` |
| lens_first/measure.json | `e5ee8d393b4ce536ff6f0d13b9051bff051825501158c1b186835bc0e6cd731b` |
| lens_first/scores.json | `92bf7320f36f7a504df0be24b8c409b0b427ff66da830be4b468e920aeb4a9ac` |
| turn_first/turns.json | `e383cf0b3873707677ee4d876b92c9eae26b2dd4a2612254a9c53121efe92b87` |
| turn_first/turn_grade.json | `d03305e43a614dd54860c24bf800c6ed15386f037265b1667d74da81989d7d7c` |
