# 720p 连续转箱开发序列与独立封存

[制作入口](../verification/v20_verify/movie/movie_stage.py) · [只读入口](../verification/v20_verify/movie/movie_reader.py) · [原始光学](../verification/v20_verify/material_set/README.md) · [校正与 RTL](V20_WARP.md) · [8+3 入站](V20_TRACKPROOF.md)

## 能回答的问题

以前重复少量模板的环回可以测收包与绘图压力，难以判断纸箱从画面边缘进入、停住、转动、再次停住和离开时会不会误锁。新套件给出一只纸箱的连续运动和 605 次独立合成曝光。算法只收到依次到来的像素和核查证据，由它自行决定何时申请历史帧、何时复核、何时清空旧模型。

| 范围 | 本工具的约定 |
|---|---|
| 光学 | 固定双摄、同一地面、一只非周期印刷箱，首版斜距在 1.3～1.55 米。相机和印刷纹理固定，转动期间底中心不变 |
| 过程 | 前后各至少 11 帧空场。纸箱沿地面从画面下侧斜向进入，再离开。三次静止各至少 155 帧，最后一次比前两次最长一段多至少 12 帧。两次转动各约 40 帧，起止角速度为零 |
| 采样 | 双目每次均为 1280×720 原生 Y8。静止段复用同一姿态的无噪声辐照度，逐眼逐帧重新抽取噪声与增益。运动段从当时的三维位置和角度重新投射双眼光线 |
| 支持窗 | 只用投影检查停稳时两侧壁和顶面。可见面中心附近能够容纳左目 11×11、右目 13×11 的采样窗口，另留像素取整余量。没有用识别结果筛选场景 |
| 视频时基 | 计划回放时基为 94,400,000 ÷ (3024 × 750)，约 41.6226 帧/秒。整段约 14.535 秒 |
| 仿真时基 | 55 次独立调用既有 `trial.exe`。每次均重新复位并装入同一份校正格网。每槽前 10 对行周期 1728，末对行周期 1280，用于检查紧凑输入。旧程序的日志末行固定写着 dense repeat，这里第 11 对也必须对应一组新输入 |

**605 次独立曝光属于合成开发验证。** 不能据此声明连续 605 帧无复位的 RTL 验收、现场同步或硬件帧率。光学使用离散时刻的静态投射，不模拟手部遮挡、滚动快门、积分期运动模糊或现场光照闪烁。每段只含一只箱子，三次姿态不能计作三只独立箱体。首帧至末帧的真实网络与显示时间由另行实测给出。

## 先做轻量验证

从仓库根目录依次运行两个独立 Python 进程。只读进程会拒绝同一个解释器中已加载的私有生成脚本。两项依赖原有的合成标定和已封存的 `optics` 构建文件。没有这些缓存时不能用 VGA 图像或主机生成的视差替换。

```powershell
$p = "verification/v20_verify/movie"
python -B -X utf8 "$p/test_movie.py"
python -B -X utf8 "$p/test_movie_reader.py"
```

[生成侧](../verification/v20_verify/movie/test_movie.py) 8 项通过，覆盖几何、角度顺序、连续性、窗口投影、稀疏传感器、初始承诺、分工和互斥。稀疏渲染只用 80×45，保留了原逐眼光线和噪声函数。[只读侧](../verification/v20_verify/movie/test_movie_reader.py) 7 项通过，覆盖 22 帧、末 11 帧和 605 帧次序、尾部截断、错序、重用、改动、回执不符及原有试验日志格式。只读单测采用 8×6 的微型传输夹具，模拟输入目录不产生正式回执。对应的[轻测记录](../verification/v20_verify/movie/checks.json)只记录这些检查。完整产物以负责人实际运行后输出的 `READY` 和独立复核为准。

## 正式生成与断点续跑

每套名称必须为 `movie_` 加 1～15 个小写字母、数字或下划线。生成物落在 `.sim_out/v20/optical_warp/<套件名>/`。单段原始输入 1,115,136,000 字节，硬件输出 3,902,976,000 字节，合计约 4.67 GiB，另占用少量日志、回执和格网空间。四套约 18.70 GiB，未计故障保留目录。建议先验证一段。若有新条件，再取不同名称各自启动，独立计分，不能按结果丢弃困难场景。

### 一次性初始化和第一对槽

```powershell
$p = "verification/v20_verify/movie"
$suite = "movie_a"
python -B -X utf8 "$p/movie_stage.py" init $suite
$initial = Read-Host "输入刚才 INITIAL 行末尾的 SHA-256"
python -B -X utf8 "$p/movie_stage.py" work $suite 0 1 --initial $initial
python -B -X utf8 "$p/movie_stage.py" shard $suite 0 --initial $initial
$first = Read-Host "输入刚才 SHARD 行的 SHA-256"
python -B -X utf8 "$p/movie_reader.py" $suite $first --shard 0
```

- `init` 只创建新套件。第一份 `start.json` 固定软件、RTL、仿真程序、相机、格网、605 条逐帧承诺和私有轨迹摘要。记录 `INITIAL` 并保存在预测进程之外。原始真值属于 `truth/`，不发给求解器。
- `work` 执行指定槽位，已封存槽先验后复用。若要将光学渲染和 RTL 分开，可先将 `work` 换成 `raw`，同一槽再用 `work` 校验并完成硬件计算。`verify-rays` 将重新渲染所选槽并逐字节比较，成本较大，适合争议复核。
- `shard` 的参数取 0～27。第 k 片覆盖第 2k、2k+1 槽，最后一片只有第 54 槽。每片保持原始全局帧序号，不重新编号。首个 22 帧分片适合先检验传输与启动顺序，不能承担三姿态评分。

### 两路或三路分工

将下列命令分别交给两个进程，使用相同 `$p`、`$suite`、`$initial`。三路时三条命令的 `--num` 都改为 3，另加 `--index 2`。一次只启动对应路数，不要把下列命令在同一终端内顺序运行后宣称并行。

```powershell
python -B -X utf8 "$p/movie_stage.py" work $suite --num 2 --index 0 --initial $initial
python -B -X utf8 "$p/movie_stage.py" work $suite --num 2 --index 1 --initial $initial
```

槽位归属等于槽号对 `--num` 的余数。重启时可更换进程数。所有工作进程对同一槽使用操作系统互斥锁，每个槽拥有独立的临时目录。光学、RTL 日志、输入输出一致性、传输摘要全部通过后，同盘原子改名为 `slotNN`。进程异常终止会释放锁。若上一轮的 RTL 子进程仍占用目录，应等待其结束。未完成的文件移入当前套件的 `.interrupted_*`，经核实的原始输入保留复用。已封存目录和回执拒绝覆盖。

每次重计算前沿用 `target.room()`，如检测到 PDS、可用物理内存不高于 2 GiB、可用虚拟内存不高于 5 GiB 或 D 盘余量不足 3 GiB，该进程停止。释放资源后重发相同命令。不要为赶进度跳过校验。

### 汇总与独立回读

```powershell
python -B -X utf8 "$p/movie_stage.py" status $suite --initial $initial
python -B -X utf8 "$p/movie_stage.py" finish $suite --initial $initial
$seal = Read-Host "输入 READY 行末尾的 SHA-256"
python -B -X utf8 "$p/movie_reader.py" $suite $seal
```

`status` 仅列目录进度。`finish` 逐槽核验并按帧顺序写 `receipts_00.json` 至 `receipts_27.json` 及完整 `receipts.json`。完整回执要求 1,210 个单眼原始图摘要均独立，同时检查全部原生帧和 20 位 LIVE 的 CRC 不重用。CRC 碰撞也会保守拒绝。CRC 只用于查错。

## 交给发送端和评分端

接收与识别分开，真值只能在预测结果冻结后由独立评分进程读取。下面的 `suite`、`seal` 分别为套件名和本次完整 `READY` 摘要。若只检验局部分片，两个调用都提供相同的 `shard=k` 和对应分片的 `SHARD` 摘要。

```python
import sys
sys.path.insert(0, "verification/v20_verify/movie")
import movie_reader as mr

m = mr.info(suite, seal)
for i, image, cam, slot_sha in mr.frames(suite, seal):
    j = i - m["first_index"]
    assert image.shape == (720, 1280) and not image.flags.writeable
    prepare_for_sender(i, image, m["native_crc"][j], m["live_crc"][j], slot_sha)
```

`prepare_for_sender` 为调用方的预编码函数。也可以用 `mr.load(suite, seal)` 每次取得 `(槽号, 11 张只读图组成的元组, 相机, 槽回执)`。主机在开始计时之前应耗尽整个迭代器，校验每槽输入、全部像素和运行日志。只调用 `info` 并不完成像素复核。原始映射只读。应分块编码并按需引用，避免将完整 605 帧多次复制到内存。

- `m["cam"]` 为实际生成时的校正内参和标定基线。`m["grid"]` 提供 29,808 字节绝对 Q4 格网。`m["grid_sha"]` 是真实 LUT 字节的摘要，与带控制头的格网数据包不同。`m["source"]` 是对应作用域公开回执的摘要。
- `m["live_crc"]`、`m["native_crc"]` 分别覆盖 20 位 LIVE 帧和完整 7 字节帧的载荷。若检测器申请的首帧偏移为 j，向 [trackproof](V20_TRACKPROOF.md) 提交 `native_crc[j:j+8]`、`live_crc[j:j+11]`。申请时机必须由实际观测决定，不得按槽或分片边界触发。
- 原有 trial 的帧号每 11 张重新从 1 开始。回放器使用全局曝光序号安排虚拟发送时钟，明确标记源为独立 RTL 槽拼接的合成影片。不得将该时钟当作真实传感器时间戳或提速替代数据。
- 独立评分进程在确认完整公开回执和预测封签之后，才能调用 `movie_stage.private_plan(suite, seal)`。返回的 `plan["frames"][i]` 只供评分使用。它包括 `index`、`phase`、`stop` 和 `object`。静止项的 `stop` 取 0、1、2，其余为 `None`。空场的 `object` 为空。非空时包含三边、体积、左目参考下的三维中心、角点、双目真实中点至中心的斜距。移动段仍有逐帧真值，不能代替静止八帧与三张复核。独立评分时应保留误起模、错锁、取消、拒测、末帧后残留及所有未完成请求。
- 公开读取器不导入运动计划或私有生成器，并检查同一解释器已加载的冲突模块。部署时仍须隔离 `truth/` 与评分权限。文件承诺可以检测来源变化，不能阻止有相同文件权限的人主动翻看未隔离目录。生成物只放本机，不上传到 Git。
