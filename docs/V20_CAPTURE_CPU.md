# 在主机上复核八对原图的开销

[自动转箱](V20_AUTOMATIC_WALK.md) · [最后一轮求解](V20_DIFFERENTIAL.md) · [原生帧校验](../software/host_pc/geometry_v11/v20/trackproof/contract.py)

## 保留所有检查

一个 720p 全量像素有 7 字节。原先依次解出两幅原图、重打包低带宽帧、核对视差合法性、无效数、排除数和逐像素可信位。[可选 CPU 扫描](../software/host_pc/geometry_v11/v20/trackproof/read7.cpp)每次处理一对相邻像素，单次遍历提供以上字段。全帧校验码、与当时 LIVE 的校验码对照、两眼原图的校验码和 SHA-256、跨组三停重复、后续 3 帧都由原有 Python 检查。相同类型、形状、地址、步长的原始只读视图可确认是同一段内存。重新传递、反转、拷贝的数据仍逐项对照内容，最终只信已冻结的字节。

[构建与加载](../software/host_pc/geometry_v11/v20/trackproof/packed.py)仅支持 Win64 和已有 MinGW。生成物只在本地 `.sim_out/v20/native/`。调用前显式构建，依据源码摘要选择文件、再核库文件摘要。默认不开，本机诊断可指定 `packed=True`，不可用时拒绝启动该模式。未运行 FPGA 工具链。

## 对照结果

- [3 项整帧测试](../verification/v20_verify/trackproof/test_read7.py)覆盖 256 种置信字节与视差端点、全部像素的原眼和 LIVE 字节、错帧校验、独立附带平面错位、错误可信掩码、不可接受的数组布局。8+3 一组中，原检查 373.67 ms，新检查 158.71 ms。曝光记录、两眼原始摘要、完整判定和后续 3 帧相同。一次对照不推算 10 分钟稳定性。
- 桌面模拟的 `--staged` 只在**模拟输入侧**预先投影无噪图块，尚未产生曝光、右眼历史或任何识别请求。每帧独立产生原来的噪声并核验全帧。两项等价测试检查镜头间字节、姿态转换与后续帧。使用 15,902,712 字节缓存，单独列准备时间，处理速率只评价这段回放。不能把节省的输入生成时间记为硬件或实际测量提速。

| 474 帧短停，其他参数相同 | 输入准备 ms | 三次接收校验 ms | 联合结果最早帧 | 许可帧数 | 平均回调/秒 | 最少 1 / 5 / 10 秒 | 进程峰值 MiB |
|---|---:|---|---:|---:|---:|---|---:|
| 原扫描 | 355.4 | 368 / 372 / 348 | 465 | 0 | 41.696 | 39 / 206 / 414 | 271.2 |
| 一次扫描 | 365.6 | 153 / 167 / 139 | 461 | 0 | 41.740 | 39 / 206 / 415 | 250.4 |

两次请求均为第 27、147、271 帧。最后一帧有箱为 460。第 461 帧移走后即使几何结果已返回，也不能发布。这里记录的是主机回调，未测屏幕刷新或实际硬件。前后 LIVE、历史和几何计划的 SHA-256 分别相同。

```text
LIVE  25e2e5984cbd6129121b7eb5b7d03a8299420b92bdd26b0adfba3d2cb208a6c4
OHX1  3126178241b6a943b603d5f38bb287fb7c986bc1d18020cf57a4a855e4e852f0
PLAN  764498ed9076f4be746a078f3ed8175f6637cf56969096393d51cee363ad412c
```

```powershell
# 首行只编译及测试一个 CPU 动态库
python -B -X utf8 verification/v20_verify/trackproof/test_read7.py -v
$p = 'verification/v20_verify/analytic_walk'
python -B -X utf8 "$p/test_walk.py" -v
python -B -X utf8 "$p/walk.py" --overlap --rebin --offload --staged
python -B -X utf8 "$p/walk.py" --overlap --rebin --offload --staged --packed
```
