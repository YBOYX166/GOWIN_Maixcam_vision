# v19 可选位姿求解内核

这项加速面向 E99、42 帧档、已注册且启用 `--split-surface` 的精化工作站。它缩短取到当前帧光学边线和 FPGA 原生视差后，求解箱体位置与形状变化的 CPU 时间。相机采集、UDP 接收、首次搜索、遮挡判断、测量放行和页面绘制仍各自独立。

## 构建与检查

在仓库根目录使用项目 Python 环境，先按原有流程准备光学模块依赖。按需显式构建。

```powershell
python -s -B -X utf8 -u verification/v19_verify/test_pose_kernel.py --build -v
```

本机需要 Windows x64、运行环境确认可用的 AVX2 以及 `D:/computer/mingw64/bin/g++.exe`。无动态库或缺少已确认的 AVX2 支持时，工作站保留原有 NumPy 算法。导入、启动和 `connect()` 均不会启动编译器。不带 `--build` 只验当前环境。

```powershell
python -s -B -X utf8 -u verification/v19_verify/test_pose_kernel.py -v
```

离线测试没有相机、网卡或历史图片依赖。注意查看 `skipped`。环境未准备时，原生用例会标为跳过，不能据此记录原生通过。首次成功构建后重启原有工作站进程，让它重新检查本机缓存。需要回到旧算法时，使用原有未启用 `--split-surface` 的启动方式即可，不必删 DLL。

## 版本与完整性

- [Python 接口](../software/host_pc/geometry_v11/v19/pose_kernel.py) 和 [C++ 实现](../software/host_pc/geometry_v11/v19/pose_kernel.cpp) 共用固定 ABI。试验和工作站共用这一份 C++ 源码，各自编译到不同的本地目录。
- 首个本地版本位于 `.sim_out/v19/pose_kernel/pose_kernel_5105595c991bcf07c917.dll`，对应 SHA-256 为 `14d6e3b0b2b8d11093786deefa5bdb44e62bb3faf084a9a5f469dd042eb6c936`。这个值仅记录本次工具链产物。
- 文件名取 C++ 文件摘要和完整编译选项的组合摘要前 20 个十六进制字符。更新源码或选项会生成新名称。存在旧版本时不覆盖，禁止从 PATH 查找同名 DLL。
- 加载前检查目录重定向、模块与同名 SHA-256 回执、当前 C++ 源码。随后运行非对角正则、零权重、换列和无支撑自检。单边残缺、摘要不符或自检不通过会报告错误。本地摘要用于检测损坏，不能代替独立可信发布签名。

## 工作站接入

[跟踪入口](../software/host_pc/geometry_v11/v19/track_session.py) 在 `open_faces`、42 帧档、E99 同时满足时连接一次。普通 30 帧档、未开双面模式的 42 帧档和原有审计路径不自动加载。工作站的 `open_faces` 还受既有注册、精化和时域检查约束。内核独立于 `fast_track`。

[会话](../software/host_pc/geometry_v11/v19/session.py) 在确认新候选属于当前段后，分别调用以下接口安装本会话私有锁。其他会话和原始 Differential 类不受影响。

```python
from . import pose_kernel

# 仅在已选择的会话初始化一次
self.pose_kernel = pose_kernel.connect()

# 接受完整关键帧时
pose_kernel.install(self.live.lock, self.pose_kernel, self.stats)

# 接受局部双面候选时
pose_kernel.install(probe.lock, self.pose_kernel, self.stats)
```

`connect()` 返回空时安装函数保持原样。对已安装、没有 Differential 或自定义替代对象的锁不会重复安装。Follow 和 Measure 共用同一把完整锁。局部双面 Probe 始终仅输出当前帧六个可见角点和对应支持信息，无法凭求解器输出获得尺寸发布权。

## 统计与验收

| 统计字段 | 解释 |
| --- | --- |
| `pose_kernel_sha256` | 会话成功连接的 DLL 摘要。证明加载，不能说明命中次数 |
| `counts.fast_pose_steps` | 原生计算九参数返回成功次数，包含局部、移动、静止和双面内部调用 |
| `counts.portable_pose_steps` | 计算结果距离原门槛 0.31 或 3 不超过 10⁻⁸ 时，重新用原始 NumPy 计算再交原判据的次数 |
| `counts.rejected_pose_steps` | 输入失效、旧标定、非有限、秩亏或底层拒绝次数。拒绝后不会通过 NumPy 重新尝试同一个失效解 |

这些次数不能作为任何一条 FPS 统计。一次曝光可能试多个配准方式，数值求解成功仍可能被当前帧原生视差、边线、时间、折面或遮挡检查撤回。姿态、双面和完整三边必须分别以最终发布的合规帧计数。

[数值和微基准记录](V19_FAST_POSE_TRIAL.md) 包含首次 CPU 周期及墙钟分布。固定关键帧和重投影求解器 P95 分别由约 2366、2413 微秒下降到 417、439 微秒。该组试验与工作站实际耗时的统计范围不同，不能换算成整机帧率。

[安装测试](../verification/v19_verify/test_pose_kernel.py) 另行检查未安装与受损版本、默认路径、当前帧重投影和撤回、零支撑、旧标定、临界值、局部双面六角点。上线还需要完成整条工作站链路的有效帧核验，尤其是失联后的新段、低纹理退化及首次重建延时。
