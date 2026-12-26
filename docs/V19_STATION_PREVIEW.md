# 双目工作站的深度、点云与双面观察

## 给操作者

副屏仍然直连 FPGA 的 HDMI OUT。电脑从独立千兆网口收原始左右图、校正像素、Q6 和校验证据。副屏没有经过网页转发。下文只验证板内扫描计数及电脑画布，无法单凭它判定副屏线材或显示器是否正常。

1. 使用已通过实板核验的 E99、42 档固件。关闭占用 UDP 52010 或 COM9 的旧预览。板卡断电后需要重新确认当前 SRAM 和凭证。
2. 在根目录执行下面第一条命令。只想测速就执行第二条，两者不能同时开。增强模式显式选择双面观察及帧头预读。启动时不会下载固件，不会保存双目图像。
3. 首张通过帧号、CRC、标定和硬件坐标检查的实拍图到达后显示深度和点云。后续允许切换视图。出现撤销或身份不符时清空观测，不沿用上一个纸盒。

```powershell
pwsh -NoProfile -File verification/v19_verify/station.ps1 -Enhanced
pwsh -NoProfile -File verification/v19_verify/station.ps1 -Bench -Enhanced -Seconds 60
```

[选择逻辑](../verification/v19_verify/station_profile.py) 同时核对固件系列、物理采集档、接收接口和本机凭证。只支持已验证的 OSR2 Guard42、DIM42 与 OSR3 Guard42。OSR3 还要求接收桥的独立见证。若上板后又尝试过下载，不能沿用旧记录。未核验时禁止自动换到示例图或旧启动器。

## 怎样解读结果

| 页面证据 | 可以说明 | 仍然不能说明 |
| --- | --- | --- |
| 当前深度与非空 XYZ | 这次曝光的硬件深度到了浏览器 | 任意点都有可信深度 |
| 六角点的相邻双面 | 两个面在这次曝光有观测，隐藏部分未补全 | 能出体积或合格尺寸 |
| 姿态跟踪 | 当前帧验证了位置与方向 | 可以复用关键帧尺寸 |
| 完整新模型 | 三条边通过本帧几何检查 | 已通过实物尺量精度验收 |

## 实测和限制

同一 DIM42 板卡，实拍黑盒，校正双目、深度、非空点云和表面检查同时开启。两次均启动一个独立后台浏览器。下表每段统计 60 秒，驱动丢弃以报文计，采集至页面的缺口以曝光帧计。

| 统计 | 常规调度 | 工作站进程树限定在逻辑核 1 至 7 |
| --- | ---: | ---: |
| 对应回执末段 | 034916_539030 | 035134_475172 |
| 同期串口见证 | 2521 | 2521 |
| 没收全 / 分析跳过 / 分析后未绘 | 108 / 85 / 22 | 6 / 0 / 5 |
| 驱动丢弃报文 | 73636 | 2505 |
| 新画布且带非空点云 | 2306 | 2510 |
| 每秒新画布 | 38.43 | 41.83 |
| 最差滑动 10 秒 | 264 | 413 |
| 浏览器每秒双面结果 | 28.40 | 35.12 |
| 每秒完整三边 | 0 | 0 |

第二次是一次短时通过。同期移开了本工程占用繁忙处理器的仿真，系统可用内存、其他进程和调度也有变化。测试不能把差值单独归因于某个加速模块。逻辑核编号只描述本次机器。没有更改网卡、系统电源计划或其他项目。网口仍有丢弃，不能以画布达标替代完整建模和十分钟连续验收。

## 开发与复核

- [遮挡复核](../software/host_pc/geometry_v11/v19/change_kernel.py) 只加速逐眼遮挡和深度变化统计。只替换当前锁上的原始实现。没有安装时走既有实现，库或摘要已损坏时拒绝加载。跨步及其他布局回到原始算法。
- 仅在项目具备既有 Windows x64 编译工具链时执行第一条生成本机库。工作站不会自行安装编译器。实际运行的加速库摘要记在运行记录中。第二条及以后的命令用合成输入，不占摄像头。

```powershell
python -s -B -X utf8 verification/v19_verify/test_change_kernel.py --build --bench -v
python -s -B -X utf8 verification/v19_verify/test_change_kernel.py -v
python -s -B -X utf8 verification/v19_verify/test_station_profile.py -v
node verification/v19_verify/test_station_start.cjs
node verification/v19_verify/test_live_reads.cjs
node verification/v19_verify/test_lead_fence.cjs
```

[丢帧两种口径](V19_DROP_RECOVERY.md) · [完整模型与双面求解的分界](V19_POSE_KERNEL.md)
