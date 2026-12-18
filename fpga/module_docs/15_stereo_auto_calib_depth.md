# 全 FPGA 端自动基线/极线校准与深度伪热力图管线

> 适用分支：`feat/auto-calib-depth`  
> 设计原则：**MaixCAM2 仅作为纯摄像头与 SPI 图像发送端，不在 MaixCAM2 运行任何视觉算法**；自动极线校准、极线重采样、立体匹配与伪热力图着色全部在 GW5AT-138 FPGA 内部完成。

## 1. 模块清单

| 模块文件 | 作用 |
|---|---|
| `src/rectify_eng.v` | 单路 Q12 单应极线校正引擎。修复 `attic_depth` 负坐标越界问题，新增 2-entry LRU 拍缓存，并支持动态输入 `dy_q12`（垂直偏移）与 `droll_q12`（滚转微调） |
| `src/auto_epipolar_cal.v` | 自动基线/极线校准引擎。在 Rect A/B 的左右半区采样多行，搜索 `dy ∈ [-6..+6]` 与粗视差 `dx`，自动解算垂直偏移与滚转斜率误差并迭代收敛，左右残差均为 0 时置位 `cal_locked` |
| `src/stereo_depth_eng.v` | Census 立体匹配与深度生成引擎。3 行片上灰度行缓冲 → 3×3 Census 变换（免疫两块相机自动曝光差异）→ 64 级视差 4 路并行 5-tap 汉明聚合 → 唯一性/弱纹理过滤 → 3-tap 水平中值滤波 |
| `src/depth_colormap.v` | 纯组合 6-bit 视差 → 16-bit RGB565 伪热力图（0=黑，1..63 从深蓝→青→绿→黄→橙→红，近暖远冷） |
| `src/stereo_pipeline_ctrl.v` | 视觉管线总控。每次双目新帧到达后串行调度 `Rect A → Rect B → Auto Cal → Stereo Depth`，共享单一后台 DDR3 读/写口，双 bank 无撕裂输出 |

## 2. DDR3 帧缓存布局（拍地址，1 拍 = 256 bit = 16 像素，字地址 = 拍地址 `<< 3`）

| 区域 | bank0 拍地址 | bank1 拍地址 | 说明 |
|---|---|---|---|
| Raw A | `0` | `12000` | MaixCAM2 A 原始图 |
| Raw B | `24000` | `36000` | MaixCAM2 B 原始图 |
| Rect A | `48000` | `60000` | 极线校正后左图 |
| Rect B | `72000` | `84000` | 极线校正后右图（叠加自动校准偏移） |
| Depth Heatmap | `96000` | `108000` | 深度伪热力图（RGB565） |

## 3. 总线优先级与 LCD 保护

`ddr3_arb.v` 实施严格 4 级优先级：
1. **LCD 行填充读**（最高优先）
2. **SPI A/B 视频写入**（轮询）
3. **后台视觉引擎读 / 写**（仅在 `ddr3_lcd` 输出 `lcd_rd_busy == 0` 时放行，避免打断 LCD 行填充导致花屏）

## 4. 按键、LED 与串口状态

- **`KEY0`（P20）**：循环切换 LCD 显示模式：
  - 模式 `2`（默认）：左 400 列 = 校正 A，右 400 列 = 深度伪热力图（尚未生成深度帧时自动回退原始 A/B）
  - 模式 `0`：左 400 列 = 原始 A，右 400 列 = 原始 B
  - 模式 `1`：左 400 列 = 校正 A，右 400 列 = 校正 B
- **`KEY1`（AB18）**：手动触发重新自动基线/极线校准（清零 `cal_locked` 重新收敛）
- **`Led[0]`**：DDR3 初始化完成；**`Led[1]`**：深度管线就绪后指示 `cal_locked`（校准锁定），就绪前指示任意一路有帧
- **UART `b_pix` 字段**：`[31]=cal_locked`，`[30:29]=disp_mode`，`[28]=proc_ready`，`[27:23]=dy_left`，`[22:18]=dy_right`，`[17:10]=cal_dy_px`（整数像素偏移），`[1:0]={seen_a_cs, seen_b_cs}`

## 5. 仿真验证

```bash
cd fpga
iverilog -g2012 -o /tmp/tb_stereo.vvp \
  sim/tb_stereo_pipeline.v src/ddr3_arb.v src/depth_colormap.v \
  src/rectify_eng.v src/auto_epipolar_cal.v \
  src/stereo_depth_eng.v src/stereo_pipeline_ctrl.v
vvp /tmp/tb_stereo.vvp
```
