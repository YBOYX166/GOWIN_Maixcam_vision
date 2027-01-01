# PG2L100H（盘古 100Pro+）独立双目核心源码与项目树

目标器件：**紫光同创 Logos-2 `PG2L100H-6IFBG676`**（66,600 LUT6 / 等效 ~100K LUT4、133,200 FF、155 × 36 Kb DRM）。  
目标规格：**`640×480 @ 30fps`**、视差范围 **`DMAX = 64`**、纯 Verilog RTL（不含 ARM/Linux 依赖）。

## 一、项目目录树

```text
pg2l100h_stereo_project/
├── PROJECT_TREE.md                  # 本说明文档（文件映射、位宽、资源与对接点）
├── rtl/
│   ├── rectify/                     # [可选前置] 双目极线校正（标定联调后接入）
│   │   ├── grid_lut_interp.v        # 网格 LUT 双线性坐标插值
│   │   └── remap_bilinear.v         # 双线性重采样图像校正
│   ├── cost/                        # [第 1 级] 初始匹配代价
│   │   └── ad_census7_opt.v         # 7×7 48-bit Census + 3-bit AD -> 5-bit 代价
│   ├── sgm/                         # [第 2 级] 代价聚合（针对 100H 折叠改造）
│   │   └── sgm_4path_100k_p8.v      # P=8 视差折叠 4-path 前向 SGM + 6-bit 饱和钳位
│   └── post/                        # [第 3–4 级] 亚像素、近似 LRC、中值与补洞
│       ├── subpixel_lrc_med_opt.v   # 平衡树 WTA + Q4 亚像素 + 左目代价转置近似 LRC + 5×5 中值
│       └── hole_fill_guided.v       # 2 行乒乓有界双向亮度引导补洞 + out_src_tag
└── sim/
    └── tb_sgm_4path_100k_p8.v       # 与原版 sgm_4path_opt.v 的逐通道位精确对拍测试台
```

## 二、文件映射与功能明细

| 目标文件 | 原仓库来源路径 | 关键默认/推荐参数 | 输入 → 输出位宽 (`DMAX=64`) | 模块职责 |
| --- | --- | --- | --- | --- |
| `rtl/rectify/grid_lut_interp.v` | `hardware/fpga_core/grid_lut_interp.v` | 按标定网格配置 | 标定网格 → 校正坐标 | 可选；极线校正坐标插值，先旁路打通深度链再接入 |
| `rtl/rectify/remap_bilinear.v` | `hardware/fpga_core/remap_bilinear.v` | 按标定网格配置 | 原始灰度 + 坐标 → 校正灰度 | 可选；双线性重采样输出严格极线对齐的左右灰度流 |
| `rtl/cost/ad_census7_opt.v` | `hardware/fpga_core/ad_census7_opt.v` | `IMG_W=640, IMG_H=480, DMAX=64` | `in_left/right[7:0]` → `out_cost_vec[319:0]` | 7×7 窗口 48-bit Census（越界置零）+ `|L-R|[7:5]` 融合，输出 `0..31` |
| `rtl/sgm/sgm_4path_100k_p8.v` | 本分支新建（改自 `sgm_4path_opt.v`） | `IMG_W=640, IMG_H=480, DMAX=64, P=8, P1=4, P2_BASE=24, P2_MIN=6` | `in_cost_vec[319:0]` → `out_s_vec[511:0]` | 将 4-path 更新单元由 256 折叠至 32（省 87.5%），加 6-bit 饱和钳位；每像素 `1 + DMAX/P = 9` 拍，100 MHz 理论 `36.17 fps` |
| `rtl/post/subpixel_lrc_med_opt.v` | `hardware/fpga_core/subpixel_lrc_med_opt.v` | `IMG_W=640, IMG_H=480, DMAX=64, LRC_THRESH=1, UNIQ_MARGIN=2` | `in_s_vec[511:0]` → `out_disp_q4[15:0]` | 平衡树 WTA、非邻域独特性、无除法 Q4 抛物线亚像素、**左目聚合代价转置近似 LRC**、5 级 25 元素奇偶排序 5×5 中值（300 个 16-bit 比较器） |
| `rtl/post/hole_fill_guided.v` | `hardware/fpga_core/hole_fill_guided.v` | `IMG_W=640, IMG_H=480, LUMA_MARGIN=8, MAX_SPAN=24` | `in_disp_q4[15:0], in_luma[7:0]` → `out_disp_q4[15:0], out_luma[7:0], out_src_tag[1:0]` | 3 个并行轻状态机 + 2 行乒乓 1R1W RAM，稳定态 `1 px/clk`；输出 `out_src_tag`（`0=INVALID, 1=MED_VALID, 2=HOLE_FILLED`） |
| `sim/tb_sgm_4path_100k_p8.v` | 本分支新建 | `64×24, DMAX=32, P=8` | 激励 vs 原版 `sgm_4path_opt.v` | 逐像素逐通道位精确对拍（`1536/1536` 像素 × 32 通道零误差） |

> **未拷贝说明**：面向 `PG2L200H` 的 `sgm_5path_wta_fused.v`、`ccl_3d_locator.v`、`ad_census7_hyper.v` 及 `hardware/fpga_sys/` 下其余板级模块未纳入本目录，避免超出 `PG2L100H` 资源上限。

## 三、数据流与片上行缓冲统计（`640×480, DMAX=64`）

整帧代价体需 `640 × 480 × 64 × 5 bit = 98.304 Mbit`（超 `PG2L100H` DRM 约 17.2×~17.6×），因此本工程**全部采用流式行缓冲**，逻辑位宽合计 **`1.019 Mbit`**（理论等效 `27.65` 块 36 Kb DRM，具体块数与 `Fmax` 需在本地 PDS `2022.2-SP6.4` 综合实现后确认）：

| 模块 | 内部缓存 | 规格 | 容量 | 理论等效 36 Kb |
| --- | --- | --- | --- | --- |
| `ad_census7_opt.v` | `lb_l0..5, lb_r0..5` | `12 × (640 × 8b)` | 60.0 Kibit | 1.67 块（单独映射最多约 6 块 36 Kb） |
| `sgm_4path_100k_p8.v` | `prev_row_luma` + `ul/u/ur_row` | `640×8b + 3×(640×384b)` | 725.0 Kibit | 20.14 块 |
| `subpixel_lrc_med_opt.v` | `l_disp/q4/luma/uniq, r_disp` + `mlb0..3, llb2..3` | `1280×41b + 4×640×16b + 2×640×8b` | 101.2 Kibit | 2.82 块 |
| `hole_fill_guided.v` | `fwd_buf` + `out_buf`（2 行乒乓） | `1280×61b + 1280×26b` | 108.7 Kibit | 3.02 块 |
| **合计** | — | — | **1.019 Mbit** | **27.65 块（逻辑等效）** |

## 四、对接 `ov5640_100k_double.zip` 的顶层改动点

1. **`camera/reg_config.v`**：第 25–26 行已提供 `FIXED_EXPOSURE_TEST` 与 `FIXED_GAIN_TEST`，联调时置 `1'b1` 锁曝光/增益；输出分辨率改至 `640×480@30fps`。
2. **`double_arch/Top.v`**：
   - 第 304 / 306 / 325 / 327 行：`video_height` `720 → 480`，`video_top_offset` `0 → 120`（居中显示在 720p HDMI）。
   - 第 402 行：`CAMERA_FRAME_WORDS` 中 `720 → 480`。
   - 第 575–578 / 609–614 行：复用空闲的 DDR3 读写仲裁通道 `ch2` 存取深度字 `{6'd0, out_src_tag[1:0], out_luma[7:0], out_disp_q4[15:0]}`（32-bit 对齐）。
3. **上位机消费规则**：
   - HDMI 预览画面可使用 `tag ∈ {1, 2}`。
   - 三维点云重建、OBB 体积与尺寸测量严格只收 **`tag == 2'd1`**（排除补洞水平拉丝伪影）。
   - `S1/S2` 相对真值存在 `(dy=1, dx=0)` 行偏移，经 `hole_fill_guided.v` 后变为 `(dy=0, dx=0)`；叠图测距直接使用随 `hole_fill_guided.v` 同步透传的 `out_luma`。

## 五、本地仿真与 PDS 核验

- 单独运行 `sgm_4path_100k_p8.v` 位精确对拍（需仓库原版 `hardware/fpga_core/sgm_4path_opt.v` 作黄金参考）：
  ```bash
  iverilog -g2012 -o /tmp/tb_p8.vvp \
    hardware/fpga_core/sgm_4path_opt.v \
    pg2l100h_stereo_project/rtl/sgm/sgm_4path_100k_p8.v \
    pg2l100h_stereo_project/sim/tb_sgm_4path_100k_p8.v && vvp /tmp/tb_p8.vvp
  ```
- 将 `rtl/` 下核心文件导入本地 PDS `2022.2-SP6.4`（器件 `PG2L100H-6IFBG676`），重点确认实际 `DRM` 块数（尤其 12 个小数组与 3 个 384-bit 宽数组）及 `100 MHz` 约束下的 `Fmax / WNS`。
