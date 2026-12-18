# `pll.v` —— 系统 PLL（50 MHz → 33.33 / 400 / 100 MHz）

## 作用
把板载 50 MHz 变成三路时钟：LCD 像素时钟、DDR3 参考/用户时钟、SPI 过采样时钟。

## 参数（硬核内部配置）
```
VCO      = 50 × 24 / 1        = 1200 MHz
clkout0  = VCO / 36           = 33.33 MHz  → LCD
clkout1  = VCO / 3            = 400 MHz    → DDR3 memory_clk
clkout2  = VCO / 12           = 100 MHz    → SPI 过采样
```

## 端口（`sys_pll`）

| 名称 | 方向 | 说明 |
|---|---|---|
| `clkin` | in | 50 MHz（板载 Y18） |
| `clkout` | out | 33.33 MHz → LCD |
| `mem_clk` | out | 400 MHz → DDR3 IP |
| `spi_clk` | out | 100 MHz → POR 计数 |
| `lock` | out | PLL 锁定 |

## 内部逻辑
- 实例化 Gowin 硬核 `Gowin_PLL`（IP 生成，本文件里是包装）；
- 下面是 `PLL` 原语的例化（`CLKOUT0/1/2` 使能，其余输出悬空）；
- 实际各输出频率由 IP 生成器写入的参数决定，注释里写的分频关系与之一致。

## 关键点
- `lock` 参与所有复位：`rst_ddr_n = Rst_n & pll_lock & por_n`；
- DDR3 IP 自己再输出 `clk_out`（100 MHz 用户时钟）和 `init_calib` 给视频逻辑；
- `spi_clk`（100 MHz）只用于上电计数，实际逻辑用的 100 MHz 是 DDR IP 的 `ddr_clk_out`（两者同频不同源，跨域时要注意）。
