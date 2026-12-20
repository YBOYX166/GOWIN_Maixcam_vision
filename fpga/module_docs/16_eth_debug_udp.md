# 以太网调试通道（`eth_udp_tx.v` + `gmii2rgmii.v` + `eth_crc.v` + `pll_eth.v`）

## 作用
通过 BX72 的 **RGMII 千兆以太网口**把 FPGA 的调试状态以 **UDP 广播**发到 Mac，
代替 115200 串口（串口约 11 kB/s，千兆可以传整帧图）。

```
pll_eth(50M→125M) ──► eth_udp_tx (GMII 8bit @125MHz, UDP/IP/Ethernet 组包)
                           │ gmii_txd[7:0] + gmii_txen
                           ▼
                    gmii2rgmii.v（Gowin ODDR 原语，GMII→RGMII 双沿）
                           │ eth_txd[3:0] / eth_txctl / eth_txc
                           ▼
                    BX72 RGMII PHY ── 网线 ──► Mac（UDP 4660）
```

## 引脚（BX72 管脚表 → 约束 `bx72.cst`）

| 信号 | 管脚 |
|---|---|
| `eth_txc` ENET0_GTX_CLK | V18 |
| `eth_txctl` ENET0_TX_EN | P17 |
| `eth_txd[0..3]` ENET0_TX_DATA0..3 | R17 / N17 / P16 / P15 |
| `eth_rstn` ENET0_RST | N15 |

（ENET0_MDC/MDIO 暂未使用，PHY 走默认 RGMII 配置。）

## UDP 包格式

- 目标 MAC `ff:ff:ff:ff:ff:ff`，源 MAC `02:00:00:00:00:01`，EtherType 0x0800
- IPv4：源 `10.0.0.2`，目标 `255.255.255.255`，TTL 64，协议 17，总长 44
- UDP：源/目标端口 `0x1234`，长度 24（8 头 + 16 数据）
- Payload 16 字节：`"MAX1"` + seq(u32 BE) + status(u32 BE) + counter(u32 BE)
  - `status` 与 UART 的 `b_pix` 同格式（cal_locked/mode/proc_ready/cmap_sel/invalid_pct/dy…）
  - `counter` 是 100 MHz 自由计数器（10 ns/tick），上位机用它算真实到达间隔
- 每 **GAP=120000 个 125 MHz 周期**（≈1 ms）发一包，约 1000 包/秒

## 状态机（`eth_udp_tx.v`）

`IDLE→CHK1→CHK2→CHK3→CHK4→HEAD→MAC→IPHDR→DATA→FCS→DELAY→IDLE`

| 状态 | 内容 |
|---|---|
| IDLE | 等 gap；锁存 status/counter/seq/ip_id，填 IP/UDP 头字 |
| CHK1..4 | 分 4 拍算 IPv4 头校验和（多折一次进位） |
| HEAD | 8 字节前导：7×0x55 + 0xD5；拉高 txen |
| MAC | 14 字节 MAC + EtherType，开始 CRC |
| IPHDR | 28 字节 IPv4 头 + UDP 头 |
| DATA | 16 字节 payload |
| FCS | 4 字节 FCS（`~crc` 按位逆序输出，与 Sipeed 例程一致） |
| DELAY | 1 拍对齐最后一字节，清 txen |

- CRC 模块 `eth_crc.v` 用 **~clk** 采样 GMII_TXD，所以最后一个数据字节在 FCS 状态的第 0 拍被采到，
  之后 `crc_en` 才清 0——顺序不能乱。
- `gmii2rgmii.v` 是 Gowin 生成件（4 个 ODDR，`D0=din[i]`、`D1=din[i+4]`、`.TX(GND)`、`Q0=q[i]`）；
- top 里 `gmii_txd` 先打一拍 `gmii_txd_r` 再进 ODDR；`gmii_txen` 延迟 3 拍 + 1 拍后作 `eth_txctl`，
  与 ODDR 流水对齐（照抄 Sipeed 的 tangmega-138kpro UDP RGMII 例程结构）。

## 上位机测试

```bash
python3 tools/eth_debug_rx.py                    # 监听 0.0.0.0:4660
python3 tools/eth_debug_rx.py --duration 10      # 10 秒
```

- Mac 和板子用网线直连即可（UDP 广播，不需要 IP 配置；Mac 网口要 up）。
- 打印 seq / mode / cal / ready / cmap / dy / invalid% 和到达速率、丢包数。

## 注意
- MaixCAM2 仍然是**纯视频发送**，这个以太网通道只属于 FPGA。
- 尚未验证 PHY 型号（RTL8211E/F 或 YT8531C）和 RGMII 时序延迟；若收不到包，先查 PHY 复位/链路灯与
  RGMII TX 相位（必要时加 MDIO 配置）。
