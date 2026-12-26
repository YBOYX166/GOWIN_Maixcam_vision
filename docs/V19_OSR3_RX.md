# OSR3 主机接收与板端交接

本次把[发送 RTL](V19_OSR3_TX.md)、[独立板级候选](V19_OSR3_BUILD.md)、[逐像素恢复](V19_OSR3.md)和[末包唤醒](V19_READY3.md)连到同一套工作站入口。**接线和实板验收仍须单独进行。** 这里的报文来自合成图像驱动的数字电路，不能代替摄像头拍摄的帧率或箱体测量精度。

## 谁负责哪一步

|位置|输入与输出|出错时的行为|
|---|---|---|
|[原生解码器](../software/host_pc/geometry_v11/v19/osr3_wire.cpp)|把 9 字节两个像素拆成两条原灰度、Q6 和置信度记录，保留半字节跨界|保留码、越界和长度错误直接拒绝|
|[组帧器](../software/host_pc/geometry_v11/v19/osr3_input.py)|每帧 1,067 个 UDP 载荷，每个 1,424 字节。前 1,066 个各带 12 个 XYZ 槽，尾包带 192 个像素和证书。按固件校正网格恢复左右校正灰度，得到 640 × 480 × 7 字节|校正映射不同、尾部非零填充、缺包、错误 CRC 和冲突重复包均不能发布完整帧|
|[独立接收进程](../software/host_pc/geometry_v11/v19/osr3_live.py)|OSR3 的 IOCP 方式使用独立 Ready3 DLL。通过 8 个有界共享槽成对提交原图与 12,792 个 XYZ 槽。父进程核对帧号、代次、两份 CRC、XYZ 投影和接收时限|错槽、旧帧或载荷损坏不进环。退出时归还共享槽并清零。旧版仍用原生接收器|
|[资格核查](../verification/v19_verify/qualification_osr3.py)|对照本机位流、装配清单、校准、实际接收端、主机联检回执、原 DLL 和新 DLL 的摘要|未指明联检回执、版本不符或混用协议均不准上板|
|[实板核对](../verification/v19_verify/prove_live.py)|用实际接收帧的原始字节重算五区、测光和区域结果，逐帧与 C1、D1 核对。实测后显式选择合格记录|旧记录不能越过后来的编程尝试。照片、校准和本机地址均不进入仓库|

OSR3 主机不能从某一包的开头猜协议。旧版 OSR2 接收记录保持原签名，选择项不随新 DLL 或候选工程生成而自动改变。主入口使用 `iocp`，其余读取方式只作隔离对照。半包不能补零凑一帧。缺帧留在统计中。

## 复核了哪些故障

- [编码域测试](../verification/v19_verify/test_osr3_input.py)覆盖 884,848 个有效符号在奇偶两个位置的解释，另有 12 项正向和 77 项负向检查。提前收到尾包、乱序、首尾序号回绕、字节损坏、缺一包和校正映射错误分别核查。
- [RTL 到主机](../verification/v19_verify/osr3_bridge.py)使用 31 × 41 非恒等 Q4 网格和合成的真实尺寸载荷。实际 1,098 个以太网报文逐一验 FCS，包含 3、1、27 个包的三组不完整输入和 1 个完整曝光。仅提交一帧。完整帧还原 2,150,400 字节及 12,792 个 XYZ 槽。反序输入内容一致，删除一个包无法提交，换另一份合法网格被原始 CRC 拦截。
- [进程交接测试](../verification/v19_verify/test_osr3_live.py)在独立 Win64 子进程内只替换套接字输入。两帧原字节和点位逐项一致。共享槽序号、点位、像素、过期、错协议和错配置均有反例。进程退出后检查共享内存为零。
- [联检](../verification/v19_verify/osr3_handoff.py)要求独立队列回环、解码器对照、实际 RTL 报文和所选进程共同匹配，复读时再检查哈希。内存回环中 124 种批尾均唤醒，不能据此声称网卡不丢包。
- [整机仿真回放](../verification/v19_verify/replay_osr3_pins.py)把同一份 DVP 输入在旧协议和新协议下的输出逐像素比较。短场景 0 正常提交 5 帧，场景 5 提交 4 帧且拒绝已发送 1,026 包的残帧。逐项复核了 Q6、双眼灰度、支持位、尾包、XYZ 和证书。

## 本机复验

需本机已有可信的基础 E99 接收库、MinGW、Icarus 及本项目 Python 环境。从仓库根目录运行，下列流程不扫描下载器、不发起上板、不操作桌面。回环仅使用本机合成报文。上一命令失败先停止。

```powershell
$v = 'verification/v19_verify'
$env:PYTHONPATH = 'software/host_pc'
python -s -B -X utf8 -m geometry_v11.v19.osr3_input
python -s -B -X utf8 "$v/test_osr3_input.py"
python -s -B -X utf8 "$v/ready3_test.py" --adapter --loopback
python -s -B -X utf8 "$v/test_osr3_live.py"
python -s -B -X utf8 -u "$v/osr3_bridge.py"
```

下一步只填本机输出的**文件名**和相配的 SHA-256，不使用某个目录下的最后一次记录。把下列占位值换成刚才输出的内容。

```powershell
$rtl = 'osr3_bridge_日期_时间_微秒.json'
$queue = 'ready3_日期_时间_微秒.json'
$queueSha = '回环记录的64位十六进制摘要'
python -s -B -X utf8 "$v/osr3_bridge.py" --verify $rtl
python -s -B -X utf8 "$v/osr3_handoff.py" --seal $rtl $queue $queueSha
$hostProof = 'osr3_host_日期_时间_微秒.json'
python -s -B -X utf8 "$v/osr3_handoff.py" --verify $hostProof
```

独立构建完成后，对本机对应的工程执行下式。只在部分场景完成时，也可以列出已经完整结束的场景。部分通过不构成上板资格。

```powershell
python -s -B -X utf8 "$v/replay_osr3_pins.py" $r 0 1 2 3 4 5 6 7 stream
```

上板入口 [load_candidate.ps1](../verification/v19_verify/load_candidate.ps1) 的 OSR3 参数 `-Bridge` 接收最后的 `osr3_host_*.json`，单独的 RTL 回执不能替代。此参数不可用于其他协议。默认只检查资格。板上 SRAM 验收必须另走既有的扫描、下载、C1/D1 复核和显式激活程序。硬件回退时重新核对旧位流与原网口，重新取得当前加载记录。

## 2026-12-26 离线凭据

下表的十六进制值为本机记录的校验前缀，便于核对。完整 SHA-256 由工具复算，前缀不能用来通过核查。

|本机记录|校验前缀|覆盖范围|
|---|---|---|
|`osr3_bridge_20261226_204750_644593.json`|5b051e4da46dac24|发送 RTL 到原生解码|
|`ready3_20261226_210414_688940.json`|247e8329c9d10ec3|独立队列、回环及适配器|
|`osr3_host_20261226_211021_287373.json`|cd8593b4f9de0f2e|三者联检与进程版本|
|`pins_to_host_20261226_211341_713656.json`|ae9f09d1b024e6c8|首两组实时报文格式的合成输入|
