#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
maixcam2_spi_video_tx.py
========================
MaixCAM2 -> BX72(GW5AT-138) 视频流 SPI 发送端。

硬件链路
--------
    MaixCAM2 (SPI2 master)  --SCK/MOSI/CS-->  FPGA Gpio1 bank
    MaixCAM2 摄像头 -> MaixPy image -> 固定 4096 字节数据包 -> SPI
    FPGA: SPI 从机解包 -> 400x480 RGB565 双 bank 帧缓存
          -> 800x480 LCD，左 A 右 B（单目时右半黑），1:1

当前分辨率
----------
    Maix 发 400x480；FPGA 屏是 800x480，左 400x480 = A，右 400 列黑（B 预留）。
    不再做 2x 放大，也不抽列。

协议要点（详见同目录 README.md）
-------------------------------
    * 每次 spi.write() 固定 4096 字节（MaixCDK 在 MaixCAM2 上对 >50 字节
      的传输做 4 字节/2 字节字节序补偿，固定长度可以保证补偿方式恒定）。
    * 每包开头 16 字节 0xAA 前导 + 4 字节魔数 A5 5A C3 3C。
      前导在 2/4 字节交换下不变，FPGA 靠魔数判断是否需要反交换。
    * 包内 CRC16/CCITT-FALSE（binascii.crc_hqx，初值 0xFFFF）。
    * 一帧 = 1 个 HDR 包 + N 个 DATA 包 + 1 个 END 包。

版本
----
    脚本版本号在 VERSION 常量里（当前 1.1.0），启动横幅和 INFO 包都会带上它。
    版本历史：
      1.0.0  初版 400x480 RGB565 13MHz（SPI2，B18=MOSI/B20=SCK/B21=CS）
      1.1.0  等 FPGA 3Hz 同步脉冲再取图+发送（--sync-pin A4，FPGA P2-9/P2-10）；
             启动参数容忍（launcher 会带 APP start_param 空参数）；
             出错不自动退出（改为 1 秒重试）
      1.1.1  GPIO 拉模式改用 MaixPy v4 的 Pull.PULL_NONE（之前写 Pull.NONE 会初始化失败）

用法
----
    # 1) 不接摄像头，先发彩条验证接线/FPGA 接收（推荐第一步）
    python3 maixcam2_spi_video_tx.py --test

    # 2) 正常摄像头视频（默认 400x480 RGB565，SPI 13MHz）
    python3 maixcam2_spi_video_tx.py

    # 3) 线长/CRC 错时降到 13MHz；或装 numpy 后用 RGB565（省 1/3 带宽）
    python3 maixcam2_spi_video_tx.py --spi-hz 13000000
    python3 maixcam2_spi_video_tx.py --fmt rgb565

    # 4) 只发 30 帧后退出（做链路统计）
    python3 maixcam2_spi_video_tx.py --frames 30

注意
----
    * MaixCAM2 的 IO 是 3.3V，和 FPGA 的 Gpio1 bank 电平一致；必须共地。
    * MaixCAM2 请用独立 5V 供电（Type-C 或 5V 脚），不要从 BX72 排针取 5V
      给整机供电（摄像头+WiFi 峰值电流会拉垮板子）。
    * SPI2 最大 26MHz（MaixPy 官方限制）。杜邦线建议 <=10cm。
"""

import argparse
import binascii
import struct
import sys
import time

# 烧到 MaixCAM 上的脚本版本：启动横幅、INFO 包都会带这个号
VERSION = "1.1.1"

# MaixVision/MaixPy 预览：Display 对象，disp.show(img) 会同时送到
# 设备屏幕和 MaixVision 的实时预览窗口
try:
    from maix import display as _display_mod
    _maix_display = _display_mod.Display()
except Exception as _e:
    print("[display] 预览初始化失败:", _e)
    _maix_display = None

# ======================================================================
# 协议常量（必须和 FPGA 侧一致）
# ======================================================================
XFER_SIZE = 4096                    # 每次 SPI 传输的固定字节数
PREAMBLE = b"\xAA" * 16             # 2/4 字节交换下保持不变
MAGIC = b"\xA5\x5A\xC3\x3C"         # 用于 FPGA 判断字节序

PKT_HDR = 0x01                      # 帧头包：w/h/fmt/bpp/frame_bytes/fps
PKT_DATA = 0x02                     # 像素数据包
PKT_END = 0x03                      # 帧尾包：total_data_chunks
PKT_INFO = 0x10                     # 文本信息包（FPGA 可忽略）

FMT_RGB888 = 0
FMT_RGB565 = 1                      # 小端：低字节在前
FMT_GRAY8 = 2

# 包固定头：16 前导 + 4 魔数 + type(1) + seq(1) + idx(2) + len(2)
HDR_FIXED = len(PREAMBLE) + len(MAGIC) + 1 + 1 + 2 + 2      # 26
PAYLOAD_MAX = XFER_SIZE - HDR_FIXED - 2                     # 4068

FMT_CFG = {
    "rgb888": (FMT_RGB888, 3),
    "rgb565": (FMT_RGB565, 2),
    "gray8": (FMT_GRAY8, 1),
}

# 接线（MaixCAM2 左侧 2x6 2.54mm 排针）
MAIX_PINS = (
    ("B18", "SPI2_MOSI"),
    ("B19", "SPI2_MISO"),
    ("B20", "SPI2_SCK"),
    ("B21", "SPI2_CS1"),
)
SPI_ID = 2
SPI_HW_CS = 1                       # B21 = SPI2_CS1


# ======================================================================
# 小工具
# ======================================================================
_np = None


def have_numpy():
    global _np
    if _np is None:
        try:
            import numpy as _n
            _np = _n
        except Exception:
            _np = False
    return _np is not False


def rgb888_to_rgb565(data, width, height):
    """RGB888 bytes -> RGB565 little-endian bytes（需要 numpy）。"""
    if not have_numpy():
        raise RuntimeError("RGB565 需要 numpy：python3 -m pip install numpy")
    np = _np
    a = np.frombuffer(data, dtype=np.uint8)
    if a.size != width * height * 3:
        raise ValueError("RGB888 数据长度不对: %d" % a.size)
    a = a.reshape(height, width, 3)
    r = (a[..., 0].astype(np.uint16) >> 3) << 11
    g = (a[..., 1].astype(np.uint16) >> 2) << 5
    b = a[..., 2].astype(np.uint16) >> 3
    v = (r | g | b).astype("<u2")
    return v.tobytes()


def build_xfer(ptype, seq, idx, payload):
    """组一个固定 4096 字节的传输包。"""
    n = len(payload)
    if n > PAYLOAD_MAX:
        raise ValueError("payload %d > %d" % (n, PAYLOAD_MAX))
    head = PREAMBLE + MAGIC + struct.pack("<BBHH", ptype, seq & 0xFF,
                                          idx & 0xFFFF, n)
    # CRC16/CCITT-FALSE：覆盖 MAGIC..payload（不含前导、不含补齐的 0）
    crc = binascii.crc_hqx(head[len(PREAMBLE):], 0xFFFF)
    crc = binascii.crc_hqx(payload, crc)
    body = head + payload + struct.pack(">H", crc)
    return body + b"\x00" * (XFER_SIZE - len(body))


def send_xfer(spi_dev, ptype, seq, idx, payload):
    pkt = build_xfer(ptype, seq, idx, payload)
    try:
        n = spi_dev.write(pkt)
    except Exception as e:
        print("[spi] write 异常: %s" % e)
        return False
    if n != XFER_SIZE:
        print("[spi] 短写: %s != %d" % (n, XFER_SIZE))
        return False
    return True


def send_frame(spi_dev, data, width, height, fmt_code, bpp, seq, fps_x10):
    total = len(data)
    nchunks = (total + PAYLOAD_MAX - 1) // PAYLOAD_MAX
    if nchunks > 0xFFFF:
        raise ValueError("帧太大")

    hdr = struct.pack("<HHBBLH", width, height, fmt_code, bpp, total, fps_x10)
    if not send_xfer(spi_dev, PKT_HDR, seq, 0, hdr):
        return False

    off = 0
    idx = 1
    while off < total:
        part = data[off:off + PAYLOAD_MAX]
        if not send_xfer(spi_dev, PKT_DATA, seq, idx, part):
            return False
        off += len(part)
        idx += 1

    # END 包的 payload 是"数据包个数"，方便 FPGA 做完整性检查
    return send_xfer(spi_dev, PKT_END, seq, idx,
                     struct.pack("<H", nchunks))


# ======================================================================
# 测试图（不接摄像头也能验证整条链路）
# ======================================================================
def make_test_rgb888(width, height, seq):
    colors = (
        b"\xff\xff\xff", b"\xff\xff\x00", b"\x00\xff\xff", b"\x00\xff\x00",
        b"\xff\x00\xff", b"\xff\x00\x00", b"\x00\x00\xff", b"\x00\x00\x00",
    )
    bar = max(1, width // 8)
    row = b"".join(c * bar for c in colors)
    row = (row + b"\x00" * (width * 3))[:width * 3]

    frame = bytearray(row * height)
    band_h = max(4, height // 16)
    y0 = (seq * 8) % height
    band = b"\xff\xff\xff" * width
    for y in range(y0, min(height, y0 + band_h)):
        frame[y * width * 3:(y + 1) * width * 3] = band
    return bytes(frame)


def make_test_gray8(width, height, seq):
    row = bytes((0, 32, 64, 96, 128, 160, 192, 255) * (width // 8 + 1))[:width]
    frame = bytearray(row * height)
    band_h = max(4, height // 16)
    y0 = (seq * 8) % height
    band = b"\xff" * width
    for y in range(y0, min(height, y0 + band_h)):
        frame[y * width:(y + 1) * width] = band
    return bytes(frame)


def make_test_frame(fmt, width, height, seq):
    if fmt == "gray8":
        return make_test_gray8(width, height, seq)
    rgb = make_test_rgb888(width, height, seq)
    if fmt == "rgb565":
        return rgb888_to_rgb565(rgb, width, height)
    return rgb


# ======================================================================
# MaixCAM2 初始化
# ======================================================================
def init_maix(fmt, width, height, fps):
    """导入 maix 并初始化 SPI/摄像头。返回 (spi_dev, cam, actual_fmt)。"""
    while True:
        try:
            from maix import camera, image, spi, pinmap, err
            break
        except ImportError:
            print("找不到 maix 模块：请在 MaixCAM2 的 MaixPy 环境里运行本脚本（1 秒后重试）")
            time.sleep(1.0)

    # 不自动退出：pinmap 失败时打印并重试，直到成功
    while True:
        pin_ok = True
        for pin, func in MAIX_PINS:
            try:
                err.check_raise(pinmap.set_pin_function(pin, func),
                                "set %s -> %s failed" % (pin, func))
            except Exception as e:
                print("[pinmap] %s -> %s 失败: %s（1 秒后重试）" % (pin, func, e))
                print("         请确认 B18/B19/B20/B21 没有被别的功能占用")
                pin_ok = False
                break
        if pin_ok:
            break
        time.sleep(1.0)

    spi_dev = spi.SPI(SPI_ID, spi.Mode.MASTER, args.spi_hz,
                      polarity=0, phase=0, bits=8, hw_cs=SPI_HW_CS)

    if args.test:
        return spi_dev, None, fmt

    cam_fmt = image.Format.FMT_GRAYSCALE if fmt == "gray8" \
        else image.Format.FMT_RGB888
    # 不自动退出：摄像头可能刚被上一个应用占用，失败就重试直到打开
    while True:
        try:
            cam = camera.Camera(width=width, height=height,
                                format=cam_fmt, fps=fps)
            break
        except Exception as e:
            print("[camera] 打开 %dx%d 失败: %s（1 秒后重试）" % (width, height, e))
            time.sleep(1.0)
    return spi_dev, cam, fmt


# ======================================================================
# 主循环
# ======================================================================
def main():
    global args
    args = parse_args()

    if args.spi_hz > 26_000_000:
        print("[warn] MaixCAM2 SPI 最大 26MHz，已按 26MHz 处理")
        args.spi_hz = 26_000_000
    if args.width % 2 or args.height % 2:
        print("[warn] 建议使用偶数分辨率（MaixPy 摄像头限制）")

    fmt = args.fmt
    if fmt == "auto":
        fmt = "rgb565" if have_numpy() else "rgb888"
    if fmt == "rgb565" and not have_numpy():
        print("[warn] 没装 numpy，rgb565 不可用，自动退回 rgb888")
        print("       python3 -m pip install numpy")
        fmt = "rgb888"
    if fmt not in FMT_CFG:
        print("[warn] 未知格式: %s，改用 rgb565" % fmt)
        fmt = "rgb565"
    fmt_code, bpp = FMT_CFG[fmt]

    print("=" * 68)
    print("MaixCAM2 SPI 视频发送")
    print("  版本      : %s" % VERSION)
    print("  设备      : %s" % _device_id())
    print("  SPI       : SPI%d  %.1f MHz  mode0  CS1(B21)" %
          (SPI_ID, args.spi_hz / 1e6))
    print("  引脚      : B20=SCK  B18=MOSI  B21=CS   B19=MISO(未用)")
    print("  图像      : %dx%d  %s  (bpp=%d)" %
          (args.width, args.height, fmt, bpp))
    print("  包大小    : %d 字节/包，payload %d 字节" %
          (XFER_SIZE, PAYLOAD_MAX))
    print("  帧率      : 摄像头 %.0ffps，SPI 决定实际上限" % args.fps)
    print("=" * 68)

    spi_dev, cam, fmt = init_maix(fmt, args.width, args.height, args.fps)

    # ---- 3Hz 同步脉冲输入（FPGA P2-9/P2-10 -> Maix A4）----
    sync_gpio = None
    if args.sync_pin and args.sync_pin.lower() != "none":
        try:
            from maix import pinmap as _pm, gpio as _gpio
            _pm.set_pin_function(args.sync_pin, "GPIO" + args.sync_pin)
            _pull = getattr(_gpio.Pull, "PULL_NONE", None)
            if _pull is None:
                _pull = getattr(_gpio.Pull, "PULL_UP", None)
            if _pull is None:
                _pull = getattr(_gpio.Pull, "NONE", None)
            sync_gpio = _gpio.GPIO(args.sync_pin, _gpio.Mode.IN, _pull)
            print("  SYNC      : %s 输入，等待 FPGA 3Hz 脉冲（P2-9/P2-10）" % args.sync_pin)
        except Exception as _e:
            print("[sync] %s GPIO 初始化失败: %s（改为自由运行）" % (args.sync_pin, _e))
            sync_gpio = None

    def _pin_val(g):
        try:
            return g.value()
        except Exception:
            return g.get_value()

    def wait_sync_pulse(g, timeout=2.0):
        """等一个上升沿（先等信号回低，再等拉高）；超时返回 False。"""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if _pin_val(g) == 0:
                while time.monotonic() - t0 < timeout and _pin_val(g) == 0:
                    time.sleep(0.0005)
                if _pin_val(g) == 1:
                    return True
            else:
                time.sleep(0.0005)
        return False

    # 启动信息包：FPGA 可以忽略，但串口/逻辑分析仪能看到版本
    info = b"MAIXCAM2-SPI-VIDEO v%s %dx%d %s" % (VERSION.encode(),
                                                 args.width, args.height,
                                                 fmt.encode())
    send_xfer(spi_dev, PKT_INFO, 0, 0, info)
    send_xfer(spi_dev, PKT_INFO, 0, 0, info)   # 发两遍，掉一包也能看到

    seq = 0
    frames_ok = 0
    frames_fail = 0
    bytes_sent = 0
    t_start = time.monotonic()
    t_last = t_start
    f_last = 0

    try:
        while True:
            if args.duration and (time.monotonic() - t_start) >= args.duration:
                break
            if args.frames and frames_ok >= args.frames:
                break

            if sync_gpio is not None:
                if wait_sync_pulse(sync_gpio, 2.0):
                    # 脉冲沿之后等一帧时间，确保拿到的是脉冲之后曝光的新帧
                    time.sleep(0.040)
                else:
                    print("[sync] 2 秒没等到脉冲，检查接线（P2-9/P2-10 -> A4），本次自由运行")

            try:
                if args.test:
                    data = make_test_frame(fmt, args.width, args.height, seq)
                else:
                    img = cam.read()
                    if _maix_display is not None:
                        try:
                            _maix_display.show(img)
                        except Exception:
                            pass
                    raw = img.to_bytes()
                    if fmt == "gray8":
                        if len(raw) != args.width * args.height:
                            raise ValueError("gray8 长度 %d 不对" % len(raw))
                        data = raw
                    else:
                        if len(raw) != args.width * args.height * 3:
                            raise ValueError("RGB888 长度 %d 不对" % len(raw))
                        data = rgb888_to_rgb565(raw, args.width, args.height) \
                            if fmt == "rgb565" else raw
            except Exception as e:
                print("[frame] 取图失败: %s" % e)
                frames_fail += 1
                time.sleep(0.05)
                continue

            ok = send_frame(spi_dev, data, args.width, args.height,
                            fmt_code, bpp, seq, int(args.fps * 10))
            if ok:
                frames_ok += 1
                bytes_sent += len(data)
            else:
                frames_fail += 1
            seq = (seq + 1) & 0xFF

            now = time.monotonic()
            if now - t_last >= args.stats_sec:
                dt = now - t_last
                df = frames_ok - f_last
                fps = df / dt if dt > 0 else 0.0
                mbps = fps * len(data) * 8 / 1e6
                print("  frame=%d  ok=%d  fail=%d  %.2f fps  %.2f Mbps  "
                      "(SPI %.0f%%)" %
                      (seq, frames_ok, frames_fail, fps, mbps,
                       100.0 * mbps / (args.spi_hz / 1e6)))
                t_last = now
                f_last = frames_ok
    except KeyboardInterrupt:
        print("\n[main] Ctrl-C 退出")
    finally:
        if cam is not None:
            try:
                cam.close()
            except Exception:
                pass
        total = time.monotonic() - t_start
        if total > 0:
            print("[main] 共 %d 帧成功 / %d 帧失败，平均 %.2f fps，%.2f MB/s" %
                  (frames_ok, frames_fail, frames_ok / total,
                   bytes_sent / total / 1e6))


def _device_id():
    try:
        from maix import sys as maix_sys
        return maix_sys.device_id()
    except Exception:
        return "unknown"


def parse_args():
    p = argparse.ArgumentParser(
        description="MaixCAM2 -> FPGA SPI 视频流发送端（直接运行即可，默认 400x480 RGB565 13MHz）")
    p.add_argument("--width", type=int, default=400,
                   help="图像宽（默认 400，左半屏）")
    p.add_argument("--height", type=int, default=480,
                   help="图像高（默认 480，满高）")
    p.add_argument("--fps", type=float, default=30.0,
                   help="摄像头采集帧率（默认 30；实际发送受 SPI 带宽限制）")
    p.add_argument("--spi-hz", type=int, default=13_000_000,
                   help="SPI 时钟（默认 13MHz，优先保证 FPGA 过采样稳定）")
    p.add_argument("--fmt", default="auto",
                   choices=["auto", "rgb888", "rgb565", "gray8"],
                   help="数据格式；auto=有 numpy 就 rgb565，否则 rgb888")
    p.add_argument("--test", action="store_true",
                   help="不接摄像头，发彩条测试图")
    p.add_argument("--frames", type=int, default=0,
                   help="发够 N 帧后退出（0=一直发）")
    p.add_argument("--duration", type=float, default=0,
                   help="运行 N 秒后退出（0=一直发）")
    p.add_argument("--stats-sec", type=float, default=2.0,
                   help="统计打印周期（秒）")
    p.add_argument("--sync-pin", default="A4",
                   help="同步脉冲输入脚（默认 A4；接 FPGA P2-9/P2-10，none=不等待）")
    # 由 launcher 启动时可能会多传一个参数（APP 的 start_param，通常为空串），
    # 这里用 parse_known_args 忽略不认识的参数，否则 argparse 会直接退出。
    args, _unknown = p.parse_known_args()
    return args


if __name__ == "__main__":
    # 直接运行 = 400x480 / RGB565 / 13MHz，不需要任何参数
    if len(sys.argv) == 1:
        sys.argv = [sys.argv[0], "--width", "400", "--height", "480",
                    "--fmt", "rgb565", "--spi-hz", "13000000"]
    main()
