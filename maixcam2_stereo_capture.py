#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
maixcam2_stereo_capture.py —— 立体标定采集 + 同时 SPI 上传 FPGA
========================================================================
采集的同时，图像照常走 SPI（4096 字节包，HDR/DATA/END + CRC）上传给 FPGA，
FPGA 显示、3Hz 同步脉冲链路都不中断；采集只是额外把每一帧存成 PNG。

规则：
  * 输出目录：脚本旁边的 frames/ 是母文件夹；每次启动在其中新建 <name>_<启动时刻>/
    子目录，本次的图只写进这个子目录，历史记录保留；
  * 每来一个 FPGA 3Hz 同步脉冲（A4 输入）取一帧，等 40ms 让 sensor 出脉冲后的新帧；
  * 文件名带毫秒时间戳：<name>_YYYYMMDD_HHMMSS_mmm.png，时间戳取“同步脉冲上升沿时刻”；
  * 同一帧同时：存 PNG → 在 Maix 屏显示 → 转 RGB565 经 SPI 发走；
  * --name A / --name B 区分两块板；不传时读同目录 name.txt。

用法：
    python3 maixcam2_stereo_capture.py --name A            # 采 30 张自动停（默认）
    python3 maixcam2_stereo_capture.py --name B --frames 0 # 一直采，Ctrl-C 停
    python3 maixcam2_stereo_capture.py --name A --no-sync --interval 1.5  # 每 1.5 秒一张
    python3 maixcam2_stereo_capture.py --name A --no-send  # 只存不发

版本
----
    VERSION = "1.3.0"   （采集脚本独立版本号；启动横幅会打印）
    1.0.0  初版：等 3Hz 同步脉冲，帧存 frames/，文件名带毫秒时间戳
    1.0.1  打包成应用直接启动时（launcher 不传 --name），从同目录 name.txt 读 A/B 前缀
    1.0.2  采集时在 Maix 屏上显示当前帧（--no-display 关）；时间戳改为脉冲上升沿时刻
    1.1.0  采集的同时继续通过 SPI 上传图像到 FPGA（--no-send 关），
           FPGA 显示 / 3Hz 同步链路不断；采集只是额外存盘
    1.1.1  不再清空旧图：每次启动在 frames/ 下新建一个 <name>_<启动时刻> 子目录，
           本次的图只写进这个子目录，历史记录保留
    1.1.2  修屏幕不同步：disp.show 放到 cam.read 之后立刻执行（原来在 PNG 存盘之后，
           PNG 要 1~2 秒且两块板耗时不一样，导致 Maix 屏刷新看起来不同步）；
           存图默认 JPEG（硬件编码快），--save-format png 可选；循环保持 3Hz
    1.1.3  修 0 字节存盘：disp.show 放回存盘之后，并给 display 传 img.copy()，
           避免显示占用/弄坏相机 buffer（--no-display 实测 19/19 帧正常）
    1.2.0  数据可靠性优先：一帧必须完整写入磁盘（save + fsync + 大小校验，
           失败重试一次，仍失败则放弃该帧）之后，才更新屏幕显示和 SPI 上传；
           写盘前不刷新画面，宁可牺牲帧率
    1.3.0  流程简化（标定采集用）：默认采够 30 张自动停；没接同步脉冲时按
           --interval 秒自动拍一张（方便挪动棋盘格），等脉冲超时也自动降级；
           文件名 = <name>_<序号>_<日期_时间>_<毫秒>.jpg（序号+时间戳，方便两路配对）
"""
import argparse
import binascii
import os
import shutil
import struct
import sys
import time

VERSION = "1.3.0"

HERE = os.path.dirname(os.path.abspath(__file__))
FRAME_ROOT = os.path.join(HERE, "frames")        # 母文件夹：保留历次记录
FRAME_DIR = FRAME_ROOT                            # 本次运行的实际目录（启动时建子目录）

# ---------------- SPI 协议常量（必须和 FPGA 侧一致，与发送端相同） ----------------
XFER_SIZE = 4096
PREAMBLE = b"\xAA" * 16
MAGIC = b"\xA5\x5A\xC3\x3C"
PKT_HDR = 0x01
PKT_DATA = 0x02
PKT_END = 0x03
PKT_INFO = 0x10
FMT_RGB888 = 0
FMT_RGB565 = 1
FMT_GRAY8 = 2
HDR_FIXED = len(PREAMBLE) + len(MAGIC) + 1 + 1 + 2 + 2
PAYLOAD_MAX = XFER_SIZE - HDR_FIXED - 2
FMT_CFG = {"rgb888": (FMT_RGB888, 3), "rgb565": (FMT_RGB565, 2), "gray8": (FMT_GRAY8, 1)}

MAIX_PINS = (
    ("B18", "SPI2_MOSI"),
    ("B19", "SPI2_MISO"),
    ("B20", "SPI2_SCK"),
    ("B21", "SPI2_CS1"),
)
SPI_ID = 2
SPI_HW_CS = 1


def parse_args():
    p = argparse.ArgumentParser(description="MaixCAM2 立体标定采集（3Hz 同步，带时间戳，同时 SPI 上传 FPGA）")
    p.add_argument("--name", default=None, help="文件名前缀，如 A / B（不传时读 name.txt，没有则 cam）")
    p.add_argument("--width", type=int, default=400)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--spi-hz", type=int, default=13_000_000)
    p.add_argument("--fmt", default="rgb565", choices=["rgb565", "rgb888", "gray8"],
                   help="SPI 上传格式（默认 rgb565；采集 PNG 始终保留 RGB888）")
    p.add_argument("--sync-pin", default="A4", help="同步脉冲输入脚（默认 A4；none=不等）")
    p.add_argument("--frames", type=int, default=30, help="采够 N 帧后退出（默认 30；0=一直采）")
    p.add_argument("--interval", type=float, default=1.5,
                   help="没同步脉冲时每帧间隔秒数（默认 1.5，方便挪棋盘格）")
    p.add_argument("--no-sync", action="store_true")
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--no-send", action="store_true", help="只存 PNG，不通过 SPI 上传")
    p.add_argument("--stats-sec", type=float, default=2.0)
    p.add_argument("--save-format", default="jpg", choices=["jpg", "png"],
                   help="存盘格式（默认 jpg：硬件编码快，循环能保持 3Hz；png 约 1-2 秒/张）")
    args, _unknown = p.parse_known_args()   # launcher 会多传一个 APP start_param
    if args.name is None:
        try:
            with open(os.path.join(HERE, "name.txt"), "r") as f:
                args.name = f.read().strip() or "cam"
        except Exception:
            args.name = "cam"
    return args


def stamp_name(prefix, ts, idx):
    """<prefix>_<序号>_<YYYYMMDD_HHMMSS>_<mmm>：序号 + 毫秒时间戳，两路可按时间配对"""
    ms = int(round(ts * 1000))
    t = time.localtime(ts)
    return "%s_%03d_%s_%03d" % (prefix, idx, time.strftime("%Y%m%d_%H%M%S", t), ms % 1000)


def have_numpy():
    try:
        import numpy
        return True
    except Exception:
        return False


def rgb888_to_rgb565(data, width, height):
    import numpy as np
    a = np.frombuffer(data, dtype=np.uint8)
    if a.size != width * height * 3:
        raise ValueError("RGB888 长度 %d 不对" % a.size)
    a = a.reshape(height, width, 3)
    r = (a[..., 0].astype(np.uint16) >> 3) << 11
    g = (a[..., 1].astype(np.uint16) >> 2) << 5
    b = a[..., 2].astype(np.uint16) >> 3
    return (r | g | b).astype("<u2").tobytes()


def build_xfer(ptype, seq, idx, payload):
    n = len(payload)
    if n > PAYLOAD_MAX:
        raise ValueError("payload %d > %d" % (n, PAYLOAD_MAX))
    head = PREAMBLE + MAGIC + struct.pack("<BBHH", ptype, seq & 0xFF, idx & 0xFFFF, n)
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
    return send_xfer(spi_dev, PKT_END, seq, idx, struct.pack("<H", nchunks))


def main():
    args = parse_args()

    # 不再清空旧图：在 frames/ 下按本次启动时刻新建子目录，历史记录保留
    os.makedirs(FRAME_ROOT, exist_ok=True)
    run_tag = "%s_%s" % (args.name, time.strftime("%Y%m%d_%H%M%S", time.localtime()))
    run_dir = os.path.join(FRAME_ROOT, run_tag)
    os.makedirs(run_dir, exist_ok=True)
    FRAME_DIR = run_dir
    print("本次输出子目录: %s" % run_dir)

    while True:
        try:
            from maix import camera, image, pinmap, gpio, spi, err
            break
        except ImportError:
            print("找不到 maix 模块（1 秒后重试）")
            time.sleep(1.0)

    # ---- SPI（上传 FPGA） ----
    spi_dev = None
    if not args.no_send:
        while True:
            try:
                for pin, func in MAIX_PINS:
                    err.check_raise(pinmap.set_pin_function(pin, func),
                                    "set %s -> %s failed" % (pin, func))
                spi_dev = spi.SPI(SPI_ID, spi.Mode.MASTER, args.spi_hz,
                                  polarity=0, phase=0, bits=8, hw_cs=SPI_HW_CS)
                break
            except Exception as e:
                print("[spi] 初始化失败: %s（1 秒后重试）" % e)
                time.sleep(1.0)

    # ---- 3Hz 同步脉冲输入 ----
    sync_gpio = None
    if not args.no_sync and args.sync_pin and args.sync_pin.lower() != "none":
        try:
            pinmap.set_pin_function(args.sync_pin, "GPIO" + args.sync_pin)
            _pull = getattr(gpio.Pull, "PULL_NONE", None) or getattr(gpio.Pull, "PULL_UP", None)
            sync_gpio = gpio.GPIO(args.sync_pin, gpio.Mode.IN, _pull)
        except Exception as e:
            print("[sync] %s GPIO 初始化失败: %s（改为自由采集）" % (args.sync_pin, e))
            sync_gpio = None

    # ---- 摄像头 ----
    while True:
        try:
            cam = camera.Camera(width=args.width, height=args.height,
                                format=image.Format.FMT_RGB888, fps=args.fps)
            break
        except Exception as e:
            print("[camera] 打开 %dx%d 失败: %s（1 秒后重试）" % (args.width, args.height, e))
            time.sleep(1.0)

    # ---- 显示 ----
    disp = None
    if not args.no_display:
        try:
            from maix import display as _disp_mod
            disp = _disp_mod.Display()
        except Exception as e:
            print("[display] 预览初始化失败: %s" % e)
            disp = None

    fmt_code, bpp = FMT_CFG[args.fmt]

    print("=" * 68)
    print("MaixCAM2 立体标定采集 + SPI 上传")
    print("  版本      : %s" % VERSION)
    print("  前缀      : %s" % args.name)
    print("  图像      : %dx%d  存盘(%s) + SPI上传(%s)" % (args.width, args.height, args.save_format.upper(), args.fmt))
    print("  SPI       : SPI2 %.1f MHz mode0 CS1(B21)" % (args.spi_hz / 1e6))
    print("  同步      : %s" % (("等 %s 的 3Hz 脉冲（超时降级为 %.1f 秒间隔）" % (args.sync_pin, args.interval)) if sync_gpio is not None else "不用同步（每 %.1f 秒一张）" % args.interval))
    print("  输出目录  : %s" % FRAME_DIR)
    print("  屏幕预览  : %s" % ("开" if disp is not None else "关"))
    print("=" * 68)

    if spi_dev is not None:
        info = b"MAIXCAM2-CALIB-CAP v%s %dx%d %s" % (VERSION.encode(), args.width, args.height, args.fmt.encode())
        send_xfer(spi_dev, PKT_INFO, 0, 0, info)
        send_xfer(spi_dev, PKT_INFO, 0, 0, info)

    def pin_val(g):
        try:
            return g.value()
        except Exception:
            return g.get_value()

    def wait_pulse(g, timeout=2.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if pin_val(g) == 0:
                while time.monotonic() - t0 < timeout and pin_val(g) == 0:
                    time.sleep(0.0005)
                if pin_val(g) == 1:
                    return True
            else:
                time.sleep(0.0005)
        return False

    seq = 0
    n = 0
    frames_ok = 0
    frames_fail = 0
    t_last = time.monotonic()
    f_last = 0
    while True:
        ts_edge = None
        if sync_gpio is not None:
            if wait_pulse(sync_gpio, 2.0):
                ts_edge = time.time()          # 时间戳 = 同步脉冲上升沿时刻
                time.sleep(0.040)              # 等 sensor 出脉冲之后的新帧
            else:
                # 没脉冲就降级：关掉同步，改成固定间隔，别空转
                print("[sync] 2 秒没等到脉冲（检查 P2-9/P2-10 -> A4），降级为 %.1f 秒间隔" % args.interval)
                sync_gpio = None
                time.sleep(args.interval)
        else:
            time.sleep(args.interval)          # 没同步脉冲：每 --interval 秒拍一张
        try:
            img = cam.read()
            if ts_edge is None:
                ts_edge = time.time()
            # 先完整写盘（0 字节重试），再显示/上传
            path = os.path.join(FRAME_DIR, stamp_name(args.name, ts_edge, n) + "." + args.save_format)
            saved = False
            for attempt in (1, 2):
                try:
                    img.save(path)
                    sz = os.path.getsize(path) if os.path.exists(path) else 0
                    if sz > 0:
                        fd = os.open(path, os.O_RDONLY)
                        try:
                            os.fsync(fd)
                        finally:
                            os.close(fd)
                        saved = True
                        break
                    print("[save] 写入 0 字节（第 %d 次），重试: %s" % (attempt, os.path.basename(path)))
                except Exception as e:
                    print("[save] 写入失败（第 %d 次）: %s" % (attempt, e))
                time.sleep(0.05)
            if not saved:
                print("[save] 本帧保存失败，放弃该帧（不显示、不上传）")
                continue
            n += 1
            # 完整落盘后才更新屏幕（copy 一份，别把相机 buffer 交给 display）
            if disp is not None:
                try:
                    disp.show(img.copy() if hasattr(img, "copy") else img)
                except Exception as e:
                    print("[display] show 失败: %s" % e)
            # SPI 上传（和发送端完全相同的协议/时序）
            if spi_dev is not None:
                raw = img.to_bytes()
                data = rgb888_to_rgb565(raw, args.width, args.height) if args.fmt == "rgb565" else raw
                if send_frame(spi_dev, data, args.width, args.height, fmt_code, bpp, seq,
                              int(args.fps * 10)):
                    frames_ok += 1
                else:
                    frames_fail += 1
                seq = (seq + 1) & 0xFF
        except Exception as e:
            print("[frame] 取图/保存/发送失败: %s" % e)
            time.sleep(0.05)
            continue

        now = time.monotonic()
        if now - t_last >= args.stats_sec:
            print("  frame=%d  ok=%d  fail=%d  %.2f fps  saved=%d" %
                  (seq, frames_ok, frames_fail, (n - f_last) / (now - t_last), n))
            t_last = now
            f_last = n
        if args.frames and n >= args.frames:
            print("采够 %d 帧，退出。目录: %s" % (args.frames, FRAME_DIR))
            break


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已停止。")
