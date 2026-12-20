#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FPGA 以太网调试通道 上位机测试脚本（UDP 广播接收）

FPGA 侧: fpga/src/eth_udp_tx.v
  - 目标 MAC ff:ff:ff:ff:ff:ff, 目标 IP 255.255.255.255, 目标端口 0x1234(4660)
  - 每 ~1ms 一包，payload 16 字节:
        'M''A''X''1' | seq(u32 BE) | status(u32 BE) | counter(u32 BE)
  - status 与 UART 的 b_pix 同格式:
        [31]=cal_locked, [30:29]=disp_mode, [28]=proc_ready,
        [27:26]=cmap_sel, [25:18]=invalid_pct, [17:10]=cal_dy_px(int8),
        [9:5]=dy_left(int5), [4:0]=dy_right(int5)
    counter = FPGA 100MHz 自由计数器 (10ns/tick)，可用来算真实到达间隔

用法:
  python3 tools/eth_debug_rx.py                # 监听 0.0.0.0:4660
  python3 tools/eth_debug_rx.py --port 4660 --duration 10
  python3 tools/eth_debug_rx.py --raw          # 只打印原始十六进制
"""
import argparse, socket, struct, sys, time


def s8(v):
    v &= 0xFF
    return v - 256 if v & 0x80 else v


def s5(v):
    v &= 0x1F
    return v - 32 if v & 0x10 else v


def decode_status(st):
    return {
        "cal_locked": (st >> 31) & 1,
        "mode": (st >> 29) & 3,
        "proc_ready": (st >> 28) & 1,
        "cmap": (st >> 26) & 3,
        "invalid_pct": (st >> 18) & 0xFF,
        "dy_px": s8((st >> 10) & 0xFF),
        "dy_left": s5((st >> 5) & 0x1F),
        "dy_right": s5(st & 0x1F),
    }


MODE = {0: "RAW A+B", 1: "RECT A+B", 2: "RECT A+DEPTH"}
CMAP = {0: "Turbo", 1: "Jet", 2: "Hot", 3: "Gray"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=0x1234)
    ap.add_argument("--bind", default="0.0.0.0")
    ap.add_argument("--duration", type=float, default=0, help="秒；0=一直收")
    ap.add_argument("--limit", type=int, default=0, help="收够多少包退出；0=不限")
    ap.add_argument("--raw", action="store_true")
    args = ap.parse_args()

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.bind((args.bind, args.port))
    s.settimeout(1.0)

    print(f"[eth_debug_rx] 监听 {args.bind}:{args.port} (Ctrl-C 退出)")
    t0 = time.time()
    n = 0
    last_seq = None
    lost = 0
    last_time = None
    last_counter = None

    try:
        while True:
            if args.duration and time.time() - t0 >= args.duration:
                break
            try:
                data, addr = s.recvfrom(2048)
            except socket.timeout:
                print("[eth_debug_rx] 超时：没有收到 UDP 包", file=sys.stderr)
                break

            n += 1
            now = time.time()
            if args.raw:
                print(f"{addr[0]} {len(data)}B {data.hex()}")
            elif len(data) >= 16 and data[:4] == b"MAX1":
                seq, status, counter = struct.unpack(">III", data[4:16])
                d = decode_status(status)
                if last_seq is not None:
                    gap = (seq - last_seq) & 0xFFFFFFFF
                    if gap > 1:
                        lost += gap - 1
                last_seq = seq
                rate = 0.0
                if last_time is not None and now > last_time:
                    rate = (counter - last_counter) * 10e-9 / (now - last_time)
                last_time, last_counter = now, counter
                extra = ""
                if rate:
                    extra = f"  dt={1/rate*1000:.2f}ms"
                print(f"seq={seq:8d}  mode={MODE.get(d['mode'], d['mode'])}  "
                      f"cal={d['cal_locked']}  rdy={d['proc_ready']}  "
                      f"cmap={CMAP.get(d['cmap'], d['cmap'])}  "
                      f"dy={d['dy_px']:+d}px  inv={d['invalid_pct']}%  "
                      f"dyL={d['dy_left']:+d}  dyR={d['dy_right']:+d}{extra}")
            else:
                print(f"{addr[0]} {len(data)}B (magic 不匹配) raw={data[:32].hex()}")

            if args.limit and n >= args.limit:
                break
            if n % 500 == 0:
                el = now - t0
                print(f"--- {n} 包 / {el:.1f}s = {n/max(el,1e-6):.1f} pkt/s，丢 {lost} ---")
    except KeyboardInterrupt:
        pass

    el = time.time() - t0
    print(f"\n[eth_debug_rx] 共 {n} 包 / {el:.1f}s，丢包 {lost}")


if __name__ == "__main__":
    main()
