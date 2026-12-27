"""Registered E99 lab collector. No socket is opened by import, help or check."""
import argparse
import struct
import subprocess
import threading
import time

from osc9_registry import DATA, LIVE, cv2, form, need, np, registered
from osc9_store import N, Writer, config, review

WINDOW = "V20 OSC9 42 | RAW L / RAW R | SPACE: 8 frames  ESC: exit"


class Tap:
    """Use only native decoder admissions following an explicit trigger."""
    def __init__(self):
        self.lock = threading.Lock()
        self.rx = None
        self.latest = None
        self.pending = None
        self.after = 0.
        self.full = threading.Event()

    def __call__(self, f):
        rx = self.rx
        if rx is None or rx.epoch is None:
            return
        frame = dict(f, relay=tuple(rx.epoch))
        with self.lock:
            self.latest = frame
            if self.pending is not None and not self.full.is_set() and f["seconds"] > self.after:
                self.pending.append(frame)
                if len(self.pending) == N:
                    self.full.set()

    def arm(self, trigger):
        with self.lock:
            need(self.pending is None, "上次采样尚未结束")
            # The live receiver timestamps last packet arrival. Discard in-flight exposures.
            self.after = trigger + .100
            self.pending = []
            self.full.clear()

    def take(self):
        with self.lock:
            result, self.pending = self.pending, None
            self.full.clear()
        need(result is not None and len(result) == N, "超时，未收到连续 8 帧")
        return result


def plan(fit):
    def triple(s):
        a, b, c = map(float, s.split())
        return [a, b, c]

    print("同一实物、同一机位、同一标记，先采空场再采三姿态。只采开发数据，单位毫米。")
    item = input("同一实物始终用同一代号，例如 A01 > ").strip()
    tier = form.read("距离档　1 半米　2 一米　3 两米　4 三米", form.choice(form.TIERS))
    first = form.read("底长 底宽 竖高，按外廓用空格隔开", triple)
    second = form.read("独立复量一次，底长 底宽 竖高", triple)
    h = form.read("左右镜头连线中点离地高度 h", float)
    r = form.read("镜头中点正下方到箱底两对角线交点的地面距离 r", float)
    surface = form.read("外观　1 有字纸箱　2 素色纸箱　3 白盒　4 深色盒　5 亮面盒", form.choice(form.SURFACE))
    light = form.read("光照　1 正常　2 明亮　3 偏暗", form.choice(form.LIGHT))
    p = config(item, tier, h, r, first, second, light, surface, fit)
    print("复量均值", *p["dims_mm"], "mm，中心距 %.1f mm。"%p["range_mm"])
    if input("确认本机双目与标定未变，固定照明与相机。输入 OK 后开始本地取景 > ").strip().upper() != "OK":
        raise KeyboardInterrupt
    return p


def key():
    k = cv2.waitKey(20) & 255
    if k == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        raise KeyboardInterrupt
    return k


def image(f, message):
    banner = np.full((42, 1280), 16, np.uint8)
    cv2.putText(banner, message, (16, 29), cv2.FONT_HERSHEY_SIMPLEX, .72, 244, 2)
    cv2.imshow(WINDOW, np.vstack((np.hstack((f["raw_left"], f["raw_right"])), banner)))


def trusted(f):
    return 100.-f["certificate"]["excluded"]/3072.


def health(rx):
    rx.drain()
    need(not rx.closed and not rx.failure, "接收器关闭或损坏，请检查注册、数据源和网卡独占")


def shoot(tap, writer):
    print("双眼完整、无人无手后按空格。候选只留内存，Y 才落盘，R 重拍，Esc 退出。")
    rx = tap.rx
    begin = time.perf_counter()
    step = writer.index
    while True:
        health(rx)
        with tap.lock:
            f = tap.latest
        if f is None or time.perf_counter()-f["seconds"] > .4:
            need(time.perf_counter()-begin < 8., "8 秒未收到新鲜 OSC9 帧，请确认不是 OSR/OSV 或模拟源")
            time.sleep(.02)
            continue
        begin = time.perf_counter()
        image(f, f"Step {step}/3    frame {f['frame_id']}    Q6 usable: {trusted(f):.1f}%   SPACE: capture    Esc: stop")
        if key() != 32:
            continue
        tap.arm(time.perf_counter())
        deadline = time.perf_counter()+3
        while not tap.full.is_set() and time.perf_counter() < deadline:
            health(rx)
            key()
        try:
            rows = tap.take()
            candidate = writer.candidate(rows)
        except (ValueError, struct.error) as exc:
            print("未保存。本次未通过，静止后再按空格。", exc)
            continue
        print("组内可用 Q6 像素占比 %.1f%% 至 %.1f%%。这只反映全图，不保证箱体深度。" %
              (min(map(trusted, rows)), max(map(trusted, rows))))
        j = 7
        while True:
            health(rx)
            image(rows[j], f"Pair {j+1}/8     1-8: inspect     Y: save all 8     R: retry     Esc: stop")
            k = key()
            if k in (ord("Y"), ord("y")):
                return candidate
            if k in (ord("R"), ord("r")):
                break
            if ord("1") <= k <= ord("8"):
                j = k-ord("1")


def collect(station):
    need(station.tag["scope"] == LIVE, "不接受非实测工作站")
    p = plan(station.tag["fit"])
    from geometry_v11.quality import cloud_input
    tap = Tap()
    station.watch()
    with cloud_input.live(station.geom, station.grid, reader="iocp",
                          transport=station.transport, on_frame=tap) as rx:
        tap.rx = rx
        writer = Writer(DATA, station, p)
        print("保存位置", writer.root)
        for i in range(4):
            if i == 0:
                print("先拍空场。取走人、箱子、卷尺和棋盘，只留箱底中心小标记。")
                yaw = None
            else:
                print(f"姿态 {i}/3　{p['item']} 箱底中心对同一标记。宽面正对记 0°，本次约 {([15,40,65][i-1])}°。")
                print("保持同方向。画面右端更远填正数，左端更远填负数。填总角度，不填相对转角。")
                while True:
                    yaw = form.read("实际角度", float)
                    try:
                        form.angle_ok(yaw, writer.angles)
                        break
                    except ValueError as exc:
                        print(exc)
            station.watch()
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            try:
                candidate = shoot(tap, writer)
            finally:
                cv2.destroyWindow(WINDOW)
            writer.save(candidate, yaw)
            print("8 对已写入。")
            del candidate
    need(not rx.failure, "接收器异常结束，暂不结算")
    print("开始逐字节回读本套 32 对原生数据。")
    result = writer.finish()
    print("已通过一整套。请保留原件。摘要", result["chain"])


def main():
    args = argparse.ArgumentParser(description="仅已注册 E99 OSC9 VGA 42 档，采集不操作 JTAG、串口或网卡配置。")
    args.add_argument("action", choices=("collect", "check"))
    mode = args.parse_args().action
    try:
        station = registered()
    except (KeyError, OSError, ValueError, RuntimeError, ImportError, TypeError, subprocess.SubprocessError) as exc:
        print("未能确认本机 OSC9 注册，已拒绝。未认证的队友机仅用 06/07。", type(exc).__name__, exc)
        return 1
    if mode == "collect":
        collect(station)
    else:
        review(DATA, station)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print("已退出，原先确认的组保留，未完成套组不计分。")
        raise SystemExit(2)
    except (ValueError, TypeError, OSError, KeyError, IndexError, ImportError, RuntimeError,
            OverflowError, struct.error, cv2.error) as error:
        print("本次未通过。请保留原件，不要用其他协议代替。", error)
        raise SystemExit(1)
