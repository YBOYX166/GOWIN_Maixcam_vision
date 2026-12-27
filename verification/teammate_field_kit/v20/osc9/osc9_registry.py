"""E99 OSC9 only. No command here downloads, selects or modifies firmware."""
from dataclasses import dataclass
from hashlib import sha256
import ipaddress
import json
import os
from pathlib import Path
import re
import site
import subprocess
import sys

HERE = Path(__file__).resolve().parent
KIT = HERE.parents[1]
ROOT = KIT.parents[1]
DATA = KIT / "handoff_logs/v20_osc9"
RESULTS = ROOT / "board_test_kit/results_v11"
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
sys.path[:0] = [str(HERE.parent), str(ROOT/"software/host_pc"), str(ROOT/"verification/sim_python")]
import numpy as np
sys.path.append(site.getusersitepackages())
import record as form
from rig_audit import need, cv2
cv2.setNumThreads(1)
from geometry_v11 import measure
from geometry_v11.quality.cloud_profile import CloudWire, coefficients

SCHEMA = "PG200-V20-OSC9-TRIAD-1"
LIVE = "local_verified_osc9"
RUN = re.compile(r"(swift|guard42)_\d{8}_\d{6}_\d{6}_s[123]")
HEX = re.compile("[a-f0-9]{64}")


def digest(data):
    return sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":")).encode("utf8")


def local(path):
    need(path.resolve(strict=True) == path and path.is_file() and path.stat().st_nlink == 1,
         "原件路径异常 " + path.name)
    return path


@dataclass(frozen=True)
class Station:
    tag: dict
    geom: object
    grid: bytes
    # Never deserialize callables or an acquisition mode from a saved set.
    watch: object
    transport: str | None


def camera(geom, cal):
    p, r = np.asarray(cal["P1"], float), np.asarray(cal["P2"], float)
    need(p.shape == r.shape == (3, 4) and np.isfinite([p, r]).all() and p[0, 0] > 0,
         "无有效的 VGA 校正矩阵")
    expected = dict(fx=p[0, 0], fy=p[1, 1], cx=p[0, 2], cy=p[1, 2],
                    d_cx=p[0, 2]-r[0, 2], baseline_mm=-r[0, 3]/p[0, 0])
    cam = measure.camera(geom)
    need(all(abs(cam[k]-v) < 1.e-6 for k, v in expected.items())
         and abs(cam["baseline_mm"]-cal["baseline_mm"]) < 1.e-6
         and geom.wire.constants == coefficients(cam), "标定与板上双目投影不符")
    return cam


def qualify(geom, grid, binding, summary, cal, station_kind):
    """Run only after the existing loader has reconstructed and verified the station."""
    w = geom.wire
    need(station_kind in ("active_optical", "active_station"), "没有本机注册")
    if station_kind == "active_station":
        need(binding["transport"] == "OSC9" and binding["capture_class"] == 42,
             "此程序只接收原生 OSC9，不能用 OSR1/2/3 或其他协议")
    need(RUN.fullmatch(binding["run"]) and binding.get("transport", "OSC9") == "OSC9"
         and getattr(geom, "capture_class", None) == 42 and isinstance(w, CloudWire)
         and (w.width, w.height, w.epoch) == (640, 480, 99)
         and binding["epoch"] == 99 and binding["wire_id"] == w.calib_id
         and w.calib_id not in (0, 0x09000001, 0xfade0001) and binding["accuracy_verified"] is False,
         "仅支持已核验的 E99 OSC9 VGA 42 帧档")
    need(summary["binding"] == binding and summary["hardware_matches"] is True
         and summary["matched"] == summary["validated"] >= 120
         and summary["hardware_errors"] == {} and summary["accuracy_verified"] is False
         and summary["sensor"]["capture_class"] == 42
         and 41.8 <= summary["rate"]["sensor_hz"] <= 42.25, "42 档本机实测见证缺失或不符")
    need(type(grid) is bytes and len(grid) == 31*41*8 and digest(grid) == binding["grid"]
         and all(HEX.fullmatch(s) for s in (cal["fit_sha256"], binding["bit"], binding["calibration"])),
         "原生格网或光学摘要不符")
    return dict(scope=LIVE, schema=SCHEMA, registration=station_kind, transport="OSC9",
                capture_class=42, epoch=99, frac=6, calib_id=w.calib_id, flags=w.flags | 1,
                grid=binding["grid"], fit=cal["fit_sha256"], camera=camera(geom, cal),
                proof=digest(canonical(summary)), station=digest(canonical(binding)),
                accuracy_verified=False)


def latest(base):
    """Use load attempts, never 'most recent successful result'. No fallback."""
    need(base.resolve(strict=True) == base and base.is_dir(), "本机没有验收目录")
    loads = [local(x) for pat in ("wired_*/load.tcl", "trial19_*/load.tcl") for x in base.glob(pat)]
    need(loads, "未找到本机 SRAM 下载记录")
    ranked = sorted(((p.stat().st_mtime_ns, p) for p in loads), reverse=True)
    t, path = ranked[0]
    need(len(ranked) == 1 or t > ranked[1][0], "最近两次下载时间冲突，须重验本机注册")
    need(local(path.with_name("result.txt")).stat().st_mtime_ns >= t, "最近一次下载未完成")
    return path.parent.name, t


# This read-only interface query deliberately mirrors V19 station.ps1.
# Do not trust PG200_LOCAL_* inherited from a different shell / adapter.
PORT = r"""
$ErrorActionPreference='Stop'
$cards=@(Get-NetAdapter -Physical | Where-Object {
    $_.Status -eq 'Up' -and $_.FullDuplex -and $_.LinkSpeed -eq '1 Gbps' -and $_.MediaType -eq '802.3' -and
    !(Get-NetRoute -InterfaceIndex $_.ifIndex -DestinationPrefix '0.0.0.0/0' -ErrorAction SilentlyContinue)
})
if ($cards.Count -ne 1) {exit 11}
$card=$cards[0]
$ip=@(Get-NetIPAddress -InterfaceIndex $card.ifIndex -AddressFamily IPv4 | Where-Object AddressState -eq 'Preferred')
if ($ip.Count -ne 1) {exit 12}
Write-Output $ip[0].IPAddress
Write-Output $card.MacAddress
"""


def endpoint():
    p = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", PORT],
                       capture_output=True, timeout=25, creationflags=subprocess.CREATE_NO_WINDOW)
    need(p.returncode == 0, "需要本机唯一已连接、无默认网关、全双工的专用千兆以太网卡")
    ip, mac = p.stdout.decode("ascii").strip().splitlines()
    need(ip in ("192.168.77.1", "192.168.137.1") and re.fullmatch(r"([A-Fa-f0-9]{2}-){5}[A-Fa-f0-9]{2}", mac),
         "直连地址或网卡异常，未更改任何系统设置")
    return ip, mac


def bound_endpoint(src, ip, mac):
    # Same two fixed hardware literals that live_binding.rebuilt_session decodes.
    address, = re.findall(rb"48'h([a-f0-9A-F]{12}),48'h", src)
    header, = re.findall(rb"160'h([a-f0-9A-F]{40}),", src)
    need(address.decode("ascii").lower() == mac.replace("-", "").lower()
         and ipaddress.IPv4Address(bytes.fromhex(header.decode())[-4:]) == ipaddress.IPv4Address(ip),
         "此固件未绑定本机直连网卡，不能采样")


def registered():
    """Production only. Called at an explicit check / collection, never at import."""
    candidate = latest(RESULTS)
    wired = candidate[0]
    ip, mac = endpoint()
    os.environ.update(PG200_LOCAL_IP=ip, PG200_LOCAL_MAC=mac)
    sys.path[:0] = [str(ROOT/"verification/v19_verify"), str(ROOT/"verification/v11_verify")]
    import live_binding as lab
    need(lab.RESULTS == RESULTS, "站点路径不符")
    if wired.startswith("trial19_"):
        import selection
        from prove_live import session
        active = local(selection.ACTIVE)
        saved = active.read_bytes()
        entry = selection.selected()
        need(entry["wired"] == wired and entry["transport"] == "OSC9",
             "最新工作站不属于本机 OSC9 注册，不能读取 OSR 或借用旧配置")
        selection.current_trial(entry)
        signed, geom, grid = session(entry["proof"])
        proof = local(RESULTS/entry["proof"]/"summary.json")
        snap = proof.read_bytes()
        need(signed["receive_proof"] == digest(snap) == entry["summary"], "工作站证明变化")
        summary = json.loads(snap)
        binding = summary["binding"]
        kind, transport = "active_station", "OSC9"
    else:
        active = local(lab.ACTIVE)
        saved = active.read_bytes()
        entry = json.loads(saved)
        binding, geom, grid = lab.current()
        need(binding["wired"] == wired and entry["binding"] == binding and RUN.fullmatch(binding["run"]),
             "最近固件没有对应的本机 42 档注册")
        proof = local(RESULTS/entry["source"]/"summary.json")
        snap = proof.read_bytes()
        need(digest(snap) == entry["proof"], "光学验收记录变化")
        import guard_panel
        src = local(lab.PDS/binding["run"]/"src"/guard_panel.MAC)
        bound_endpoint(src.read_bytes(), ip, mac)
        summary = json.loads(snap)
        kind, transport = "active_optical", None
    _, cal = form.field.manifest()
    tag = qualify(geom, grid, binding, summary, cal, kind)
    need(binding["wired"] == wired, "固件与注册不符")
    program = local(RESULTS/wired/"result.txt")
    programmed = program.read_bytes()
    need(binding["done"] == digest(programmed), "下载确认不匹配")

    def watch():
        need(latest(RESULTS) == candidate and local(active).read_bytes() == saved
             and local(proof).read_bytes() == snap and local(program).read_bytes() == programmed,
             "注册、验收或固件已变化，停止本次采集")

    watch()
    return Station(tag, geom, grid, watch, transport)
