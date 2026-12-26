"""Read-only display policy for an already selected station.

The ordinary receiver, camera, SRAM and UART audits still run independently.
Choosing a presentation never grants measurement or hardware approval.
"""
from dataclasses import dataclass
import re

# Selected E99 42 Hz families have a measured FPGA-XYZ presentation path.
# Explicit basic mode and all previous families retain the original profile.
ENHANCED_DEFAULT = True
ENHANCED_VIEW = "depth-xyz"
_RUN = re.compile(r"(osr2_guard42|osr3_guard42|dim42|mix42)_[0-9]{8}_[0-9]{6}_[0-9]{6}_s([123])")


@dataclass(frozen=True)
class Profile:
    enhanced: bool

    @property
    def view(self):
        return ENHANCED_VIEW if self.enhanced else "depth"

    @property
    def suffix(self):
        return "?pipeline=1&lead=1&view=" + self.view if self.enhanced else "?pipeline=1"

    def live(self):
        return dict(show=True, history=False, reader="iocp", chart=True, registered=True,
                    refinement="refine", split_surface=self.enhanced, lead=self.enhanced)

    def bench(self):
        return dict(worker=False, reader="iocp", port=18719, pipeline=True,
                    lead=self.enhanced, split_surface=self.enhanced, nic=True, query_com9=True)

    def check(self, view, row, health):
        """Ensure the measured client and lane actually ran the requested profile."""
        if (row["view"] != view or row["pipeline"] is not True or row["worker"] is not False
                or row["lead"] is not self.enhanced
                or (health.get("surface_lane") is not None) != self.enhanced):
            raise ValueError("实测页面或分析通道与所选配置不符")
        if self.enhanced:
            if (health["surface_lane"].get("adaptive") is not True
                    or type(row["header_schedules"]) is not int or row["header_schedules"] <= 0):
                raise ValueError("未观测到独立表面分析和帧头预读")
            if view == ENHANCED_VIEW:
                cloud = row.get("cloud") or {}
                if (cloud.get("source") != "FPGA_XYZ_dual_axis" or cloud.get("standalone") is not False
                        or "browser_cloud" not in row["stages"]):
                    raise ValueError("深度与 FPGA 双轴点云未在同一页面核验")
                if (row.get("entry") != self.suffix or row.get("spatial") is None
                        or not {"xyz_facets","xyz_pose","xyz_cuboid"} <= row["stages"].keys()):
                    raise ValueError("增强入口或空间模型的同帧核验缺失")


def resolve(binding, start, enhanced=None):
    """Use the proof's binding, never a guessed protocol or a packet header."""
    if enhanced is not None and type(enhanced) is not bool:
        raise ValueError("显示选项无效")
    if start["binding"] != binding:
        raise ValueError("接收记录与实板见证不一致")
    match = _RUN.fullmatch(binding["run"])
    if enhanced is None:
        enhanced = ENHANCED_DEFAULT and match is not None
    mixed = binding["run"].startswith("mix42")
    if not enhanced and not mixed:
        return Profile(False)
    if not match or binding.get("epoch") != 99 or binding.get("capture_class") != 42:
        raise ValueError("增强模式只支持已验证的 E99 42 档 OSR2 Guard、DIM42、OSR3 Guard 或 MIX42")
    family, seed = match.groups()
    osr3 = family in ("osr3_guard42", "mix42")
    dim = family in ("dim42", "mix42")
    mode = "OSR3" if osr3 else "OSR2"
    reader = start["receiver"]
    if (binding["transport"] != mode or reader.get("transport") != mode
            or start["reader"] != "iocp" or reader["native"].get("mode") != "iocp"):
        raise ValueError("实板与 IOCP 接收凭证不匹配，请关闭接收端后运行 OmniStereo.cmd confirm")
    # dim_receiver.enabled and qualification_osr3.host_proof perform the full
    # identity checks. Never infer either permission from the transport alone.
    if (("dim_camera" in binding) != dim or (dim and seed != "1")
            or ("host_bridge" in binding) != osr3 or ("witness" in binding) != osr3
            or (reader["native"].get("variant") == "ready3") != osr3):
        raise ValueError("相机配置或 OSR3 主机凭证不匹配")
    if mixed:
        import camera_policy as camera
        if (not camera.enabled(binding) or
                reader != camera.host_proof(binding["run"], binding["host_bridge"], replay=False)["reader"]):
            raise ValueError("组合版需要本次 IOCP 接收器与实板见证一致")
    return Profile(bool(enhanced))
