"""Local-only field prompts. The optical check receives pixels, never field labels."""
import cv2
import numpy as np

import pose_check


ADVICE = {
    "camera_moved": "背景位置变了。检查支架和焦距。若变过机位，退出后从空场开新套。",
    "weak_background": "背景可跟踪的点不够。对照空场确认支架未动，检查双眼清晰度。",
    "light_changed": "画面亮度变化大。恢复原照明，避开灯光直射或投影。",
    "no_change": "与空场几乎相同。检查是否放好纸箱，表面能否和地面分开。",
    "one_eye_only": "仅一眼能分出目标。检查左右画面和遮挡。",
    "cut_off": "变化区域碰到画面边。两眼都要看全箱顶、底边和窄面。",
    "weak_object": "箱子轮廓或印刷纹理不足。检查清晰度、暗面和曝光。",
    "mixed_changes": "多处发生变化。让手、尺和路人离开，再拍一次。",
    "eyes_disagree": "两眼变化区域不一致。检查遮挡和两眼是否都看全箱子。",
    "repeat_pose": "双眼纹理与较早的姿态很像。请确认实物已绕底中心转动。",
    "weak_turn": "与较早的姿态相近。确认两次转动有明显区别。",
    "unavailable": "像素预检没有运行成功。请人工对照空场和前面的角度。",
}


def decode_checked(files):
    """Use the same 8-frame means already reviewed in memory by rig_audit.case."""
    pair = tuple(cv2.imdecode(np.frombuffer(files[f"{eye}_mean8.png"], np.uint8),
                              cv2.IMREAD_UNCHANGED) for eye in "LR")
    if any(a is None or a.shape != (480, 640) or a.dtype != np.uint8 for a in pair):
        raise ValueError("预检图规格不符")
    return pair


def diagnose(pairs):
    """Run outside integrity gates. A diagnostic failure can never erase an observation."""
    n = len(pairs) - 1
    if n < 1 or n > 3:
        raise ValueError("须有空场和一至三个姿态")
    try:
        evaluate = pose_check.compare if n == 3 else pose_check.prefix
        return evaluate(pairs[0], pairs[1:])
    except (ValueError, cv2.error, FloatingPointError, np.linalg.LinAlgError):
        return dict(state="review", stops=[
            dict(state="review", reasons=["unavailable"], repeat_of=None) for _ in range(n)
        ])


def _indication(index, entry):
    state = {"ok": "未见明显风险", "review": "请人工核对", "retake": "建议重拍"}[entry["state"]]
    previous = entry.get("repeat_of")
    extra = f"　对照第 {previous} 次" if previous else ""
    reasons = " ".join(ADVICE[r] for r in entry["reasons"])
    print(f"第 {index} 次摆放　{state}{extra}　{reasons}".rstrip())


def before_save(checked, pair):
    """Called on a pending, unsaved burst. A new physical angle needs new input."""
    if not checked:
        print("空场　请确认双眼都没有纸箱、卷尺和行人。")
        return "empty"
    row = diagnose([*checked, pair])["stops"][-1]
    _indication(len(checked), row)
    if row["state"] != "ok":
        print("原角度重拍按 R。转过箱子按 T 重填角度。已人工确认才按 Y 保存。")
    return row["state"]


def report(checked, number, tier):
    """Print by local ordinal only. Do not expose paths, item, yaw or measurements."""
    outcome = diagnose(checked)
    print(f"本机完整套装 {number}　{tier / 1000:g} m 档　取景预检")
    for index, entry in enumerate(outcome["stops"], 1):
        _indication(index, entry)
    return outcome["state"]
