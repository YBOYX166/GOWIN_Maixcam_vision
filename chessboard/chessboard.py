import cv2
import numpy as np

# ===== 1. MacBook Air 15" (M5) 屏幕物理参数 =====
SCREEN_W, SCREEN_H = 2880, 1864

# ===== 2. 标定板配置 =====
INNER_CORNERS_X = 9        # 横向内角点数量
INNER_CORNERS_Y = 6        # 纵向内角点数量
COLS = INNER_CORNERS_X + 1  # 10 格
ROWS = INNER_CORNERS_Y + 1  # 7 格

# ===== 3. 按你的卡尺实测值等比补偿 =====
# 原先 220 px 实测为 24.0 mm，要凑准 25.0 mm，直接按比例放大：
OLD_PX = 220
MEASURED_MM = 24.0         # <-- 如果卡尺测的是比如 24.2，直接改这里
TARGET_MM = 25.0

square_px = round(OLD_PX * (TARGET_MM / MEASURED_MM))
print(f"补偿后的单格像素: {square_px} px (目标 {TARGET_MM} mm)")

# ===== 4. 绘制带白色静区（Quiet Zone）的棋盘格 =====
board_w = COLS * square_px
board_h = ROWS * square_px

if board_w > SCREEN_W or board_h > SCREEN_H:
    raise ValueError("棋盘格超出屏幕物理分辨率！")

canvas = np.full((SCREEN_H, SCREEN_W), 255, dtype=np.uint8)
offset_x = (SCREEN_W - board_w) // 2
offset_y = (SCREEN_H - board_h) // 2

for r in range(ROWS):
    for c in range(COLS):
        if (r + c) % 2 == 0:
            y1 = offset_y + r * square_px
            y2 = y1 + square_px
            x1 = offset_x + c * square_px
            x2 = x1 + square_px
            canvas[y1:y2, x1:x2] = 0

label = f"{INNER_CORNERS_X}x{INNER_CORNERS_Y} corners | {square_px} px (calibrated to {TARGET_MM} mm)"
cv2.putText(canvas, label, (60, SCREEN_H - 60),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, 120, 2, cv2.LINE_AA)

output_file = "chessboard_mba15_calibrated.png"
cv2.imwrite(output_file, canvas)
print(f"已保存: {output_file}")

# ===== 5. 全屏显示（按任意键退出） =====
win_name = "Stereo Calibration Chessboard"
cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
cv2.imshow(win_name, canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()
