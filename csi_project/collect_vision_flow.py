"""
视觉手势采集脚本（光流版，无mediapipe依赖）
=============================================
用OpenCV光流法提取手势运动特征，完全不依赖mediapipe/protobuf。
光流特征与CSI特征在物理意义上高度一致——两者都捕捉运动动态，
在论文中表述为"双模态运动感知融合"更有说服力。

依赖：pip install opencv-python numpy
用法：python collect_vision_flow.py
"""

import cv2
import json
import os
import numpy as np
from datetime import datetime

# ============================================================
VISION_DATA_DIR   = "data/vision"
FRAMES_PER_SAMPLE = 10
SAMPLES_TARGET    = 50
# 光流特征维度：每帧提取 (magnitude_mean, magnitude_std,
#               angle_mean, angle_std, flow_x_mean, flow_y_mean) 共6维
FEATURE_DIM       = 6

GESTURES = {0:"静止", 1:"左挥", 2:"右挥", 3:"上推", 4:"画圈"}
GESTURE_TIPS = {
    0: "放下手完全不动，保持静止",
    1: "手从右向左大幅平挥",
    2: "手从左向右大幅平挥",
    3: "手掌向前用力推出",
    4: "顺时针画一个大圆",
}
# ============================================================


def extract_optical_flow_features(prev_gray, curr_gray):
    """
    用Lucas-Kanade稀疏光流提取运动特征
    返回：6维特征向量
      [幅度均值, 幅度标准差, 角度均值, 角度标准差, x方向均值, y方向均值]
    """
    # 检测特征点（Shi-Tomasi角点）
    corners = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=50,
        qualityLevel=0.3, minDistance=7)

    if corners is None or len(corners) < 3:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    # 计算光流
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, corners, None)

    if next_pts is None:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    # 只保留成功跟踪的点
    good_prev = corners[status == 1]
    good_next = next_pts[status == 1]

    if len(good_prev) < 2:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    # 计算运动向量
    flow = good_next - good_prev          # shape: (N, 2)
    fx, fy = flow[:, 0], flow[:, 1]

    magnitude = np.sqrt(fx**2 + fy**2)
    angle     = np.arctan2(fy, fx)       # -π ~ π

    features = np.array([
        float(np.mean(magnitude)),
        float(np.std(magnitude)),
        float(np.mean(angle)),
        float(np.std(angle)),
        float(np.mean(fx)),
        float(np.mean(fy)),
    ], dtype=np.float32)

    return features


def visualize_flow(frame, prev_gray, curr_gray):
    """在画面上绘制光流箭头（可视化用）"""
    corners = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=30,
        qualityLevel=0.3, minDistance=10)
    if corners is None:
        return frame

    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, corners, None)
    if next_pts is None:
        return frame

    display = frame.copy()
    for i, (p, n) in enumerate(zip(corners, next_pts)):
        if status[i] == 0:
            continue
        px, py = int(p[0][0]), int(p[0][1])
        nx, ny = int(n[0][0]), int(n[0][1])
        # 放大箭头让它更明显
        dx, dy = nx - px, ny - py
        end_x  = int(px + dx * 3)
        end_y  = int(py + dy * 3)
        cv2.arrowedLine(display, (px, py), (end_x, end_y),
                        (0, 255, 100), 2, tipLength=0.3)
        cv2.circle(display, (px, py), 3, (255, 100, 0), -1)
    return display


def count_existing(label):
    if not os.path.exists(VISION_DATA_DIR):
        return 0
    return sum(1 for f in os.listdir(VISION_DATA_DIR)
               if f.startswith(f"vis_{label}_") and f.endswith('.json'))


def show_progress():
    print("\n" + "="*52)
    print("  视觉采集进度（光流特征）：")
    for label, name in GESTURES.items():
        n   = count_existing(label)
        bar = '█' * min(n, SAMPLES_TARGET) + '░' * max(0, SAMPLES_TARGET - n)
        bar = bar[:20]
        ok  = "✓" if n >= SAMPLES_TARGET else " "
        print(f"  {ok}[{label}]{name:4s}: {bar} {n:3d}/{SAMPLES_TARGET}")
    total = sum(count_existing(l) for l in GESTURES)
    print(f"\n  合计: {total}/{len(GESTURES)*SAMPLES_TARGET}")
    print("="*52)


def collect_one_gesture(label, name, cap):
    print(f"\n{'='*52}")
    print(f"  采集【{name}】 — {GESTURE_TIPS[label]}")
    print(f"  已有 {count_existing(label)}/{SAMPLES_TARGET} 组")
    print(f"  操作: 做手势后按[空格]截取 | [q]返回菜单 | [ESC]退出")
    print("="*52)

    # 读第一帧作为光流的基准
    ret, prev_frame = cap.read()
    if not ret:
        return True
    prev_frame = cv2.flip(prev_frame, 1)
    prev_gray  = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    while count_existing(label) < SAMPLES_TARGET:
        ret, frame = cap.read()
        if not ret:
            break
        frame     = cv2.flip(frame, 1)
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 绘制光流可视化
        display = visualize_flow(frame, prev_gray, curr_gray)

        # 计算即时运动幅度（用于显示"手势强度"）
        feat    = extract_optical_flow_features(prev_gray, curr_gray)
        motion  = feat[0]   # 运动幅度均值

        # UI叠加
        n_now = count_existing(label)
        bar_w = int(min(motion * 30, 200))  # 运动强度条

        cv2.rectangle(display, (0, 0), (display.shape[1], 50), (25, 25, 25), -1)
        cv2.putText(display, f"{name}  {n_now}/{SAMPLES_TARGET}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

        # 运动强度条
        cv2.rectangle(display, (10, 30), (210, 44), (60,60,60), -1)
        color = (0,255,0) if motion > 1.5 else (0,150,255)
        if bar_w > 0:
            cv2.rectangle(display, (10, 30), (10+bar_w, 44), color, -1)
        cv2.putText(display, f"motion:{motion:.1f}",
                    (215, 43), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
        cv2.putText(display, "Space=截取  q=菜单",
                    (10, display.shape[0]-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180,180,180), 1)

        cv2.imshow("视觉手势采集（光流）", display)
        key = cv2.waitKey(30) & 0xFF

        prev_gray = curr_gray  # 更新基准帧

        if key == 27:    # ESC
            return False
        if key == ord('q'):
            return True

        if key == ord(' '):  # 空格：采集10帧光流特征
            print(f"  采集 {FRAMES_PER_SAMPLE} 帧...", end='', flush=True)
            sample_features = []
            ref_gray = curr_gray.copy()  # 以当前帧作为参考

            for fi in range(FRAMES_PER_SAMPLE):
                ret2, f2 = cap.read()
                if not ret2:
                    break
                f2       = cv2.flip(f2, 1)
                g2       = cv2.cvtColor(f2, cv2.COLOR_BGR2GRAY)
                feat_f   = extract_optical_flow_features(ref_gray, g2)
                sample_features.append(feat_f.tolist())
                ref_gray = g2
                # 更新显示
                disp2 = visualize_flow(f2, ref_gray, g2)
                cv2.imshow("视觉手势采集（光流）", disp2)
                cv2.waitKey(33)

            if len(sample_features) == FRAMES_PER_SAMPLE:
                os.makedirs(VISION_DATA_DIR, exist_ok=True)
                ts    = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                fname = f"vis_{label}_{name}_{ts}.json"
                with open(os.path.join(VISION_DATA_DIR, fname), 'w') as jf:
                    json.dump({
                        'label':   label,
                        'gesture': name,
                        'frames':  sample_features,   # (10, 6)
                        'feature': 'optical_flow',
                        'dim':     FEATURE_DIM,
                    }, jf)
                n2 = count_existing(label)
                print(f" ✓  ({n2}/{SAMPLES_TARGET})")
            else:
                print(" ✗ 帧数不足，重试")

    return True


def main():
    print("="*55)
    print("  视觉手势采集（光流特征版）")
    print("  无mediapipe依赖，直接使用OpenCV")
    print("="*55)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[✗] 无法打开摄像头")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("[✓] 摄像头已打开")

    try:
        while True:
            show_progress()
            all_done = all(count_existing(l) >= SAMPLES_TARGET
                           for l in GESTURES)
            if all_done:
                print("\n🎉 所有手势视觉数据采集完毕！")
                print("  下一步: python train_vision_model.py")
                break

            print("\n选择手势：")
            for label, name in GESTURES.items():
                n  = count_existing(label)
                st = "✓" if n >= SAMPLES_TARGET else f"还差{SAMPLES_TARGET-n}组"
                print(f"  {label}: {name:4s} ({st})")
            print("  q: 退出")

            choice = input("\n请输入: ").strip().lower()
            if choice == 'q':
                break
            if choice not in [str(k) for k in GESTURES.keys()]:
                print("  无效输入")
                continue

            label = int(choice)
            cont  = collect_one_gesture(label, GESTURES[label], cap)
            if not cont:
                break

    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        show_progress()
        print(f"\n数据保存在: {os.path.abspath(VISION_DATA_DIR)}")


if __name__ == "__main__":
    main()
