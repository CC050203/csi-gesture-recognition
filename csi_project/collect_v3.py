"""
CSI手势数据采集脚本 v3（正式采集版）
======================================
核心逻辑改变：先做手势，做完后按Enter截取最近N帧
这样确保保存的数据窗口包含真实的手势信号。

使用前提：
  1. ESP32已烧录 csi_receiver_modified.c
  2. 另开一个命令行持续 ping ESP32的IP（提高帧率）
  3. 帧率需达到 5fps 以上（先选 d 诊断）

依赖：pip install pyserial numpy
"""

import serial
import serial.tools.list_ports
import numpy as np
import csv
import os
import time
import threading
from datetime import datetime
from collections import deque

# ============================================================
# 配置
# ============================================================
SERIAL_PORT       = None       # None=自动检测
BAUD_RATE         = 115200
FRAMES_PER_SAMPLE = 10         # 每组样本帧数
SUBCARRIER_NUM    = 52
SAMPLES_TARGET    = 100        # 每种手势目标组数
DATA_DIR          = "data/raw_v2"   # 新目录，不覆盖旧数据
#DATA_DIR = "data/real_final"
GESTURES = {
    0: "静止",
    1: "左挥",
    2: "右挥",
    3: "上推",
    4: "画圈",
}

# 采集提示语
GESTURE_TIPS = {
    0: "放下手，完全不动，保持静止约3秒",
    1: "手从右向左平挥一次，幅度要大，然后保持静止",
    2: "手从左向右平挥一次，幅度要大，然后保持静止",
    3: "手掌朝前用力向上推出，然后放下",
    4: "手在空中顺时针画一个大圆，然后停下",
}
# ============================================================


class CSICollector:
    def __init__(self, port, baud=115200):
        self.port = port
        self.baud = baud
        self.ser = None
        self.running = False
        self.all_frames = deque(maxlen=10000)
        self.lock = threading.Lock()
        self.total_received = 0
        self._rate_times = deque(maxlen=30)

    def connect(self):
        try:
            self.ser = serial.Serial(self.port, BAUD_RATE, timeout=1)
            print(f"[✓] 串口已连接: {self.port} @ {BAUD_RATE}bps")
            return True
        except Exception as e:
            print(f"[✗] 串口连接失败: {e}")
            return False

    def _read_thread(self):
        while self.running:
            try:
                line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                if not line.startswith("CSI_RAW"):
                    continue
                parts = line.split(',')
                if len(parts) < 3 + SUBCARRIER_NUM + 1:
                    continue
                now = time.time()
                frame = {
                    'frame_id':  int(parts[1]),
                    'timestamp': int(parts[2]),
                    'amps':      [float(x) for x in parts[3:3 + SUBCARRIER_NUM]],
                    'rssi':      int(parts[3 + SUBCARRIER_NUM]),
                    'recv_time': now,
                }
                with self.lock:
                    self.all_frames.append(frame)
                    self.total_received += 1
                    self._rate_times.append(now)
            except Exception:
                continue

    def start(self):
        self.running = True
        threading.Thread(target=self._read_thread, daemon=True).start()

    def stop(self):
        self.running = False

    def fps(self):
        with self.lock:
            if len(self._rate_times) < 2:
                return 0.0
            elapsed = self._rate_times[-1] - self._rate_times[0]
            return (len(self._rate_times) - 1) / elapsed if elapsed > 0 else 0.0

    def total(self):
        with self.lock:
            return self.total_received

    def get_recent_frames(self, n):
        """获取最近n帧"""
        with self.lock:
            frames = list(self.all_frames)
            return frames[-n:] if len(frames) >= n else frames

    def frames_in_last_seconds(self, seconds):
        """获取最近N秒内的帧"""
        cutoff = time.time() - seconds
        with self.lock:
            return [f for f in self.all_frames if f['recv_time'] >= cutoff]


def auto_detect_port():
    ports = serial.tools.list_ports.comports()
    for p in ports:
        desc = (p.description or "").lower()
        if any(k in desc for k in ['cp210', 'ch340', 'ch341', 'ftdi', 'usb serial']):
            print(f"[自动检测] {p.device} ({p.description})")
            return p.device
    if ports:
        print(f"[自动检测] 使用: {ports[0].device}")
        return ports[0].device
    return None


def save_sample(frames, label, gesture_name):
    os.makedirs(DATA_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    fname = f"gesture_{label}_{gesture_name}_{ts}.csv"
    fpath = os.path.join(DATA_DIR, fname)
    with open(fpath, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['label', 'gesture', 'frame_idx', 'timestamp', 'rssi'] +
                        [f'amp_{i}' for i in range(SUBCARRIER_NUM)])
        for idx, frame in enumerate(frames):
            writer.writerow([label, gesture_name, idx,
                             frame['timestamp'], frame['rssi']] + frame['amps'])
    return fname


def count_existing(label):
    if not os.path.exists(DATA_DIR):
        return 0
    return sum(1 for f in os.listdir(DATA_DIR)
               if f.startswith(f"gesture_{label}_") and f.endswith('.csv'))


def show_progress(collector):
    fps_val = collector.fps()
    total = collector.total()
    print(f"\n{'='*55}")
    print(f"  实时帧率: {fps_val:.1f} fps  |  总收帧: {total}")
    if fps_val < 3:
        print(f"  ⚠ 帧率偏低！请确认ping命令在另一个窗口持续运行")
    print("  采集进度：")
    for label, name in GESTURES.items():
        n = count_existing(label)
        filled = min(n, SAMPLES_TARGET)
        bar = '█' * filled + '░' * (SAMPLES_TARGET - filled)
        bar = bar[:20]
        ok = "✓" if n >= SAMPLES_TARGET else " "
        print(f"  {ok}[{label}]{name:4s}: {bar} {n:3d}/{SAMPLES_TARGET}")
    total_n = sum(count_existing(l) for l in GESTURES)
    print(f"\n  合计: {total_n} / {len(GESTURES) * SAMPLES_TARGET} 组")
    print('='*55)


def diagnose(collector):
    """诊断帧率"""
    print("\n[诊断] 观测10秒...")
    counts = []
    prev = collector.total()
    for i in range(10):
        time.sleep(1)
        now = collector.total()
        delta = now - prev
        counts.append(delta)
        fps_val = collector.fps()
        print(f"  第{i+1:2d}秒: +{delta:2d}帧  即时fps={fps_val:.2f}")
        prev = now

    avg = np.mean(counts)
    print(f"\n[结论] 平均帧率: {avg:.1f} fps")
    if avg < 2:
        print("  ✗ 帧率严重不足，请：")
        print("    1. 确认ping命令在运行（ping ESP32的IP，持续不停）")
        print("    2. 确认ESP32固件输出CSI_RAW行")
        print("    3. 手机热点模式下帧率通常比路由器低，可以换成路由器")
    elif avg < 5:
        print("  ⚠ 帧率偏低，采集可以进行但会较慢")
        print("    建议继续ping，或加大ping频率: ping -i 0.02 <IP>")
    else:
        print("  ✓ 帧率良好，可以开始采集")
    return avg


def collect_gesture_session(collector, label, gesture_name):
    """
    【核心逻辑：先做手势，做完后按Enter截取】

    流程：
      1. 提示用户做手势
      2. 用户做完手势后按Enter
      3. 截取按Enter前2秒内的帧（包含手势信号）
      4. 保存，重复

    这样保证每个样本窗口包含的是真实手势，而不是等待期间的静止。
    """
    fps_val = collector.fps()
    if fps_val < 2:
        print(f"\n  ⚠ 当前帧率 {fps_val:.1f}fps 太低，请先提高帧率再采集")
        print("  （确认ping命令在运行，选 d 诊断）")
        return

    # 2秒内能收多少帧
    window_seconds = FRAMES_PER_SAMPLE / max(fps_val, 1.0)
    window_seconds = min(window_seconds * 1.5, 5.0)  # 留50%余量，最多5秒窗口

    print(f"\n{'='*55}")
    print(f"  开始采集【{gesture_name}】")
    print(f"  当前帧率: {fps_val:.1f}fps")
    print(f"  采集技巧: {GESTURE_TIPS[label]}")
    print(f"  操作方式: 做完手势后立刻按Enter，不要等")
    print(f"  随时输入 'b' 返回主菜单")
    print('='*55)

    while count_existing(label) < SAMPLES_TARGET:
        n_now = count_existing(label)
        remaining = SAMPLES_TARGET - n_now
        fps_val = collector.fps()
        print(f"\n  [{n_now}/{SAMPLES_TARGET}] 做手势后按Enter | fps={fps_val:.1f} | 还差{remaining}组")

        user_input = input("  > ").strip().lower()
        if user_input == 'b':
            break

        # 截取按Enter之前2-5秒内收到的帧（包含刚做的手势）
        recent = collector.frames_in_last_seconds(window_seconds)

        if len(recent) < FRAMES_PER_SAMPLE:
            # 帧数不够，尝试取更长窗口
            recent = collector.get_recent_frames(FRAMES_PER_SAMPLE * 2)

        if len(recent) < FRAMES_PER_SAMPLE:
            print(f"  ✗ 帧数不足（{len(recent)}帧），跳过。帧率={fps_val:.1f}fps")
            print(f"    提示：确认ping命令在运行")
            continue

        # 取最近的FRAMES_PER_SAMPLE帧
        frames_to_save = recent[-FRAMES_PER_SAMPLE:]
        fname = save_sample(frames_to_save, label, gesture_name)
        print(f"  ✓ 已保存（{n_now+1}/{SAMPLES_TARGET}）: {fname}")

    n_final = count_existing(label)
    if n_final >= SAMPLES_TARGET:
        print(f"\n  🎉 [{gesture_name}] 采集完成！共 {n_final} 组")
    else:
        print(f"\n  [{gesture_name}] 已采集 {n_final} 组，返回主菜单")


def main():
    print("=" * 60)
    print("  CSI手势数据采集工具 v3（正式采集版）")
    print("=" * 60)
    print("\n【重要】开始前请确认：")
    print("  1. 另一个命令行窗口正在持续运行 ping <ESP32的IP>")
    print("  2. ESP32已烧录修改版固件（输出CSI_RAW行）")
    print("  3. 距离ESP32天线 0.5~1米范围内采集")
    print("  4. 每次手势幅度要大，速度要慢（1-2秒完成）\n")

    port = SERIAL_PORT or auto_detect_port()
    if not port:
        port = input("请手动输入串口号: ").strip()

    collector = CSICollector(port, BAUD_RATE)
    if not collector.connect():
        return
    collector.start()

    print("\n[等待] 检测数据（3秒）...")
    time.sleep(3)

    if collector.total() == 0:
        print("[✗] 没有收到CSI_RAW数据！请检查固件和串口连接")
        return

    fps_val = collector.fps()
    print(f"[✓] 当前帧率: {fps_val:.1f} fps，总帧数: {collector.total()}")
    if fps_val < 5:
        print(f"[⚠] 帧率偏低，强烈建议先在另一窗口运行:")
        print(f"    Windows: ping 192.168.x.x -t")
        print(f"    Mac/Linux: ping -i 0.05 192.168.x.x")

    try:
        while True:
            show_progress(collector)

            all_done = all(count_existing(l) >= SAMPLES_TARGET for l in GESTURES)
            if all_done:
                print("\n🎉 所有手势采集完毕！")
                print(f"   数据目录: {os.path.abspath(DATA_DIR)}")
                print("   下一步: 修改 preprocess.py 的 DATA_DIR 为 'data/raw_v2'，然后运行")
                break

            print("\n操作选项：")
            print("  0-4  : 采集对应手势")
            print("  s    : 刷新进度")
            print("  d    : 诊断帧率")
            print("  q    : 退出")

            choice = input("\n请输入: ").strip().lower()

            if choice == 'q':
                break
            elif choice == 's':
                continue
            elif choice == 'd':
                diagnose(collector)
            elif choice in [str(k) for k in GESTURES.keys()]:
                label = int(choice)
                collect_gesture_session(collector, label, GESTURES[label])
            else:
                print("  无效输入")

    except KeyboardInterrupt:
        print("\n\n用户中断")
    finally:
        collector.stop()
        show_progress(collector)
        total_n = sum(count_existing(l) for l in GESTURES)
        print(f"\n本次采集完成，数据保存在: {os.path.abspath(DATA_DIR)}")


if __name__ == "__main__":
    main()

