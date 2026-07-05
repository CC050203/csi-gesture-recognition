"""
CSI数据预处理脚本（v2修正版）
修复：小波去噪level过高导致全零问题
运行：python preprocess_fix2.py
"""

import os, csv
import numpy as np
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

try:
    import pywt
    HAS_PYWT = True
except ImportError:
    HAS_PYWT = False

DATA_DIR          = "data/raw_v2"
OUTPUT_DIR        = "data/processed"
SUBCARRIER_NUM    = 52
FRAMES_PER_SAMPLE = 10
GESTURES          = {0:"静止", 1:"左挥", 2:"右挥", 3:"上推", 4:"画圈"}


def wavelet_denoise(signal, wavelet='db2', level=1):
    """
    修正：level改为1（适配10帧短序列），wavelet改为db2（更短的滤波器）
    level=1时不会产生boundary effects警告
    """
    if not HAS_PYWT or len(signal) < 4:
        return signal
    try:
        coeffs = pywt.wavedec(signal, wavelet, level=level)
        # 只对细节系数做软阈值，保留近似系数不变
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        if sigma < 1e-10:          # 信号本身就很平滑，无需去噪
            return signal
        thr = sigma * np.sqrt(2 * np.log(max(len(signal), 2)))
        coeffs_new = [coeffs[0]] + [
            pywt.threshold(c, thr, mode='soft') for c in coeffs[1:]
        ]
        result = pywt.waverec(coeffs_new, wavelet)[:len(signal)]
        # 安全检查：去噪后不能全为NaN或全为0
        if np.isnan(result).any() or (np.abs(result).max() < 1e-10):
            return signal          # 退回原始信号
        return result
    except Exception:
        return signal


def load_and_preprocess(fpath):
    """读取CSV → 幅度矩阵 → 小波去噪 → 归一化"""
    frames = []
    with open(fpath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                amps = [float(row[f'amp_{i}']) for i in range(SUBCARRIER_NUM)]
                frames.append(amps)
            except (KeyError, ValueError):
                continue

    if len(frames) < FRAMES_PER_SAMPLE:
        return None

    matrix = np.array(frames[:FRAMES_PER_SAMPLE], dtype=np.float32)
    # shape: (FRAMES_PER_SAMPLE, SUBCARRIER_NUM)

    # 小波去噪（对每个子载波的时间序列，共52条序列）
    if HAS_PYWT:
        for i in range(matrix.shape[1]):
            matrix[:, i] = wavelet_denoise(matrix[:, i])

    # 归一化到 [0, 1]
    mn, mx = matrix.min(), matrix.max()
    if mx - mn > 1e-6:
        matrix = (matrix - mn) / (mx - mn)
    else:
        # 数值范围极小 → 信号无变化（可能是无效帧）
        # 不置零，保留原始值（归一化到0.5）
        matrix = np.full_like(matrix, 0.5)

    return matrix.astype(np.float32)


def main():
    print("=" * 55)
    print("  CSI数据预处理 v2（修正小波去噪）")
    print("=" * 55)

    files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.csv')])
    print(f"[加载] 找到 {len(files)} 个文件\n")

    X_list, y_list = [], []
    counts = {k: 0 for k in GESTURES}
    skipped = 0

    for fname in files:
        parts = fname.split('_')
        try:
            label = int(parts[1])
        except (IndexError, ValueError):
            skipped += 1
            continue
        if label not in GESTURES:
            skipped += 1
            continue

        matrix = load_and_preprocess(os.path.join(DATA_DIR, fname))
        if matrix is None:
            skipped += 1
            continue

        X_list.append(matrix)
        y_list.append(label)
        counts[label] += 1

    X = np.array(X_list)
    y = np.array(y_list)

    # ── 关键验证 ──────────────────────────────────────────
    print(f"[形状] X: {X.shape}，y: {y.shape}")
    print(f"[范围] min={X.min():.4f}，max={X.max():.4f}，mean={X.mean():.4f}")
    print(f"[检查] NaN={np.isnan(X).sum()}，全零样本={int((X.sum(axis=(1,2))==0).sum())}")
    print(f"[分布] { {GESTURES[k]: counts[k] for k in GESTURES} }")

    if X.max() < 1e-6:
        print("\n[错误] 数据仍然全为零！请检查CSV文件内容是否正确")
        # 输出一个CSV的原始内容做诊断
        sample_file = os.path.join(DATA_DIR, files[0])
        print(f"\n诊断：查看第一个文件 {files[0]} 的前3行：")
        with open(sample_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                print(f"  {line.strip()}")
                if i >= 3:
                    break
        return

    assert X.shape[1:] == (FRAMES_PER_SAMPLE, SUBCARRIER_NUM), \
        f"形状错误: {X.shape}"
    # ─────────────────────────────────────────────────────

    # 划分数据集
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp)

    print(f"\n[划分] 训练:{len(X_tr)}  验证:{len(X_val)}  测试:{len(X_te)}")

    # 保存
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    save_path = os.path.join(OUTPUT_DIR, "csi_dataset.npz")
    np.savez(save_path,
             X_train=X_tr,  y_train=y_tr,
             X_val=X_val,   y_val=y_val,
             X_test=X_te,   y_test=y_te)

    # 二次验证
    chk = np.load(save_path)
    print(f"[验证] 重新加载 X_train={chk['X_train'].shape}，"
          f"范围=[{chk['X_train'].min():.3f}, {chk['X_train'].max():.3f}]")
    print(f"[✓] 已保存: {os.path.abspath(save_path)}")

    # 可视化
    fig, axes = plt.subplots(len(GESTURES), 1, figsize=(12, 3*len(GESTURES)))
    label_samples = {k: [] for k in GESTURES}
    for xi, yi in zip(X_tr, y_tr):
        label_samples[int(yi)].append(xi)

    for idx, (label, name) in enumerate(GESTURES.items()):
        ax = axes[idx]
        for i, s in enumerate(label_samples[label][:3]):
            ax.plot(s.mean(axis=1), label=f"样本{i+1}", alpha=0.85, linewidth=1.5)
        ax.set_title(f"[{label}] {name}")
        ax.set_xlabel("帧序号")
        ax.set_ylabel("归一化幅度")
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.suptitle("各手势CSI波形预览（预处理后）", fontsize=13)
    plt.tight_layout()
    viz = os.path.join(OUTPUT_DIR, "data_check_fixed.png")
    plt.savefig(viz, dpi=120, bbox_inches='tight')
    print(f"[图表] 波形图: {viz}")

    print("\n" + "=" * 55)
    print("  完成！下一步：运行 train_csi.py")
    print("=" * 55)


if __name__ == "__main__":
    main()

