# -*- coding: utf-8 -*-
"""
gen_radar.py — 加载四个已训练模型，输出逐手势 F1，直接生成 fig_radar.png
运行：python gen_radar.py
不需要重新训练，几秒即可完成。
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "PingFang SC"]
matplotlib.rcParams["axes.unicode_minus"] = False

# ---- 路径配置（相对脚本所在目录）----
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_PATH   = os.path.join(SCRIPT_DIR, "csi_dataset.npz")
MODELS_DIR  = os.path.join(SCRIPT_DIR, "models")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")

GESTURES = ["静止", "左挥", "右挥", "上推", "画圈"]
MODEL_FILES = {
    "MLP":            "MLP.keras",
    "单层LSTM":        "LSTM_Single.keras",
    "双层LSTM(主方案)": "LSTM_Double.keras",
    "CNN+LSTM":       "CNN_LSTM.keras",
}
HIGHLIGHT = "双层LSTM(主方案)"
COLORS = {
    "MLP":            "#C0504D",
    "单层LSTM":        "#4472C4",
    "双层LSTM(主方案)": "#2E8B57",
    "CNN+LSTM":       "#ED9B40",
}

# ============================================================
# 1. 加载测试集
# ============================================================
def load_test():
    # 优先用 csi_dataset.npz（与 train_csi.py 同级目录）
    candidates = [
        os.path.join(SCRIPT_DIR, "data", "processed", "csi_dataset.npz"),
        DATA_PATH,
    ]
    for p in candidates:
        if os.path.exists(p):
            d = np.load(p)
            X_test = d["X_test"].astype(np.float32)
            y_test = d["y_test"].astype(np.int32)
            print(f"[数据] 已加载 {p}  测试集样本数={len(X_test)}")
            return X_test, y_test
    print("[错误] 找不到 csi_dataset.npz，请检查路径。")
    sys.exit(1)

# ============================================================
# 2. 从混淆矩阵精确计算 F1（与 sklearn 等价，避免导入 TF 之后再导入 sklearn）
# ============================================================
def f1_from_cm(cm):
    """输入 numpy confusion matrix (n×n)，返回每类 F1（百分数）列表。"""
    f1_list = []
    for i in range(len(cm)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        f1_list.append(round(f1 * 100, 1))
    return f1_list

# ============================================================
# 3. 主评估流程
# ============================================================
def evaluate_all(X_test, y_test):
    try:
        import tensorflow as tf
        tf.get_logger().setLevel("ERROR")
    except ImportError:
        print("[错误] 未找到 TensorFlow，请先安装：pip install tensorflow")
        sys.exit(1)

    f1_data = {}
    print("\n" + "=" * 55)
    print("  各模型逐手势 F1 评估")
    print("=" * 55)

    for display_name, fname in MODEL_FILES.items():
        mpath = os.path.join(MODELS_DIR, fname)
        if not os.path.exists(mpath):
            print(f"[警告] 找不到模型文件: {mpath}，跳过。")
            continue

        model = tf.keras.models.load_model(mpath, compile=False)
        y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

        # 混淆矩阵 → F1
        n = len(GESTURES)
        cm = np.zeros((n, n), dtype=int)
        for t, p in zip(y_test, y_pred):
            cm[t, p] += 1
        f1_list = f1_from_cm(cm)

        f1_data[display_name] = f1_list
        print(f"\n  {display_name}")
        for g, f in zip(GESTURES, f1_list):
            print(f"    {g}: F1={f:.1f}%")

    return f1_data

# ============================================================
# 4. 绘制雷达图
# ============================================================
def plot_radar(f1_data):
    n = len(GESTURES)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.2, 6.2), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f"{g} F1" for g in GESTURES], fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=9, color="#666666")
    ax.set_rlabel_position(180 / n)
    ax.grid(color="#cccccc", linewidth=0.8)
    ax.spines["polar"].set_color("#cccccc")

    for model, vals in f1_data.items():
        data = vals + vals[:1]
        is_main = (model == HIGHLIGHT)
        ax.plot(angles, data,
                color=COLORS.get(model, "#888888"),
                linewidth=2.8 if is_main else 1.6,
                linestyle="-", marker="o",
                markersize=4 if is_main else 3,
                label=model, zorder=3 if is_main else 2)
        if is_main:
            ax.fill(angles, data, color=COLORS[model], alpha=0.18, zorder=1)

    ax.legend(loc="upper right", bbox_to_anchor=(1.18, 1.12),
              fontsize=10, frameon=False)
    plt.tight_layout()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_path = os.path.join(RESULTS_DIR, "fig_radar.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"\n[完成] 已生成 {out_path}")
    return out_path

# ============================================================
# 5. 把 F1 数据追加写入 summary.txt
# ============================================================
def append_to_summary(f1_data):
    path = os.path.join(RESULTS_DIR, "summary.txt")
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n\n五、各模型逐手势 F1（雷达图数据来源）\n")
        f.write("-" * 30 + "\n")
        for model, vals in f1_data.items():
            f.write(f"{model}:\n")
            for g, v in zip(GESTURES, vals):
                f.write(f"  {g}: {v:.1f}%\n")
    print(f"[汇总] F1 数据已追加写入 {path}")


# ============================================================
def main():
    X_test, y_test = load_test()
    f1_data = evaluate_all(X_test, y_test)

    if not f1_data:
        print("[错误] 没有成功加载任何模型，退出。")
        sys.exit(1)

    plot_radar(f1_data)
    append_to_summary(f1_data)

    print("\n用 fig_radar.png 替换论文 figures/fig_radar.png 及报告图14即可。")

if __name__ == "__main__":
    main()
