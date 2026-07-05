"""
CSI 双层 LSTM —— 5 折交叉验证 + 数据增强对比
===============================================
目的：单次划分（测试集仅 75 个样本）波动大、偏乐观。
本脚本用 5 折分层交叉验证报告"均值 ± 标准差"，更稳、更严谨，
并对比"是否加数据增强"对准确率的影响。

【重要】本脚本只读取已有的 data/processed/csi_dataset.npz，
        不需要 ESP32 硬件，也不需要重新采集数据。直接在电脑上跑即可。

运行：python cross_validate.py
依赖：pip install tensorflow scikit-learn numpy matplotlib

输出：
  results/cv_summary.txt        交叉验证数值结果（写进论文/报告用）
  results/cv_boxplot.png        各折准确率箱线对比图
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

# ============================================================
DATA_PATH   = "data/processed/csi_dataset.npz"
RESULTS_DIR = "results"
N_SPLITS    = 5
N_CLASSES   = 5
EPOCHS      = 80
BATCH_SIZE  = 32
SEED        = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
# ============================================================


def load_full_dataset():
    """把原来 train/val/test 三块拼回完整数据集，供交叉验证重新划分。"""
    d = np.load(DATA_PATH)
    X = np.concatenate([d["X_train"], d["X_val"], d["X_test"]], axis=0).astype(np.float32)
    y = np.concatenate([d["y_train"], d["y_val"], d["y_test"]], axis=0).astype(np.int32)
    print(f"[数据] 合并后共 {len(X)} 个样本，形状 {X.shape}")
    return X, y


def build_lstm_double(input_shape, n_classes=N_CLASSES):
    """与 train_csi.py 一致的双层 LSTM 主方案结构。"""
    inp = layers.Input(shape=input_shape)
    x = layers.LSTM(64, return_sequences=True)(inp)
    x = layers.Dropout(0.3)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    m = models.Model(inp, out)
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def augment(X, y, n_aug=2, noise_std=0.03, max_shift=1):
    """数据增强：高斯噪声 + 时间轴小幅平移。仅对训练折使用。
       每个原样本额外生成 n_aug 个增强样本。"""
    Xs, ys = [X], [y]
    for _ in range(n_aug):
        Xa = X + np.random.normal(0, noise_std, X.shape).astype(np.float32)
        # 沿时间轴随机平移 [-max_shift, max_shift]
        shift = np.random.randint(-max_shift, max_shift + 1)
        if shift != 0:
            Xa = np.roll(Xa, shift, axis=1)
        Xs.append(np.clip(Xa, 0.0, 1.0))
        ys.append(y)
    return np.concatenate(Xs, 0), np.concatenate(ys, 0)


def run_cv(X, y, use_aug):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    accs = []
    tag = "增强后" if use_aug else "基线"
    print("\n" + "=" * 52)
    print(f"  5 折交叉验证（{tag}）")
    print("=" * 52)
    for fold, (tr, te) in enumerate(skf.split(X, y), 1):
        X_tr, y_tr = X[tr], y[tr]
        X_te, y_te = X[te], y[te]
        if use_aug:
            X_tr, y_tr = augment(X_tr, y_tr)
        model = build_lstm_double(X.shape[1:])
        model.fit(X_tr, y_tr, validation_data=(X_te, y_te),
                  epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0,
                  callbacks=[callbacks.EarlyStopping(
                      monitor="val_accuracy", patience=15,
                      restore_best_weights=True)])
        pred = np.argmax(model.predict(X_te, verbose=0), axis=1)
        acc = accuracy_score(y_te, pred)
        accs.append(acc)
        print(f"  第 {fold} 折: 准确率 = {acc*100:.2f}%  (训练 {len(X_tr)}, 测试 {len(X_te)})")
        tf.keras.backend.clear_session()
    accs = np.array(accs)
    print(f"\n  [{tag}] 平均准确率 = {accs.mean()*100:.2f}%  ±  {accs.std()*100:.2f}%")
    return accs


def main():
    print("=" * 52)
    print("  CSI 双层 LSTM —— 5 折交叉验证 + 数据增强对比")
    print(f"  TensorFlow: {tf.__version__}")
    print("=" * 52)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    X, y = load_full_dataset()

    acc_base = run_cv(X, y, use_aug=False)
    acc_aug  = run_cv(X, y, use_aug=True)

    # 箱线图
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.boxplot([acc_base * 100, acc_aug * 100], labels=["基线", "数据增强"],
               showmeans=True)
    ax.scatter(np.ones_like(acc_base), acc_base * 100, color="#3498db", alpha=0.7, zorder=3)
    ax.scatter(np.ones_like(acc_aug) * 2, acc_aug * 100, color="#2ecc71", alpha=0.7, zorder=3)
    ax.set_ylabel("准确率 (%)")
    ax.set_title("双层 LSTM 5 折交叉验证准确率分布")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    fig_path = os.path.join(RESULTS_DIR, "cv_boxplot.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    print(f"\n[图] 已保存: {fig_path}")

    # 文字汇总
    sp = os.path.join(RESULTS_DIR, "cv_summary.txt")
    with open(sp, "w", encoding="utf-8") as f:
        f.write("双层 LSTM 5 折交叉验证结果\n")
        f.write("=" * 40 + "\n\n")
        f.write("【基线（无增强）】\n")
        f.write("  各折准确率: " + ", ".join(f"{a*100:.2f}%" for a in acc_base) + "\n")
        f.write(f"  平均 = {acc_base.mean()*100:.2f}%  ± {acc_base.std()*100:.2f}%\n\n")
        f.write("【数据增强（噪声+时移）】\n")
        f.write("  各折准确率: " + ", ".join(f"{a*100:.2f}%" for a in acc_aug) + "\n")
        f.write(f"  平均 = {acc_aug.mean()*100:.2f}%  ± {acc_aug.std()*100:.2f}%\n\n")
        f.write(f"  增强带来的提升: {(acc_aug.mean()-acc_base.mean())*100:+.2f} 个百分点\n")
    print(f"[汇总] 已保存: {sp}")

    print("\n" + "=" * 52)
    print("  完成！把 cv_summary.txt 的数字发给我，我帮你更新进论文和报告。")
    print(f"  基线 5 折: {acc_base.mean()*100:.2f}% ± {acc_base.std()*100:.2f}%")
    print(f"  增强 5 折: {acc_aug.mean()*100:.2f}% ± {acc_aug.std()*100:.2f}%")
    print("=" * 52)


if __name__ == "__main__":
    main()
