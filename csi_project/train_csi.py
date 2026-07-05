"""
CSI手势识别 - 模型训练脚本
============================
包含论文所需的四组对比实验：
  Exp-A: MLP（全连接神经网络）← 基线
  Exp-B: 单层LSTM
  Exp-C: 双层LSTM（主方案）
  Exp-D: CNN + LSTM

运行：python train_csi.py
输出：
  models/         ← 四个模型文件(.keras)
  results/        ← 训练曲线、准确率对比、混淆矩阵图
  results/summary.txt ← 数值结果汇总（写论文用）

依赖：pip install tensorflow scikit-learn matplotlib
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')   # 非GUI后端，避免线程警告
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import confusion_matrix, classification_report
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 配置
# ============================================================
DATA_PATH   = "data/processed/csi_dataset.npz"
MODELS_DIR  = "models"
RESULTS_DIR = "results"
GESTURES    = {0:"静止", 1:"左挥", 2:"右挥", 3:"上推", 4:"画圈"}
N_CLASSES   = 5
FRAMES      = 10
SUBCARRIERS = 52
EPOCHS      = 80
BATCH_SIZE  = 32
# ============================================================


def load_data():
    data    = np.load(DATA_PATH)
    X_train = data['X_train'].astype(np.float32)
    y_train = data['y_train'].astype(np.int32)
    X_val   = data['X_val'].astype(np.float32)
    y_val   = data['y_val'].astype(np.int32)
    X_test  = data['X_test'].astype(np.float32)
    y_test  = data['y_test'].astype(np.int32)
    print(f"[数据] 训练:{len(X_train)} 验证:{len(X_val)} 测试:{len(X_test)}")
    print(f"[形状] X_train={X_train.shape}  (样本数, 帧数, 子载波数)")
    return X_train, y_train, X_val, y_val, X_test, y_test


# ============================================================
# 四种模型定义
# ============================================================

def build_mlp(input_shape, n_classes):
    """Exp-A: MLP基线（展平后全连接）"""
    inp = layers.Input(shape=input_shape)
    x   = layers.Flatten()(inp)
    x   = layers.Dense(256, activation='relu')(x)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(128, activation='relu')(x)
    x   = layers.Dropout(0.2)(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    return models.Model(inp, out, name='MLP')


def build_lstm_single(input_shape, n_classes):
    """Exp-B: 单层LSTM"""
    inp = layers.Input(shape=input_shape)
    x   = layers.LSTM(64)(inp)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    return models.Model(inp, out, name='LSTM_Single')


def build_lstm_double(input_shape, n_classes):
    """Exp-C: 双层LSTM（主方案）"""
    inp = layers.Input(shape=input_shape)
    x   = layers.LSTM(64, return_sequences=True)(inp)
    x   = layers.Dropout(0.3)(x)
    x   = layers.LSTM(32)(x)
    x   = layers.Dense(64, activation='relu')(x)
    x   = layers.Dropout(0.2)(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    return models.Model(inp, out, name='LSTM_Double')


def build_cnn_lstm(input_shape, n_classes):
    """Exp-D: CNN + LSTM（先提取局部特征，再建模时序）"""
    inp = layers.Input(shape=input_shape)
    # CNN部分：在时间维度上做1D卷积，提取局部特征
    x   = layers.Conv1D(64, kernel_size=3, activation='relu', padding='same')(inp)
    x   = layers.Conv1D(32, kernel_size=3, activation='relu', padding='same')(x)
    x   = layers.Dropout(0.2)(x)
    # LSTM部分：对卷积特征建模时序依赖
    x   = layers.LSTM(32)(x)
    x   = layers.Dense(64, activation='relu')(x)
    x   = layers.Dropout(0.2)(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    return models.Model(inp, out, name='CNN_LSTM')


# ============================================================
# 训练单个模型
# ============================================================

def train_model(model, X_train, y_train, X_val, y_val, model_name):
    print(f"\n{'='*50}")
    print(f"  训练: {model_name}")
    print(f"{'='*50}")
    model.summary(line_length=60)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, f"{model_name}.keras")

    cbs = [
        callbacks.EarlyStopping(
            monitor='val_accuracy', patience=15,
            restore_best_weights=True, verbose=1),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5,
            patience=7, min_lr=1e-5, verbose=1),
        callbacks.ModelCheckpoint(
            model_path, monitor='val_accuracy',
            save_best_only=True, verbose=0),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=cbs,
        verbose=1
    )

    print(f"[完成] {model_name} 已保存: {model_path}")
    return history, model


# ============================================================
# 评估 + 可视化
# ============================================================

def evaluate_model(model, X_test, y_test, model_name):
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred    = np.argmax(model.predict(X_test, verbose=0), axis=1)
    report    = classification_report(
        y_test, y_pred,
        target_names=list(GESTURES.values()),
        output_dict=True
    )
    print(f"  {model_name}: 测试准确率={acc*100:.2f}%  Loss={loss:.4f}")
    return acc, loss, y_pred, report


def plot_training_curves(histories, model_names):
    """图4：四种模型训练Loss曲线对比"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']

    for hist, name, color in zip(histories, model_names, colors):
        axes[0].plot(hist.history['loss'],     label=f'{name} 训练', color=color, linewidth=1.5)
        axes[0].plot(hist.history['val_loss'], label=f'{name} 验证', color=color,
                     linewidth=1.5, linestyle='--', alpha=0.7)
        axes[1].plot(hist.history['accuracy'],     label=f'{name} 训练', color=color, linewidth=1.5)
        axes[1].plot(hist.history['val_accuracy'], label=f'{name} 验证', color=color,
                     linewidth=1.5, linestyle='--', alpha=0.7)

    axes[0].set_title('训练Loss曲线对比')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend(fontsize=7, ncol=2)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title('验证准确率曲线对比')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend(fontsize=7, ncol=2)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle('图4：四种模型训练过程对比', fontsize=13)
    plt.tight_layout()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    plt.savefig(f'{RESULTS_DIR}/fig4_training_curves.png', dpi=150, bbox_inches='tight')
    print(f"[图4] 已保存: {RESULTS_DIR}/fig4_training_curves.png")
    plt.close()


def plot_accuracy_bar(model_names, accuracies):
    """图5：四种模型测试准确率柱状图"""
    colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12']
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(model_names, [a*100 for a in accuracies],
                  color=colors, width=0.5, edgecolor='white', linewidth=1.2)

    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.5,
                f'{acc*100:.1f}%',
                ha='center', va='bottom', fontsize=12, fontweight='bold')

    ax.set_ylim(0, 110)
    ax.set_ylabel('测试准确率 (%)', fontsize=12)
    ax.set_title('图5：四种模型测试准确率对比', fontsize=13)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/fig5_accuracy_bar.png', dpi=150, bbox_inches='tight')
    print(f"[图5] 已保存: {RESULTS_DIR}/fig5_accuracy_bar.png")
    plt.close()


def plot_confusion_matrix(y_test, y_pred, model_name, fig_num):
    """图6：混淆矩阵热力图（主方案双层LSTM）"""
    cm = confusion_matrix(y_test, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)  # 归一化

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1)
    plt.colorbar(im, ax=ax)

    labels = list(GESTURES.values())
    ax.set_xticks(range(N_CLASSES))
    ax.set_yticks(range(N_CLASSES))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel('预测标签', fontsize=12)
    ax.set_ylabel('真实标签', fontsize=12)
    ax.set_title(f'图{fig_num}：{model_name} 混淆矩阵', fontsize=13)

    for i in range(N_CLASSES):
        for j in range(N_CLASSES):
            color = 'white' if cm_norm[i, j] > 0.5 else 'black'
            ax.text(j, i, f'{cm[i,j]}\n({cm_norm[i,j]*100:.0f}%)',
                    ha='center', va='center', fontsize=10, color=color)

    plt.tight_layout()
    fname = f'{RESULTS_DIR}/fig{fig_num}_confusion_{model_name}.png'
    plt.savefig(fname, dpi=150, bbox_inches='tight')
    print(f"[图{fig_num}] 已保存: {fname}")
    plt.close()
    return cm


def save_summary(model_names, accuracies, losses, reports):
    """保存文字结果汇总，写论文时直接参考"""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = f'{RESULTS_DIR}/summary.txt'
    with open(path, 'w', encoding='utf-8') as f:
        f.write("CSI手势识别实验结果汇总\n")
        f.write("=" * 50 + "\n\n")

        f.write("一、各模型整体准确率\n")
        f.write("-" * 30 + "\n")
        for name, acc, loss in zip(model_names, accuracies, losses):
            f.write(f"{name:15s}: 准确率={acc*100:.2f}%  Loss={loss:.4f}\n")

        f.write("\n\n二、各手势识别准确率（双层LSTM主方案）\n")
        f.write("-" * 30 + "\n")
        lstm_report = reports[model_names.index('LSTM_Double')]
        for name in GESTURES.values():
            r = lstm_report.get(name, {})
            f.write(f"{name}: 精确率={r.get('precision',0)*100:.1f}%  "
                    f"召回率={r.get('recall',0)*100:.1f}%  "
                    f"F1={r.get('f1-score',0)*100:.1f}%\n")

        f.write("\n\n三、论文表述参考\n")
        f.write("-" * 30 + "\n")
        best_acc  = max(accuracies)
        best_name = model_names[accuracies.index(best_acc)]
        mlp_acc   = accuracies[0]
        lstm2_acc = accuracies[2]
        f.write(f"基线MLP准确率: {mlp_acc*100:.1f}%\n")
        f.write(f"双层LSTM主方案准确率: {lstm2_acc*100:.1f}%\n")
        f.write(f"最优模型: {best_name}，准确率: {best_acc*100:.1f}%\n")
        f.write(f"相对MLP提升: {(lstm2_acc-mlp_acc)*100:.1f}个百分点\n")

    print(f"\n[汇总] 结果已保存: {path}")


# ============================================================
# 主流程
# ============================================================

def main():
    print("=" * 55)
    print("  CSI手势识别模型训练（四组对比实验）")
    print(f"  TensorFlow版本: {tf.__version__}")
    print("=" * 55)

    # 加载数据
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()
    input_shape = (FRAMES, SUBCARRIERS)

    # 定义四种模型
    model_configs = [
        ('MLP',         build_mlp(input_shape, N_CLASSES)),
        ('LSTM_Single', build_lstm_single(input_shape, N_CLASSES)),
        ('LSTM_Double', build_lstm_double(input_shape, N_CLASSES)),
        ('CNN_LSTM',    build_cnn_lstm(input_shape, N_CLASSES)),
    ]

    # 逐个训练
    histories    = []
    model_names  = []
    trained_models = []

    for name, model in model_configs:
        history, trained = train_model(
            model, X_train, y_train, X_val, y_val, name)
        histories.append(history)
        model_names.append(name)
        trained_models.append(trained)

    # 评估所有模型
    print("\n" + "=" * 55)
    print("  测试集评估结果")
    print("=" * 55)

    accuracies, losses, preds, reports = [], [], [], []
    for model, name in zip(trained_models, model_names):
        acc, loss, y_pred, report = evaluate_model(model, X_test, y_test, name)
        accuracies.append(acc)
        losses.append(loss)
        preds.append(y_pred)
        reports.append(report)

    # 生成所有图表
    print("\n[生成图表]")
    plot_training_curves(histories, model_names)
    plot_accuracy_bar(model_names, accuracies)

    # 主方案（双层LSTM）的混淆矩阵
    lstm_idx = model_names.index('LSTM_Double')
    plot_confusion_matrix(y_test, preds[lstm_idx], 'LSTM_Double', fig_num=6)

    # MLP基线的混淆矩阵（对比用）
    plot_confusion_matrix(y_test, preds[0], 'MLP', fig_num='6b')

    # 保存文字汇总
    save_summary(model_names, accuracies, losses, reports)

    # 最终汇总打印
    print("\n" + "=" * 55)
    print("  训练完成！所有结果已保存到 results/ 目录")
    print("=" * 55)
    print("\n论文图表对应：")
    print("  fig4_training_curves.png  → 论文图4（Loss和准确率曲线）")
    print("  fig5_accuracy_bar.png     → 论文图5（准确率柱状图）")
    print("  fig6_confusion_LSTM_Double.png → 论文图6（主方案混淆矩阵）")
    print("  summary.txt               → 论文数值结果参考")
    print("\n最终各模型准确率：")
    for name, acc in zip(model_names, accuracies):
        marker = " ← 主方案" if name == 'LSTM_Double' else ""
        print(f"  {name:15s}: {acc*100:.2f}%{marker}")

    best_acc = max(accuracies)
    best_name = model_names[accuracies.index(best_acc)]
    print(f"\n最优模型: {best_name}  准确率: {best_acc*100:.2f}%")
    print("\n下一步：运行 fusion_eval.py 进行双模态融合实验")


if __name__ == "__main__":
    main()
