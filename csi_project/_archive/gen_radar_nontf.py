# -*- coding: utf-8 -*-
"""
gen_radar_nontf.py — 纯 numpy 前向推断，无需 TensorFlow
从 .keras 文件提取权重 -> 推断 -> 计算逐手势F1 -> 生成 fig_radar.png
"""
import os, sys, io, zipfile, json
import numpy as np
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "PingFang SC"]
matplotlib.rcParams["axes.unicode_minus"] = False

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
DATA_NPZ    = os.path.join(SCRIPT_DIR, "data", "processed", "csi_dataset.npz")
MODELS_DIR  = os.path.join(SCRIPT_DIR, "models")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
GESTURES    = ["静止", "左挥", "右挥", "上推", "画圈"]
HIGHLIGHT   = "双层LSTM(主方案)"
COLORS = {
    "MLP":            "#C0504D",
    "单层LSTM":        "#4472C4",
    "双层LSTM(主方案)": "#2E8B57",
    "CNN+LSTM":       "#ED9B40",
}

# ==============================================================
# numpy 激活函数
# ==============================================================
def relu(x):      return np.maximum(0, x)
def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)
def sigmoid(x):   return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

# ==============================================================
# 从 .keras zip 中加载权重 dict
# ==============================================================
def load_weights(keras_path):
    """返回 {layer_path: {var_name: np.array}} 的嵌套字典
    HDF5 路径格式：layers/<layer>/<sub>/vars/<idx>
    键名为去掉顶层 'layers/' 后、去掉末尾 'vars/<n>' 的部分，例如:
      layers/dense/vars/0        -> key="dense",      subkey="vars/0"
      layers/lstm/cell/vars/0    -> key="lstm/cell",  subkey="vars/0"
    """
    with zipfile.ZipFile(keras_path) as zf:
        weights_bytes = zf.read("model.weights.h5")
    buf = io.BytesIO(weights_bytes)
    weights = {}

    def _visit(name, obj):
        if not isinstance(obj, h5py.Dataset) or not obj.shape:
            return
        parts = name.split("/")
        # 去掉顶层 'layers' 和末尾两层 'vars/<idx>'
        # layers / <layer...> / vars / <idx>
        if parts[0] == "layers" and len(parts) >= 4 and parts[-2] == "vars":
            layer_parts = parts[1:-2]          # 层名部分（可能多段，如 lstm/cell）
            var_idx     = parts[-1]             # 变量序号 0,1,2...
            layer_key   = "/".join(layer_parts)
            weights.setdefault(layer_key, {})[f"vars/{var_idx}"] = obj[:]

    with h5py.File(buf, "r") as f:
        f.visititems(_visit)
    return weights

# ==============================================================
# 纯 numpy 前向推断 —— MLP
# ==============================================================
def forward_mlp(X, weights):
    """X: (N, 10, 52) -> (N, 5)"""
    x = X.reshape(X.shape[0], -1)                         # Flatten
    # Dense 256
    W1 = _get_kernel(weights, ["dense",   "0"])
    b1 = _get_bias(  weights, ["dense",   "0"])
    x  = relu(x @ W1 + b1)
    # Dense 128
    W2 = _get_kernel(weights, ["dense_1", "1"])
    b2 = _get_bias(  weights, ["dense_1", "1"])
    x  = relu(x @ W2 + b2)
    # Dense 5
    W3 = _get_kernel(weights, ["dense_2", "2"])
    b3 = _get_bias(  weights, ["dense_2", "2"])
    x  = softmax(x @ W3 + b3)
    return x

# ==============================================================
# numpy LSTM cell（Keras gate 顺序：i, f, c, o）
# ==============================================================
def lstm_cell(xt, h_prev, c_prev, kernel, recurrent_kernel, bias):
    """单步 LSTM cell，返回 (h, c)"""
    z  = xt @ kernel + h_prev @ recurrent_kernel + bias
    units = z.shape[-1] // 4
    zi, zf, zc, zo = z[..., :units], z[..., units:2*units], \
                     z[..., 2*units:3*units], z[..., 3*units:]
    i = sigmoid(zi);  f = sigmoid(zf)
    c = f * c_prev + i * np.tanh(zc)
    o = sigmoid(zo)
    h = o * np.tanh(c)
    return h, c

def run_lstm(X, kernel, recurrent_kernel, bias, return_sequences=False):
    """X: (N, T, feat) -> (N, T, units) if return_sequences else (N, units)"""
    N, T, _ = X.shape
    units = kernel.shape[-1] // 4
    h = np.zeros((N, units), dtype=np.float32)
    c = np.zeros((N, units), dtype=np.float32)
    outs = []
    for t in range(T):
        h, c = lstm_cell(X[:, t, :], h, c, kernel, recurrent_kernel, bias)
        outs.append(h)
    if return_sequences:
        return np.stack(outs, axis=1)   # (N, T, units)
    return h                             # (N, units)

# ==============================================================
# 辅助：从权重字典里安全取 kernel/bias
# ==============================================================
def _get_kernel(weights, candidates):
    for k in candidates:
        if k in weights and "vars/0" in weights[k]:
            return weights[k]["vars/0"].T if weights[k]["vars/0"].ndim == 2 else weights[k]["vars/0"]
    # fallback: 搜索包含 candidate 的 key
    for k in candidates:
        for wk in weights:
            if k in wk:
                d = weights[wk]
                for vk in sorted(d.keys()):
                    if d[vk].ndim == 2:
                        return d[vk].T  # keras 存的是 (in, out)，需转置
    raise KeyError(f"kernel not found for {candidates}, available: {list(weights.keys())}")

def _get_bias(weights, candidates):
    for k in candidates:
        if k in weights and "vars/1" in weights[k]:
            return weights[k]["vars/1"]
    for k in candidates:
        for wk in weights:
            if k in wk:
                d = weights[wk]
                for vk in sorted(d.keys()):
                    if d[vk].ndim == 1:
                        return d[vk]
    raise KeyError(f"bias not found for {candidates}")

# ==============================================================
# 调试：打印权重字典结构
# ==============================================================
def print_weight_structure(weights, max_keys=40):
    count = 0
    for layer, vars_dict in weights.items():
        for var, arr in vars_dict.items():
            print(f"  {layer} / {var}  shape={arr.shape}")
            count += 1
            if count >= max_keys:
                print("  ... (truncated)")
                return

# ==============================================================
# 通用前向推断（自动适配权重键名）
# ==============================================================
def forward_generic(model_name, X, weights):
    """根据模型名选择推断路径"""
    if model_name == "MLP":
        return _infer_mlp(X, weights)
    elif model_name == "单层LSTM":
        return _infer_lstm_single(X, weights)
    elif model_name == "双层LSTM(主方案)":
        return _infer_lstm_double(X, weights)
    elif model_name == "CNN+LSTM":
        return _infer_cnn_lstm(X, weights)
    else:
        raise ValueError(f"未知模型: {model_name}")

def _find_layers(weights, name_hints):
    """按名字片段顺序找到匹配的 layer key 列表"""
    result = []
    for hint in name_hints:
        matched = [k for k in weights if hint.lower() in k.lower()]
        if matched:
            result.append(sorted(matched)[0])
    return result

def _dense_forward(x, w):
    """w: dict，键是 'vars/0'(kernel shape=(in,out)) 和 'vars/1'(bias shape=(out,))"""
    kernel = w["vars/0"]   # shape (in, out)
    bias   = w["vars/1"]   # shape (out,)
    return x @ kernel + bias

def _infer_mlp(X, weights):
    x = X.reshape(X.shape[0], -1).astype(np.float32)
    layers = _find_layers(weights, ["dense", "dense_1", "dense_2"])
    if len(layers) < 3:
        # 尝试按数字排序取前3个含 dense 的
        layers = sorted([k for k in weights if "dense" in k.lower()])[:3]
    x = relu(_dense_forward(x, weights[layers[0]]))
    x = relu(_dense_forward(x, weights[layers[1]]))
    x = softmax(_dense_forward(x, weights[layers[2]]))
    return x

def _infer_lstm_single(X, weights):
    x = X.astype(np.float32)
    # LSTM: layers/lstm/cell/vars/0(kernel 52->256), /1(recurrent 64->256), /2(bias 256)
    lw = weights["lstm/cell"]  # {"vars/0":..., "vars/1":..., "vars/2":...}
    h = run_lstm(x, lw["vars/0"], lw["vars/1"], lw["vars/2"], return_sequences=False)
    # Dense 64
    h = relu(_dense_forward(h, weights["dense"]))
    # Dense 5
    h = softmax(_dense_forward(h, weights["dense_1"]))
    return h

def _infer_lstm_double(X, weights):
    x = X.astype(np.float32)
    # 第一层 LSTM（return_sequences=True）
    lw1 = weights["lstm/cell"]
    h = run_lstm(x, lw1["vars/0"], lw1["vars/1"], lw1["vars/2"], return_sequences=True)
    # 第二层 LSTM
    lw2 = weights["lstm_1/cell"]
    h = run_lstm(h, lw2["vars/0"], lw2["vars/1"], lw2["vars/2"], return_sequences=False)
    # Dense 64
    h = relu(_dense_forward(h, weights["dense"]))
    # Dense 5
    h = softmax(_dense_forward(h, weights["dense_1"]))
    return h

def _conv1d_forward(x, kernel, bias):
    """x: (N,T,C_in), kernel:(k,C_in,C_out), bias:(C_out,), padding=same"""
    N, T, C_in = x.shape
    k, _, C_out = kernel.shape
    pad = k // 2
    xp = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    out = np.zeros((N, T, C_out), dtype=np.float32)
    for i in range(T):
        out[:, i, :] = xp[:, i:i+k, :].reshape(N, -1) @ kernel.reshape(-1, C_out) + bias
    return out

def _infer_cnn_lstm(X, weights):
    x = X.astype(np.float32)
    # Conv1D 1: kernel shape=(3,52,64)
    k1 = weights["conv1d"]["vars/0"]    # (3, 52, 64)
    b1 = weights["conv1d"]["vars/1"]    # (64,)
    x = relu(_conv1d_forward(x, k1, b1))
    # Conv1D 2: kernel shape=(3,64,32)
    k2 = weights["conv1d_1"]["vars/0"]  # (3, 64, 32)
    b2 = weights["conv1d_1"]["vars/1"]  # (32,)
    x = relu(_conv1d_forward(x, k2, b2))
    # LSTM
    lw = weights["lstm/cell"]
    h = run_lstm(x, lw["vars/0"], lw["vars/1"], lw["vars/2"], return_sequences=False)
    # Dense 64
    h = relu(_dense_forward(h, weights["dense"]))
    # Dense 5
    h = softmax(_dense_forward(h, weights["dense_1"]))
    return h

# ==============================================================
# F1 计算
# ==============================================================
def f1_from_cm(cm):
    f1_list = []
    for i in range(len(cm)):
        tp = cm[i, i];  fp = cm[:, i].sum() - tp;  fn = cm[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2*prec*rec/(prec+rec) if (prec+rec) > 0 else 0.0
        f1_list.append(round(f1 * 100, 1))
    return f1_list

# ==============================================================
# 雷达图
# ==============================================================
def plot_radar(f1_data, out_path):
    n = len(GESTURES)
    angles = np.linspace(0, 2*np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    fig, ax = plt.subplots(figsize=(6.2, 6.2), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi/2);  ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f"{g} F1" for g in GESTURES], fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20","40","60","80","100"], fontsize=9, color="#666666")
    ax.set_rlabel_position(180/n)
    ax.grid(color="#cccccc", linewidth=0.8)
    ax.spines["polar"].set_color("#cccccc")
    for model, vals in f1_data.items():
        data = vals + vals[:1]
        is_main = (model == HIGHLIGHT)
        ax.plot(angles, data, color=COLORS.get(model, "#888888"),
                linewidth=2.8 if is_main else 1.6,
                linestyle="-", marker="o",
                markersize=4 if is_main else 3,
                label=model, zorder=3 if is_main else 2)
        if is_main:
            ax.fill(angles, data, color=COLORS[model], alpha=0.18, zorder=1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.18, 1.12), fontsize=10, frameon=False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    print(f"[完成] 已生成 {out_path}")

# ==============================================================
# main
# ==============================================================
MODEL_FILES = [
    ("MLP",            "MLP.keras"),
    ("单层LSTM",        "LSTM_Single.keras"),
    ("双层LSTM(主方案)","LSTM_Double.keras"),
    ("CNN+LSTM",       "CNN_LSTM.keras"),
]

def main():
    # 加载测试数据
    d = np.load(DATA_NPZ)
    X_test = d["X_test"].astype(np.float32)
    y_test = d["y_test"].astype(np.int32)
    print(f"[数据] 测试集: {X_test.shape}")

    f1_data = {}
    print("\n" + "="*55)
    for display_name, fname in MODEL_FILES:
        mpath = os.path.join(MODELS_DIR, fname)
        print(f"\n  [{display_name}]")
        weights = load_weights(mpath)
        print("  权重层:", list(weights.keys()))

        probs = forward_generic(display_name, X_test, weights)
        y_pred = np.argmax(probs, axis=1)
        acc = (y_pred == y_test).mean() * 100
        print(f"  准确率(numpy推断): {acc:.2f}%  (参考 summary.txt 值核对)")

        cm = np.zeros((5, 5), dtype=int)
        for t, p in zip(y_test, y_pred):
            cm[t, p] += 1
        f1_list = f1_from_cm(cm)
        f1_data[display_name] = f1_list
        for g, f in zip(GESTURES, f1_list):
            print(f"    {g}: F1={f:.1f}%")

    print("\n" + "="*55)
    # 生成雷达图
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_png = os.path.join(RESULTS_DIR, "fig_radar.png")
    plot_radar(f1_data, out_png)

    # 追加到 summary.txt
    spath = os.path.join(RESULTS_DIR, "summary.txt")
    with open(spath, "a", encoding="utf-8") as sf:
        sf.write("\n\n五、各模型逐手势 F1（雷达图数据来源，纯numpy推断）\n")
        sf.write("-"*30 + "\n")
        for model, vals in f1_data.items():
            sf.write(f"{model}:\n")
            for g, v in zip(GESTURES, vals):
                sf.write(f"  {g}: {v:.1f}%\n")
    print(f"[汇总] F1 已追加到 {spath}")
    print("\n用 results/fig_radar.png 替换论文 figures/fig_radar.png 及报告图14即可。")

if __name__ == "__main__":
    main()
