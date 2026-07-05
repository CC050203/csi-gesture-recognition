# -*- coding: utf-8 -*-
"""
四种模型各手势 F1 值雷达图 —— 干净版（无任何绘图说明文字残留）

用法：
  1. 把下方 F1_DATA 中的 None 替换为你 summary.txt / classification_report
     里各模型每类手势的真实 F1 值（单位：百分数，如 72.7 表示 72.7%）。
     其中“双层LSTM(主方案)”一行已按论文表 4-2 / 报告表 6 预填，可直接核对。
  2. 运行：python fig_radar.py
  3. 生成 fig_radar.png（300 dpi），替换论文 figures/fig_radar.png 与报告中的图 14。

注意：脚本会检查是否还有未填的 None，未填会直接报错，避免误用占位数据出图。
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- 中文字体（Windows 用 SimHei；如在 Mac/Linux 可改成已装的中文字体）----
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "PingFang SC", "WenQuanYi Zen Hei"]
matplotlib.rcParams["axes.unicode_minus"] = False

GESTURES = ["静止", "左挥", "右挥", "上推", "画圈"]

# 每个模型在 5 类手势上的 F1（百分数）。请把 None 改成你的真实值。
F1_DATA = {
    "MLP":             [None, None, None, None, None],
    "单层LSTM":         [None, None, None, None, None],
    "双层LSTM(主方案)":  [50.0, 72.7, 73.3, 66.7, 60.0],   # 已按你的表预填
    "CNN+LSTM":         [None, None, None, None, None],
}

HIGHLIGHT = "双层LSTM(主方案)"          # 用更粗线+浅填充突出主方案（替代原图例里那句泄露文字）
COLORS = {                              # 固定配色，避免每次运行颜色乱跳
    "MLP": "#C0504D",
    "单层LSTM": "#4472C4",
    "双层LSTM(主方案)": "#2E8B57",
    "CNN+LSTM": "#ED9B40",
}


def check_data():
    missing = [m for m, v in F1_DATA.items() if any(x is None for x in v)]
    if missing:
        print("请先在 F1_DATA 中填入以下模型的真实 F1 值后再运行：")
        for m in missing:
            print("   -", m)
        sys.exit(1)


def main():
    check_data()
    n = len(GESTURES)
    # 角度（首尾闭合）
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.2, 6.2), subplot_kw=dict(polar=True))
    ax.set_theta_offset(np.pi / 2)      # 第一个轴朝正上方
    ax.set_theta_direction(-1)          # 顺时针

    # 轴标签与刻度
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels([f"{g} F1" for g in GESTURES], fontsize=12)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=9, color="#666666")
    ax.set_rlabel_position(180 / n)
    ax.grid(color="#cccccc", linewidth=0.8)
    ax.spines["polar"].set_color("#cccccc")

    for model, vals in F1_DATA.items():
        data = vals + vals[:1]          # 闭合
        is_main = (model == HIGHLIGHT)
        ax.plot(angles, data, color=COLORS.get(model, None),
                linewidth=2.8 if is_main else 1.6,
                linestyle="-", marker="o", markersize=4 if is_main else 3,
                label=model, zorder=3 if is_main else 2)
        if is_main:
            ax.fill(angles, data, color=COLORS[model], alpha=0.18, zorder=1)

    ax.legend(loc="upper right", bbox_to_anchor=(1.18, 1.12),
              fontsize=10, frameon=False)
    plt.tight_layout()
    fig.savefig("fig_radar.png", dpi=300, bbox_inches="tight")
    print("已生成 fig_radar.png")


if __name__ == "__main__":
    main()
