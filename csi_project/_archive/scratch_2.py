import numpy as np
import os
import pandas as pd

print("正在加载数据...")

X = []
y = []

# 读取你5类手势
for label in range(5):
    folder = f"data/raw_v2/gesture_{label}"

    if not os.path.exists(folder):
        continue

    files = os.listdir(folder)
    for f in files:
        if not f.endswith(".csv"):
            continue

        df = pd.read_csv(os.path.join(folder, f))
        csi = df.iloc[:, 1:].values.flatten()[:90]  # 取90个特征

        X.append(csi)
        y.append(label)

X = np.array(X)
y = np.array(y)

# 保存！！！
np.savez("csi_dataset.npz", X=X, y=y)
print("✅ 成功生成 csi_dataset.npz！")
print(f"样本数量：{len(X)}")