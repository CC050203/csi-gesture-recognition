import numpy as np
import os
import pandas as pd

print("✅ 开始生成 CSI 数据集...")

BASE = "D:/ESP/csi_project/data/raw_v2/"  # 👈 固定绝对路径
X = []
y = []

for label in range(5):
    folder = BASE

    if not os.path.exists(folder):
        continue

    for f in os.listdir(folder):
        if f.startswith(f"gesture_{label}_") and f.endswith(".csv"):
            try:
                df = pd.read_csv(os.path.join(folder, f))
                csi = df.iloc[:, 1:].values.flatten()[:90]
                if len(csi) == 90:
                    X.append(csi)
                    y.append(label)
            except:
                pass

print(f"✅ 找到样本数：{len(X)}")

if len(X) > 0:
    np.savez("D:/ESP/csi_project/csi_dataset.npz", X=np.array(X), y=np.array(y))
    print("✅ 成功生成：D:/ESP/csi_project/csi_dataset.npz")
else:
    print("❌ 未找到任何数据，请检查路径")