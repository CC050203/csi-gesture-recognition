import zipfile, io, h5py

for model_name, fname in [("LSTM_Single", "LSTM_Single.keras"), ("LSTM_Double", "LSTM_Double.keras"), ("CNN_LSTM", "CNN_LSTM.keras")]:
    path = rf"D:\人工智能应用与技术\通信2301 陈文旭 2023007461\csi_project\models\{fname}"
    print(f"\n===== {model_name} =====")
    with zipfile.ZipFile(path) as zf:
        weights_bytes = zf.read("model.weights.h5")
    buf = io.BytesIO(weights_bytes)
    with h5py.File(buf, "r") as f:
        def print_h5(g, prefix="", count=[0]):
            for k in g.keys():
                item = g[k]
                full = prefix + "/" + k if prefix else k
                if isinstance(item, h5py.Dataset) and item.shape:
                    print(f"  DS  {full}  shape={item.shape}")
                    count[0] += 1
                elif isinstance(item, h5py.Group):
                    if count[0] < 60:
                        print_h5(item, full, count)
        print_h5(f)
