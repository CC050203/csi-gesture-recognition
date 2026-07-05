import zipfile, io, h5py

path = r"D:\人工智能应用与技术\通信2301 陈文旭 2023007461\csi_project\models\MLP.keras"
with zipfile.ZipFile(path) as zf:
    weights_bytes = zf.read("model.weights.h5")
buf = io.BytesIO(weights_bytes)

def print_h5(f, prefix="", max_items=80, count=[0]):
    for k in f.keys():
        item = f[k]
        full = prefix + "/" + k if prefix else k
        if isinstance(item, h5py.Dataset) and item.shape:
            print(f"  DS  {full}  shape={item.shape}")
            count[0] += 1
        elif isinstance(item, h5py.Group):
            print(f"  GRP {full}/")
            if count[0] < max_items:
                print_h5(item, full, max_items, count)
        if count[0] >= max_items:
            print("  ... (truncated)")
            return

with h5py.File(buf, "r") as f:
    print_h5(f)
