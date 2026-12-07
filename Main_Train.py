import numpy as np
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from cesnet_datazoo.datasets import CESNET_TLS_Year22
from cesnet_datazoo.config import DatasetConfig, AppSelection


dataset = CESNET_TLS_Year22("/home/cj/Desktop/code/TLS-Analyzer/dataset", size="L")
dataset_config = DatasetConfig(
    dataset=dataset,
    apps_selection=AppSelection.ALL_KNOWN,
    train_period_name="W-2022-44",
    test_period_name="W-2022-45",
)
dataset.set_dataset_config_and_initialize(dataset_config)
train_dataframe = dataset.get_train_df()
val_dataframe = dataset.get_val_df()
test_dataframe = dataset.get_test_df()
print("train_dataframe shape:", train_dataframe.shape)
print("val_dataframe shape:", val_dataframe.shape)
print("test_dataframe shape:", test_dataframe.shape)

print(train_dataframe.columns.tolist())       # verify column names first
print(np.stack(train_dataframe["PPI"].values[:2]).shape)   # expect (2, 3, 30)

print("Model is ready to be built and trained.")

# ---------- tensors ----------
classes = sorted(train_dataframe["APP"].unique())
cls_idx = {c: i for i, c in enumerate(classes)}

def to_xy(dataframe):
    x = np.stack(dataframe["PPI"].values).astype(np.float32)        # (N, 3, 30)
    y = dataframe["APP"].map(cls_idx).values.astype(np.int64)
    return x, y

x_tr, y_tr = to_xy(train_dataframe)
x_va, y_va = to_xy(val_dataframe)
x_te, y_te = to_xy(test_dataframe)

def prep(x):
    x = x.copy()
    x[:, 0] = np.log1p(np.abs(x[:, 0]))   # inter-packet time
    x[:, 2] = np.log1p(np.abs(x[:, 2]))   # packet size
    return x

x_tr = prep(x_tr)
x_va = prep(x_va)
x_te = prep(x_te)

mean = x_tr.mean(axis=(0, 2), keepdims=True)
std = x_tr.std(axis=(0, 2), keepdims=True) + 1e-6
x_tr, x_va, x_te = [(x - mean) / std for x in (x_tr, x_va, x_te)]

dev = "xpu" if torch.xpu.is_available() else "cpu"
print("device:", dev)

if dev == "cpu":
    cpulock = input("WARNING: No GPU detected. type Yes to continue: ")
    if cpulock.lower() != "yes" and cpulock.lower() != "y":
        exit()


def loader(x, y, shuffle):
    ds = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    return DataLoader(ds, batch_size=2048, shuffle=shuffle)

train_dl, val_dl, test_dl = loader(x_tr, y_tr, True), loader(x_va, y_va, False), loader(x_te, y_te, False)

# ---------- model ----------
class TLSNet(nn.Module):
    def __init__(self, n_classes, in_ch=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_ch, 64, 3, padding=1), nn.BatchNorm1d(64), nn.ReLU(),
            nn.Conv1d(64, 128, 3, padding=1), nn.BatchNorm1d(128), nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 3, padding=1), nn.BatchNorm1d(256), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.head(self.features(x))

model = TLSNet(len(classes)).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
loss_fn = nn.CrossEntropyLoss()

def evaluate(dl):
    model.eval(); correct = total = 0
    with torch.no_grad():
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return correct / total

# ---------- train (FP32 first; no GradScaler on A770) ----------
for epoch in range(3500):
    model.train(); running = 0.0
    for x, y in train_dl:
        x, y = x.to(dev), y.to(dev)
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        running += loss.item() * y.numel()
    print(f"epoch {epoch}  loss {running/len(train_dl.dataset):.4f}  val acc {evaluate(val_dl):.4f}")

print("test acc (next week):", evaluate(test_dl))

torch.save({
    "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
    "classes": classes,
    "mean": mean, "std": std,
}, "tls_cnn.pt")