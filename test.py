from cesnet_datazoo.datasets import CESNET_QUIC22
from cesnet_datazoo.config import DatasetConfig, AppSelection
import torch, torch.nn as nn

dataset = CESNET_QUIC22("/home/cj/Desktop/code/TLS-Analyzer/dataset", size="XS")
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

dev = "xpu"
model = MyTLSNet().to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for x, y in train_loader:          # DataZoo dataloader
    x, y = x.to(dev), y.to(dev)
    opt.zero_grad()
    loss_fn(model(x), y).backward()
    opt.step()