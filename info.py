from cesnet_datazoo.datasets import CESNET_TLS_Year22
from cesnet_datazoo.config import DatasetConfig, AppSelection

dataset = CESNET_TLS_Year22(
    data_root="/home/cj/Desktop/code/TLS-Analyzer/dataset",
    size="L",
)
config = DatasetConfig(
    dataset=dataset,
    apps_selection=AppSelection.ALL_KNOWN,
    return_other_fields=True,
)
dataset.set_dataset_config_and_initialize(config)

df = dataset.get_val_df()
print(df.columns.tolist())
print("PROTOCOL" in df.columns)