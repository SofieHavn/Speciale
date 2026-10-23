import pandas as pd
from modeling.data_processing.description import DatasetDescriber
from modeling.data_processing.datasets import PreparedDataset

df = pd.read_csv("data/ip102/IP102_prepared_train.csv")
hierarchy = pd.read_csv("data/ip102/IP102_hierarchy_all_matches.csv").set_index("label_id")

dataset = PreparedDataset(df, hierarchy)
DatasetDescriber(dataset).describe()

