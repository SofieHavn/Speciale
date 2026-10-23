import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[3]))

import pandas as pd
from modeling.data_processing.description import DatasetDescriber
from modeling.data_processing.prepared_dataset import PreparedDataset
from modeling.utils import filter_ood_samples

base = Path("/Volumes/Ekstern/Speciale/data/bjerge/hierarchicalTest")

df = pd.read_csv(base / "prepared_data_bjerge_ni_test.csv")
hierarchy = pd.read_csv(base / "bjerge2023_hierarchy_label.csv").set_index("scientific_label_id")

dataset = PreparedDataset(df, hierarchy)
describer = DatasetDescriber(dataset)
enriched_manifest = describer.enriched_manifest()

gbif_data_dir = Path(__file__).resolve().parents[4] / "data" / "gbif" / "insects"
gbif_hierarchy = pd.read_csv(gbif_data_dir / "occurrences.csv")
mappings = {}
for level in ("order", "family", "genus", "species"):
	labels = sorted(gbif_hierarchy[level].dropna().unique())
	mappings[level] = {label: index for index, label in enumerate(labels)}
	mappings[level]["<UNK>"] = len(labels)

valid_indices = filter_ood_samples(
	enriched_manifest,
	mappings,
	dataset_name="Bjerge",
)
filtered_manifest = enriched_manifest.iloc[valid_indices].reset_index(drop=True)

filtered_dataset = PreparedDataset(filtered_manifest, hierarchy)
DatasetDescriber(filtered_dataset).describe()

