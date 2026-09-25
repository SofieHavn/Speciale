from pathlib import Path
import sys
import pandas as pd
sys.path.append(str(Path(__file__).resolve().parents[1]))

from config import EXTERNAL_GBIF

# ------------------------------------------------------------
# Files
# ------------------------------------------------------------

base = EXTERNAL_GBIF +  "/insects" + "/occurrences/"

file_1_path = base + "species_interactions_europe.csv"
file_2_path = base + "species_general_interactions_europe.csv"

FILE_1 = Path(file_1_path)
FILE_2 = Path(file_2_path)

df1 = pd.read_csv(FILE_1)
df2 = pd.read_csv(FILE_2)

# Change these to your actual column names
INTERACTION_COLS = ['species']


# ------------------------------------------------------------
# Keep unique interactions
# ------------------------------------------------------------

interactions_1 = (
    df1[INTERACTION_COLS]
    .dropna()
    .drop_duplicates()
)

interactions_2 = (
    df2[INTERACTION_COLS]
    .dropna()
    .drop_duplicates()
)


# ------------------------------------------------------------
# Compare
# ------------------------------------------------------------

comparison = interactions_1.merge(
    interactions_2,
    on=INTERACTION_COLS,
    how="outer",
    indicator=True,
)

# Present in both files
both = comparison[
    comparison["_merge"] == "both"
].drop(columns="_merge")

# Present only in file 1
only_file_1 = comparison[
    comparison["_merge"] == "left_only"
].drop(columns="_merge")

# Present only in file 2
only_file_2 = comparison[
    comparison["_merge"] == "right_only"
].drop(columns="_merge")


# ------------------------------------------------------------
# Summary
# ------------------------------------------------------------

print(f"Unique interactions in file 1: {len(interactions_1):,}")
print(f"Unique interactions in file 2: {len(interactions_2):,}")

print(f"\nInteractions in BOTH: {len(both):,}")
print(f"Only in file 1: {len(only_file_1):,}")
print(f"Only in file 2: {len(only_file_2):,}")


