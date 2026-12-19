#!/bin/bash
#SBATCH --job-name=macro_f1_test_tables
#SBATCH --output=macro_f1_test_tables_%j.out
#SBATCH --error=macro_f1_test_tables_%j.err
#SBATCH --time=00:05:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G

set -euo pipefail

DATA_DIR="/home/gdx888/plants/analysis_results/consistency_aware/ca_a0.25_b0.75/raw"
cd "$DATA_DIR"

module load python/3.10.18
source /home/gdx888/Speciale/.venv/bin/activate

PREFIX="${1:-gbif_test}"
OUTPUT="${PREFIX}_macrof1_without_unk.csv"

python3 - "$PREFIX" "$OUTPUT" <<'EOF'
import sys
import pandas as pd

prefix = sys.argv[1]
output_file = sys.argv[2]
levels = ["order", "family", "genus", "species"]

rows = []
for level in levels:
    df = pd.read_csv(f"{prefix}_{level}_performance.csv")
    macro_f1 = df.loc[df["support"] > 0, "f1"].mean()
    rows.append({"level": level, "macro_f1": macro_f1})

out_df = pd.DataFrame(rows)
out_df.to_csv(output_file, index=False)
print(f"Saved {output_file}:")
print(out_df.to_string(index=False))
EOF