#!/bin/bash
#SBATCH --job-name=lifestage_distribution
#SBATCH --output=/home/%u/logs/lifestage_distribution_%j.out
#SBATCH --error=/home/%u/logs/lifestage_distribution_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G

set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 plants|insects" >&2
    exit 2
fi

DOMAIN="$1"
case "$DOMAIN" in
    plants)
        HENDRIX_USER="gdx888"
        ;;
    insects)
        HENDRIX_USER="wzp568"
        ;;
    *)
        echo "Unknown domain '$DOMAIN'. Choose plants or insects." >&2
        exit 2
        ;;
esac

PROJECT_DIR="/home/${HENDRIX_USER}/Speciale"
DATA_DIR="/home/${HENDRIX_USER}/${DOMAIN}"
OUTPUT_FILE="${DATA_DIR}/occurrences_with_lifestage.csv"

cd "$PROJECT_DIR"

module load python/3.10.18
if [[ "$DOMAIN" == "plants" ]]; then
    source "/home/gdx888/Speciale/.venv/bin/activate"
else
    source "/home/wzp568/.venv/bin/activate"
fi

printf 'Job ID: %s\n' "${SLURM_JOB_ID:-local}"
printf 'Domain: %s\n' "$DOMAIN"
printf 'Data directory: %s\n' "$DATA_DIR"
printf 'Python: %s\n' "$(which python)"
python --version

if [[ ! -s "$OUTPUT_FILE" ]]; then
    echo "ERROR: required input is missing or empty: $OUTPUT_FILE" >&2
    exit 1
fi

python - "$OUTPUT_FILE" <<'PY'
import csv
import sys
from collections import Counter

occurrences_path = sys.argv[1]

print(f"Analyzing lifeStage distribution in {occurrences_path}...", flush=True)

lifestage_counts = Counter()
total_rows = 0

with open(occurrences_path, encoding="utf-8-sig", errors="replace", newline="") as source:
    reader = csv.DictReader(source)
    lifestage_column = None
    if reader.fieldnames:
        for field in reader.fieldnames:
            if field and field.strip().lower() == "lifestage":
                lifestage_column = field
                break

    if not lifestage_column:
        print("ERROR: 'lifeStage' column not found in file headers.", flush=True)
        sys.exit(1)

    for row in reader:
        total_rows += 1
        val = (row.get(lifestage_column) or "").strip()
        if not val:
            val = "<BLANK>"
        lifestage_counts[val] += 1

print(f"\nTotal rows: {total_rows}")
print("-" * 55)
print(f"{'lifeStage Value':<30} | {'Count':<10} | {'Percentage'}")
print("-" * 55)

for val, count in lifestage_counts.most_common():
    pct = (count / total_rows) * 100 if total_rows > 0 else 0
    print(f"{val:<30} | {count:<10} | {pct:.2f}%")
print("-" * 55)
PY