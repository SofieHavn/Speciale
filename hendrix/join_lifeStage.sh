#!/bin/bash
#SBATCH --job-name=join_lifestage
#SBATCH --output=/home/%u/logs/join_lifestage_%j.out
#SBATCH --error=/home/%u/logs/join_lifestage_%j.err
#SBATCH --time=01:00:00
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
OCCURRENCE_FILE="${DATA_DIR}/occurrence.txt"
OCCURRENCES_FILE="${DATA_DIR}/occurrences.csv"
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

for input_file in "$OCCURRENCE_FILE" "$OCCURRENCES_FILE"; do
    if [[ ! -s "$input_file" ]]; then
        echo "ERROR: required input is missing or empty: $input_file" >&2
        exit 1
    fi
done

python - "$OCCURRENCE_FILE" "$OCCURRENCES_FILE" "$OUTPUT_FILE" <<'PY'
import csv
import sys

occurrence_path, occurrences_path, output_path = sys.argv[1:]


def find_column(fieldnames, name, path):
    if not fieldnames:
        raise ValueError(f"No header row found in {path}")
    for field in fieldnames:
        if field and field.strip().lower() == name.lower():
            return field
    raise ValueError(f"Required column {name!r} not found in {path}")


print(f"Loading {occurrence_path}...", flush=True)
lifestage_by_id = {}
with open(occurrence_path, encoding="utf-8-sig", errors="replace", newline="") as source:
    sample = source.read(4096)
    source.seek(0)
    delimiter = "\t" if "\t" in sample else ","
    reader = csv.DictReader(source, delimiter=delimiter)
    id_column = find_column(reader.fieldnames, "gbifID", occurrence_path)
    lifestage_column = find_column(reader.fieldnames, "lifeStage", occurrence_path)

    for row in reader:
        gbif_id = (row.get(id_column) or "").strip()
        if gbif_id:
            lifestage_by_id[gbif_id] = (row.get(lifestage_column) or "").strip()

print(f"Loaded {len(lifestage_by_id)} GBIF IDs", flush=True)

print(f"Joining lifeStage into {occurrences_path}...", flush=True)
matched_count = 0
with open(occurrences_path, encoding="utf-8-sig", errors="replace", newline="") as source, \
        open(output_path, "w", encoding="utf-8", newline="") as destination:
    reader = csv.DictReader(source)
    id_column = find_column(reader.fieldnames, "gbifID", occurrences_path)
    fieldnames = list(reader.fieldnames)
    lifestage_column = next(
        (field for field in fieldnames if field and field.strip().lower() == "lifestage"),
        "lifeStage",
    )
    if lifestage_column not in fieldnames:
        fieldnames.append(lifestage_column)

    writer = csv.DictWriter(destination, fieldnames=fieldnames)
    writer.writeheader()
    for row in reader:
        gbif_id = (row.get(id_column) or "").strip()
        lifestage = lifestage_by_id.get(gbif_id, "")
        row[lifestage_column] = lifestage
        if gbif_id in lifestage_by_id:
            matched_count += 1
        writer.writerow(row)

print(
    f"Done: wrote {output_path}; matched {matched_count} occurrence rows.",
    flush=True,
)
PY
