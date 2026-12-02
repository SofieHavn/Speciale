#!/bin/bash
#SBATCH --job-name=ca_logits_plots
#SBATCH --output=ca_logits_plots_%j.out
#SBATCH --error=ca_logits_plots_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G

set -euo pipefail

cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate

export XDG_CACHE_HOME=/tmp/gdx888_cache
mkdir -p "$XDG_CACHE_HOME"

export MPLBACKEND=Agg

results_root=/home/gdx888/plants/analysis_results

while IFS= read -r order_file; do

    analysis_dir="$(dirname "$order_file")"

    filename="$(basename "$order_file")"

    dataset_key="${filename%_order_ca_logits.npz}"

    relative_dir="${analysis_dir#"$results_root"/}"

    output_dir="$results_root/plot_results/plants/$relative_dir"

    if [[ ! -f "$analysis_dir/${dataset_key}_family_ca_logits.npz" ]] ||
       [[ ! -f "$analysis_dir/${dataset_key}_genus_ca_logits.npz" ]]; then

        echo "Skipping incomplete dataset: $analysis_dir/$dataset_key"
        continue

    fi

    echo "Processing: $relative_dir / $dataset_key"

    python -u src/modeling/plotting/plot_ca_logits.py \
        --analysis-dir "$analysis_dir" \
        --dataset-key "$dataset_key" \
        --output-dir "$output_dir" \
        --sample-index 0

done < <(
    find "$results_root/consistency_aware" \
        -type f \
        -name "*_order_ca_logits.npz" |
        sort
)

echo "Finished generating CA logit plots."