#!/bin/bash
#SBATCH --job-name=ca_temperature
#SBATCH --output=ca_temperature_%j.out
#SBATCH --error=ca_temperature_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G

set -euo pipefail

cd /home/gdx888/Speciale

module load python/3.10.18
source .venv/bin/activate

export XDG_CACHE_HOME=/tmp/gdx888_cache
mkdir -p "$XDG_CACHE_HOME"

export MPLBACKEND=Agg

results_root=/home/gdx888/plants/analysis_results

model_name=consistency_aware

run_ids=(
    ca_a0.25_b0.75
    ca_a0.5_b0.5
    ca_macrof1_a0.25_b0.75
)

dataset_keys=(
    gbif_test
    val
    cnw_discard_test
    cnw_pad_test
    cnw_resize_test
)

for run_id in "${run_ids[@]}"; do

    analysis_dir="$results_root/$model_name/$run_id/ensemble"

    output_dir="$results_root/plot_results/plants/$model_name/$run_id/ensemble"

    mkdir -p "$output_dir"

    for dataset_key in "${dataset_keys[@]}"; do

        csv_path="$analysis_dir/${dataset_key}_ca_prediction_confidence_distributions.csv"

        if [[ ! -f "$csv_path" ]]; then
            echo "Missing: $csv_path"
            continue
        fi

        echo "Processing $run_id / $dataset_key"

        python -u src/modeling/plotting/plot_ca_temperature.py \
            --csv "$csv_path" \
            --output-dir "$output_dir"

    done

done

echo "Finished generating temperature plots."