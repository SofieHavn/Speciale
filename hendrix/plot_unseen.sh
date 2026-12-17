#!/bin/bash
#SBATCH --job-name=plot_unseen
#SBATCH --output=plot_unseen_%j.out
#SBATCH --error=plot_unseen_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G

set -euo pipefail

echo "Starting plot_unseen job"
echo "Working directory: $(pwd)"

domain="${1:?Usage: sbatch hendrix/plot_unseen.sh plants|insects [model/run ...]}"

shift

case "$domain" in
    plants)
        project_dir=/home/gdx888/Speciale
        data_dir=/home/gdx888/plants
        venv="$project_dir/.venv"

        dataset_key="${DATASET_KEY:-cnw_discard_test}"

        manifest="${CNW_MANIFEST:-$data_dir/prepared_data_cnw.csv}"

        hierarchy="${CNW_HIERARCHY:-$project_dir/data/cnw/cnw_hierarchy_label_crop_or_weed.csv}"

        species_file="${SPECIES_FILE:-data/cnw_species_not_in_gbif.txt}"

        [[ "$dataset_key" == cnw_*_test ]] || exit 2
        ;;

    insects)
        project_dir=/home/wzp568/Speciale
        data_dir=/home/wzp568/insects
        venv=/home/wzp568/.venv

        dataset_key="${DATASET_KEY:-ip102_pad_test}"

        manifest="${IP102_MANIFEST:-$project_dir/../ip102/IP102_prepared_test.csv}"

        hierarchy="${IP102_HIERARCHY:-$project_dir/../ip102/IP102_hierarchy_all_matches.csv}"

        species_file="${SPECIES_FILE:?Set SPECIES_FILE to the IP102 unseen species list}"

        [[ "$dataset_key" == ip102_*_test ]] || exit 2
        ;;

    *)
        echo "Unknown domain: $domain" >&2
        exit 2
        ;;
esac

runs=("$@")

if [[ ${#runs[@]} -eq 0 ]]; then
    runs=(
        consistency_aware/ca_a0.25_b0.75/raw
    )
fi

results_dir="${RESULTS_DIR:-$data_dir/analysis_results}"

cd "$project_dir"

module load python/3.10.18

source "$venv/bin/activate"

export MPLBACKEND=Agg

python -u src/modeling/plotting/plot_unseen.py \
    --results_dir "$results_dir" \
    --output_dir "${OUTPUT_DIR:-$results_dir/plots/$domain/performance_heatmaps}" \
    --dataset_key "$dataset_key" \
    --species_file "$species_file" \
    --manifest "$manifest" \
    --hierarchy "$hierarchy" \
    --prediction_tree "${PREDICTION_TREE:-$data_dir/prediction_tree.json}" \
    --runs "${runs[@]}"