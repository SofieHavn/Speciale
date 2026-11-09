#!/bin/bash
#SBATCH --job-name=plot_results
#SBATCH --output=/home/wzp568/logs/plot_results_%j.out
#SBATCH --error=/home/wzp568/logs/plot_results_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:a100:1


set -euo pipefail

cd /home/wzp568/Speciale

module load python/3.10.18
source /home/wzp568/.venv/bin/activate


export XDG_CACHE_HOME=/tmp/wzp568_cache
mkdir -p /tmp/wzp568_cache
export MPLBACKEND=Agg

RESULTS_DIR=/home/wzp568/insects/analysis_results
OUTPUT_DIR="$RESULTS_DIR/plots"
GBIF_REFERENCE=/home/wzp568/insects/train_moved.csv
RUN_IDS=(100_epochs spicy_100_epochs)

dataset_inputs_exist() {
  local dataset_key="$1"
  local run_id

  for run_id in "${RUN_IDS[@]}"; do
    local found_run=0
    local results_dir
    for results_dir in "$RESULTS_DIR"/*/"$run_id"; do
      [[ -d "$results_dir" ]] || continue
      found_run=1
      for suffix in hard_classes performance misclassifications correct_examples; do
        if [[ ! -f "$results_dir/${dataset_key}_species_${suffix}.csv" ]]; then
          echo "Skipping $dataset_key: missing ${results_dir}/${dataset_key}_species_${suffix}.csv"
          return 1
        fi
      done
      if [[ "$dataset_key" == val && ! -f "$results_dir/loss_history.csv" ]]; then
        echo "Skipping $dataset_key: missing ${results_dir}/loss_history.csv"
        return 1
      fi
    done
    if [[ "$found_run" == 0 ]]; then
      echo "Skipping $dataset_key: run directory not found for $run_id"
      return 1
    fi
  done
  return 0
}

plot_dataset() {
  local dataset_key="$1"
  local confusion_species="$2"

  if ! dataset_inputs_exist "$dataset_key"; then
    return 0
  fi

  python -u src/modeling/runners/plot_results_runner.py \
    --results_dir "$RESULTS_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --run-ids "${RUN_IDS[@]}" \
    --domain insects \
    --dataset_key "$dataset_key" \
    --gbif_reference_csv "$GBIF_REFERENCE" \
    --confusion_species "$confusion_species"
}

plot_dataset val "Agrotis segetum"
plot_dataset ip102_test "Agrotis segetum"
plot_dataset ip102_resize_test "Agrotis segetum"
plot_dataset ip102_discard_test "Agrotis segetum"
plot_dataset bjerge_test "Bombus terrestris"
plot_dataset bjerge_resize_test "Bombus terrestris"
plot_dataset gbif_test "Agrotis segetum"
