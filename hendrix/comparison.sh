#!/bin/bash
#SBATCH --job-name=gbif_comparison
#SBATCH --output=/home/wzp568/logs/gbif_comparison_%j.out
#SBATCH --error=/home/wzp568/logs/gbif_comparison_%j.err
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G


set -euo pipefail

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo 'Usage: sbatch hendrix/comparison.sh <ip102|cnw|bjerge> <image_path> [model/run[/mode]]' >&2
  echo '   or: sbatch hendrix/comparison.sh cnw <matches_with_source_labels.csv> <row_index>' >&2
  exit 2
fi

dataset="$1"
image_input="$2"
variant="${DATASET_VARIANT:-pad}"
case "$dataset" in
  ip102|bjerge)
    domain=insects
    home_dir=/home/wzp568
    venv="$home_dir/.venv"
    default_run=vanilla_single/100_epochs
    ;;
  cnw)
    domain=plants
    home_dir=/home/gdx888
    venv="$home_dir/Speciale/.venv"
    default_run=vanilla_single/vanilla_100_epochs
    ;;
  *)
    echo "Dataset must be ip102, cnw, or bjerge: $dataset" >&2
    exit 2
    ;;
esac
case "$dataset:$variant" in
  ip102:pad|ip102:resize|ip102:discard|cnw:pad|cnw:resize|cnw:discard|bjerge:pad|bjerge:resize) ;;
  *)
    echo "Unsupported variant for $dataset: $variant" >&2
    exit 2
    ;;
esac

matches_csv=""
row_index=""
if [[ "$image_input" == *.csv ]]; then
  if [[ "$dataset" != cnw || $# -ne 3 ]]; then
    echo 'CSV-row mode requires: cnw <matches_with_source_labels.csv> <row_index>' >&2
    exit 2
  fi
  matches_csv="$image_input"
  row_index="$3"
  if [[ ! "$row_index" =~ ^[0-9]+$ ]]; then
    echo "CSV row index must be a non-negative integer: $row_index" >&2
    exit 2
  fi
  if [[ ! -f "$matches_csv" ]]; then
    echo "Matches CSV does not exist: $matches_csv" >&2
    exit 2
  fi
  image_name="beta_match_${row_index}"
else
  if [[ $# -gt 3 ]]; then
    echo 'Image-path mode accepts at most one optional model/run argument.' >&2
    exit 2
  fi
  image_path="$image_input"
  model_run="${3:-$default_run}"
  case "$model_run" in
    /*|..|../*|*/..|*/../*|*//*|*/)
      echo "Model run must be a relative model/run path: $model_run" >&2
      exit 2
      ;;
  esac
  if [[ "$model_run" != */* ]]; then
    echo "Model run must include a model and run ID: $model_run" >&2
    exit 2
  fi
  image_name="${image_path##*/}"
  image_name="${image_name%.*}"
  if [[ -z "$image_name" ]]; then
    echo "Image path must include a filename: $image_path" >&2
    exit 2
  fi
fi
dataset_key="${dataset}_${variant}_test"
results_dir="$home_dir/$domain/analysis_results"
output="$results_dir/plots/$domain/test_data_comparisons/${dataset}_${image_name}_gbif_comparison.png"

cd "$home_dir/Speciale"
module load python/3.10.18
source "$venv/bin/activate"
export MPLBACKEND=Agg

plot_args=(
  --gbif_reference_csv "$home_dir/$domain/train_moved.csv"
  --dataset "$dataset"
  --output "$output"
  --domain "$domain"
)
if [[ -n "$matches_csv" ]]; then
  plot_args+=(--matches_csv "$matches_csv" --row_index "$row_index")
else
  plot_args+=(
    --misclassifications "$results_dir/$model_run/${dataset_key}_species_misclassifications.csv"
    --image_path "$image_path"
  )
fi

python src/modeling/plotting/plotting.py "${plot_args[@]}"