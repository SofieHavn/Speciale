#!/bin/bash
#SBATCH --job-name=count_parameters
#SBATCH --output=count_parameters_%j.out
#SBATCH --error=count_parameters_%j.err
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -euo pipefail

# Usage: sbatch hendrix/count_parameters.sh insects|plants [--hierarchy-path PATH]
domain="${1:-}"
case "$domain" in
  insects)
    project_dir=/home/wzp568/Speciale
    venv=/home/wzp568/.venv
    hierarchy_path=/home/wzp568/insects/occurrences.csv
    ;;
  plants)
    project_dir=/home/gdx888/Speciale
    venv=/home/gdx888/Speciale/.venv
    hierarchy_path=/home/gdx888/plants/occurrences.csv
    ;;
  *)
    echo "Usage: $0 insects|plants [--hierarchy-path PATH]" >&2
    exit 2
    ;;
esac
shift

cd "$project_dir"
module load python/3.10.18
source "$venv/bin/activate"

python -u src/modeling/analysis/count_parameters.py \
  --hierarchy-path "$hierarchy_path" "$@"
