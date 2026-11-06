#!/usr/bin/env bash
#SBATCH --job-name=combine_grad_cam
#SBATCH --output=/home/%u/logs/combine_grad_cam_%j.out
#SBATCH --error=/home/%u/logs/combine_grad_cam_%j.err
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
set -euo pipefail

usage() {
    echo "Usage: $0 --domain plants|insects [--species SPECIES_NAME] [--output OUTPUT_PATH] --panel MODEL:RUN_ID:DATASET [--panel MODEL:RUN_ID:DATASET ...] [SPECIES_NAME]" >&2
    echo "Models: vanilla|spicy. Datasets: gbif|bjerge|ip102|cnw." >&2
}

DOMAIN=""
SPECIES_NAME=""
OUTPUT_PATH=""
PANELS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --domain)
            if [[ $# -lt 2 ]]; then
                usage
                exit 2
            fi
            DOMAIN="$2"
            shift 2
            ;;
        --species)
            if [[ $# -lt 2 ]]; then
                usage
                exit 2
            fi
            SPECIES_NAME="$2"
            shift 2
            ;;
        --panel)
            if [[ $# -lt 2 ]]; then
                usage
                exit 2
            fi
            PANELS+=("$2")
            shift 2
            ;;
        --output)
            if [[ $# -lt 2 ]]; then
                usage
                exit 2
            fi
            OUTPUT_PATH="$2"
            shift 2
            ;;
        --*)
            usage
            exit 2
            ;;
        *)
            if [[ -n "$SPECIES_NAME" ]]; then
                usage
                exit 2
            fi
            SPECIES_NAME="$1"
            shift
            ;;
    esac
done

if [[ -z "$DOMAIN" || -z "$SPECIES_NAME" || ${#PANELS[@]} -eq 0 ]]; then
    usage
    exit 2
fi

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
if [[ "$DOMAIN" == "plants" ]]; then
    VENV_PATH="${PROJECT_DIR}/.venv/bin/activate"
else
    VENV_PATH="/home/${HENDRIX_USER}/.venv/bin/activate"
fi
cd "$PROJECT_DIR"
module load python/3.10.18
source "$VENV_PATH"

MODEL_ROOT="${GRADCAM_MODEL_ROOT:-/home/${HENDRIX_USER}/${DOMAIN}}"
SPECIES_FILE_NAME="${SPECIES_NAME// /_}"
if [[ -z "$OUTPUT_PATH" ]]; then
    OUTPUT_PATH="$MODEL_ROOT/analysis_results/plots/$DOMAIN/comparisons/${SPECIES_FILE_NAME}_gradcam_comparison.png"
fi

PANEL_ARGS=()
for panel in "${PANELS[@]}"; do
    IFS=: read -r model_key run_id dataset extra <<< "$panel"
    if [[ -z "$model_key" || -z "$run_id" || -z "$dataset" || -n "${extra:-}" ]]; then
        echo "Invalid panel '$panel'. Use MODEL:RUN_ID:DATASET." >&2
        exit 2
    fi
    case "$model_key" in
        vanilla)
            model_name="vanilla_single"
            ;;
        spicy)
            model_name="simple_hierarchical"
            ;;
        *)
            echo "Unknown panel model '$model_key'. Choose vanilla or spicy." >&2
            exit 2
            ;;
    esac
    case "$dataset" in
        gbif|bjerge|ip102|cnw) ;;
        *)
            echo "Unknown panel dataset '$dataset'. Choose gbif, bjerge, ip102, or cnw." >&2
            exit 2
            ;;
    esac
    if [[ "$run_id" == "." || "$run_id" == ".." || "$run_id" == */* ]]; then
        echo "Run ID must be a directory name: $run_id" >&2
        exit 2
    fi

    panel_dir="$MODEL_ROOT/analysis_results/plots/$DOMAIN/$model_name/$run_id/$dataset"
    label="$model_key-$dataset"
    PANEL_ARGS+=(--panel "$label=$panel_dir")
    printf 'Panel %-20s %s\n' "$label" "$panel_dir"
done

python -u src/modeling/analysis/combine_grad_cam.py \
    --species "$SPECIES_NAME" \
    "${PANEL_ARGS[@]}" \
    --output "$OUTPUT_PATH"
