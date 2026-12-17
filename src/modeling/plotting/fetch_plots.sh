#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
    echo "Usage: $0 [hendrix-ssh-host]" >&2
    exit 2
fi

remote_host="${1:-wzp568@hendrixgate02fl}"
remote_dir="/home/wzp568/insects/analysis_results/plots"
repo_root="$(cd "$(dirname "$0")/../../../.." && pwd)"

for domain in insects; do
    image_files_dir="$repo_root/ThesisReport/plots/results/$domain"
    tex_files_dir="$repo_root/ThesisReport/tables/results/$domain"

    if ! ssh "$remote_host" test -d "$remote_dir/$domain"; then
        printf 'Skipping %s: remote plot directory does not exist\n' "$domain"
        continue
    fi

    mkdir -p "$image_files_dir" "$tex_files_dir"

    rsync -av --prune-empty-dirs \
        --include='*/' --include='*.png' --exclude='*' \
        "$remote_host:$remote_dir/$domain/" "$image_files_dir/"
    rsync -av --prune-empty-dirs \
        --include='*/' --include='*.tex' --exclude='*' \
        "$remote_host:$remote_dir/$domain/" "$tex_files_dir/"
    # Fetch selected additional plots
    rsync -av --prune-empty-dirs \
        --include='*/' \
        --include='*_ca_temperature_histogram_linear.png' \
        --include='*_ca_temperature_histogram_log.png' \
        --include='*_species_openplant_confusion_v3.png' \
        --include='*_species_openplant_confusion_v3_top5.png' \
        --include='*_species_symmetry_distribution.png' \
        --include='val_ca_logit_spread.png' \
        --exclude='*' \
        "$remote_host:/home/wzp568/insects/analysis_results/plot_results/insects/" \
        "$repo_root/ThesisReport/plots/results/insects/"

    printf 'Copied %s plot images and LaTeX tables to %s and %s\n' \
        "$domain" "$image_files_dir" "$tex_files_dir"
done

