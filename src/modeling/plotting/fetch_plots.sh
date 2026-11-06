#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
    echo "Usage: $0 [hendrix-ssh-host]" >&2
    exit 2
fi

remote_host="${1:-wzp568@hendrixgate02fl}"
remote_dir="/home/wzp568/insects/analysis_results/plots/insects"
repo_root="$(cd "$(dirname "$0")/../../../.." && pwd)"
image_files_dir="$repo_root/ThesisReport/plots/results/insects"
tex_files_dir="$repo_root/ThesisReport/tables/results/insects"

mkdir -p "$image_files_dir"
mkdir -p "$tex_files_dir"

rsync -av --prune-empty-dirs \
    --include='*/' --include='*.png' --exclude='*' \
    "$remote_host:$remote_dir/" "$image_files_dir/"
rsync -av --prune-empty-dirs \
    --include='*/' --include='*.tex' --exclude='*' \
    "$remote_host:$remote_dir/" "$tex_files_dir/"

printf 'Copied plot images and LaTeX tables to %s and %s\n' "$image_files_dir" "$tex_files_dir"
