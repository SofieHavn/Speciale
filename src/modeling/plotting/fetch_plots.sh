#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
    echo "Usage: $0 [hendrix-ssh-host]" >&2
    exit 2
fi

remote_host="${1:-wzp568@hendrixgate03fl}"
remote_dir="/home/wzp568/insects/analysis_results"
repo_root="$(cd "$(dirname "$0")/../../.." && pwd)"
local_dir="$repo_root/plots/insects"

mkdir -p "$local_dir"

scp "$remote_host:$remote_dir/*.png" "$local_dir/"
scp "$remote_host:$remote_dir/*.tex" "$local_dir/"

printf 'Copied plot images and LaTeX tables to %s\n' "$local_dir"