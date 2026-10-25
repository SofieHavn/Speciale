#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: $0 <hendrix-ssh-host>" >&2
    echo "Example: $0 wzp568@hendrixgate03fl" >&2
    exit 2
fi

remote_host="$1"
remote_dir="/home/wzp568/insects/analysis_results"
local_dir="$(cd "$(dirname "$0")/.." && pwd)/plots/insects"

mkdir -p "$local_dir"

scp "$remote_host:$remote_dir/*.png" "$local_dir/"
scp "$remote_host:$remote_dir/*.tex" "$local_dir/"

printf 'Copied plot images and LaTeX tables to %s\n' "$local_dir"