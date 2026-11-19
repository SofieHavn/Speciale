#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 ]]; then
    echo "Usage: $0 [hendrix-ssh-host]" >&2
    exit 2
fi

remote_host="${1:-wzp568@hendrixgate02fl}"
repo_root="$(cd "$(dirname "$0")/../../../.." && pwd)"

for domain in insects; do
    if [[ "$domain" == "insects" ]]; then
        remote_dir="/home/wzp568/insects/analysis_results/representative_images"
    else
        remote_dir="/home/gdx888/plants/analysis_results/representative_images"
    fi
    local_dir="$repo_root/ThesisReport/plots/representative_images/$domain"

    if ! ssh "$remote_host" test -d "$remote_dir"; then
        printf 'Skipping %s: remote representative-image directory does not exist\n' \
            "$domain"
        continue
    fi

    mkdir -p "$local_dir"
    rsync -av --include='*.png' --exclude='*' \
        "$remote_host:$remote_dir/" "$local_dir/"

    printf 'Copied %s representative image figures to %s\n' \
        "$domain" "$local_dir"
done
