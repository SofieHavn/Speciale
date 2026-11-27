#!/usr/bin/env bash
set -euo pipefail

PARTITION="${PARTITION:-gpu}"
MIN_CPUS="${1:-1}"

results=$(
  sinfo -N -h -p "$PARTITION" --states=idle,mixed \
    -O "NodeList:30,CPUsState:20,Gres:50,GresUsed:50" \
  | awk -v min_cpus="$MIN_CPUS" '
    function get_rank(type) {
      t = tolower(type)
      if (t == "h100")      return 1
      if (t == "a100")      return 2
      if (t == "l40s")      return 3
      if (t == "a40")       return 4
      if (t == "quatrortx") return 5
      if (t == "titanrtx")  return 6
      if (t == "titanx")    return 7
      return 99
    }

    {
      node = $1
      split($2, cpus, "/")
      idle_cpus = cpus[2] + 0
      if (idle_cpus < min_cpus) next

      gres_str = $3
      used_str = $4

      delete total
      delete used

      n_tot = split(gres_str, t_arr, ",")
      for (i = 1; i <= n_tot; i++) {
        gsub(/\(.*\)/, "", t_arr[i])
        if (split(t_arr[i], p, ":") >= 3 && p[1] == "gpu") {
          total[p[2]] += p[3] + 0
        }
      }

      n_use = split(used_str, u_arr, ",")
      for (i = 1; i <= n_use; i++) {
        gsub(/\(.*\)/, "", u_arr[i])
        if (split(u_arr[i], p, ":") >= 3 && p[1] == "gpu") {
          used[p[2]] += p[3] + 0
        }
      }

      for (type in total) {
        free = total[type] - (used[type] + 0)
        if (free > 0) {
          printf "%d %s %d %d %d %s\n", get_rank(type), type, free, total[type], idle_cpus, node
        }
      }
    }
  ' | sort -k1,1n -k3,3nr -k5,5nr
)

if [[ -z "$results" ]]; then
  echo "No free GPUs found in partition '$PARTITION' with at least $MIN_CPUS idle CPU(s)."
  exit 0
fi

printf "%-12s %-10s %-10s %-18s\n" "GPU_TYPE" "FREE/TOT" "IDLE_CPUS" "NODE"
printf "%-12s %-10s %-10s %-18s\n" "--------" "--------" "---------" "----"
echo "$results" | awk '{ printf "%-12s %d/%-8d %-10d %-18s\n", $2, $3, $4, $5, $6 }'

best_type=$(echo "$results" | head -n 1 | awk '{print $2}')
best_node=$(echo "$results" | head -n 1 | awk '{print $6}')
best_cpus=$(echo "$results" | head -n 1 | awk '{print $5}')

echo ""
echo "Best available: $best_type on $best_node ($best_cpus idle CPUs)"
echo "Flag: --partition=$PARTITION --gres=gpu:$best_type:1"
