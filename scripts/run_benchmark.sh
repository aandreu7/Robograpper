#!/usr/bin/env bash
# End-to-end benchmark and ablations: eight plants x four configurations.
#   full        visual policy, both cameras, closed-loop refinement (the method)
#   right_only  visual policy with the right camera only
#   no_refine   visual policy without re-observation during insertion
#   oracle      same policy with exact fruit centres from the simulator
# Completed runs (non-empty JSON) are skipped, so the script can be resumed.
# Usage: scripts/run_benchmark.sh OUTPUT_DIRECTORY [CONFIG ...]
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
output="${1:?Usage: run_benchmark.sh OUTPUT_DIRECTORY [CONFIG ...]}"
shift
configs=("${@:-full oracle right_only no_refine}")
read -r -a configs <<< "${configs[*]}"
python="${ISAAC_PYTHON:-python}"
# seed fruits row column (the first four are the plants of the demonstration video)
plants=(
  '27 6 0 1' '10149 8 0 1' '11012 10 2 7' '17891 12 1 2'
  '30211 7 2 3' '30458 9 1 6' '30877 11 0 5' '31294 14 2 8'
)
for config in "${configs[@]}"; do
  case "$config" in
    full) flags=(--mode visual) ;;
    right_only) flags=(--mode visual --views right) ;;
    no_refine) flags=(--mode visual --no-refine) ;;
    oracle) flags=(--mode privileged) ;;
    *) echo "Unknown configuration: $config" >&2; exit 2 ;;
  esac
  mkdir -p "$output/$config"
  for plant in "${plants[@]}"; do
    read -r seed fruits row col <<< "$plant"
    out="$output/$config/$seed"
    if [[ -s "$out.json" ]]; then continue; fi
    "$python" -u "$repo/validation/compare_picking.py" "${flags[@]}" --seed "$seed" \
      --fruits "$fruits" --field-slot "$row" "$col" --output "$out.json" > "$out.log" 2>&1 \
      || { echo "FAILED $config $seed (see $out.log)"; continue; }
    echo "$config $(grep 'SCORE' "$out.log" | tail -1)"
  done
done
