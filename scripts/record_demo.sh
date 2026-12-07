#!/usr/bin/env bash
# Record the four field configurations at real-time (1x) observer speed.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
output="${1:?Usage: record_demo.sh OUTPUT_DIRECTORY}"
python="${ISAAC_PYTHON:-python}"
mkdir -p "$output"
for setup in \
  '27 6 0 1 -117' \
  '10149 8 0 1 -78' \
  '11012 10 2 7 -122' \
  '17891 12 1 2 -85'; do
  read -r seed fruits row col azimuth <<< "$setup"
  if [[ -s "$output/1x-$seed.mp4" && -s "$output/1x-$seed.events.json" && -s "$output/1x-$seed.json" ]]; then
    echo "Skipping completed seed $seed"
    continue
  fi
  "$python" -u "$repo/validation/compare_picking.py" --mode visual \
    --seed "$seed" --fruits "$fruits" --field-slot "$row" "$col" \
    --azimuth "$azimuth" --video "$output/1x-$seed.mp4" \
    --output "$output/1x-$seed.json" > "$output/1x-$seed.log" 2>&1
  grep "SCORE visual" "$output/1x-$seed.log" | tail -1
done
