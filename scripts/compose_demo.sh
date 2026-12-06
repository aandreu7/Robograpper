#!/usr/bin/env bash
# Assemble the four observer recordings; shorter clips hold their final frame.
set -euo pipefail
clips=${1:?Usage: compose_demo.sh CLIP_DIRECTORY OUTPUT.mp4}
output=${2:?Missing output MP4}
seeds=(27 10149 11012 17891)
counts=(6 8 10 12)
inputs=()
graph=""
for i in "${!seeds[@]}"; do
    inputs+=(-i "$clips/${seeds[i]}.mp4")
    label="Seed ${seeds[i]}   |   ${counts[i]} fruit"
    graph+="[$i:v]drawtext=text='$label':fontsize=19:fontcolor=white:box=1:boxcolor=black@0.72:boxborderw=6:x=12:y=12[v$i];"
done
graph+="[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0[out]"
ffmpeg -nostdin -loglevel error -y "${inputs[@]}" -filter_complex "$graph" \
    -map '[out]' -an -c:v libx264 -crf 22 -pix_fmt yuv420p -movflags +faststart "$output"
