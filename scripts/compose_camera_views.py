"""Compose the 1x RGB policy-camera streams with audit-only progress labels."""
import json
from pathlib import Path
import subprocess
import sys

from compose_demo import duration


def assemble(prefix, output):
    report = json.loads(prefix.with_suffix(".json").read_text())
    events = json.loads(prefix.with_suffix(".events.json").read_text())
    if events[-1]["collected"] != report["basket"]:
        raise ValueError("Video progress disagrees with final basket audit")
    right, left = [prefix.with_name(prefix.name + f"-{side}.mp4") for side in ("right", "left")]
    end = min(duration(right), duration(left))
    graph = (
        "[0:v]drawtext=text='Right RGB-D camera':fontsize=19:fontcolor=white:"
        "box=1:boxcolor=black@0.72:boxborderw=5:x=10:y=10[right];"
        "[1:v]drawtext=text='Left RGB-D camera':fontsize=19:fontcolor=white:"
        "box=1:boxcolor=black@0.72:boxborderw=5:x=10:y=10[left];"
        "[right][left]hstack=inputs=2:shortest=1"
    )
    for i, event in enumerate(events):
        start = event["frame"] * 4 / 15
        stop = events[i+1]["frame"] * 4 / 15 if i+1 < len(events) else end
        if start >= stop:
            continue
        value = event["collected"]
        graph += (f",drawtext=text='{value} / {report['total']} collected':fontsize=22:"
                  f"fontcolor=white:box=1:boxcolor=black@0.72:boxborderw=6:"
                  f"x=12:y=h-45:enable='between(t,{start:.3f},{stop:.3f})'")
        if value == report["total"]:
            graph += (f",drawtext=text='Done!':fontsize=30:fontcolor=green:"
                      f"box=1:boxcolor=black@0.72:boxborderw=6:"
                      f"x=w-text_w-14:y=h-50:enable='between(t,{start:.3f},{stop:.3f})'")
    graph += "[out]"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y",
                    "-i", str(right), "-i", str(left), "-filter_complex", graph,
                    "-map", "[out]", "-an", "-c:v", "libx264", "-threads", "4",
                    "-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(output)], check=True)


if __name__ == "__main__":
    assemble(Path(sys.argv[1]), Path(sys.argv[2]))
