"""Compose 4x observer footage with ground-truth basket counts per panel."""
import json
from pathlib import Path
import subprocess
import sys


def duration(path):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=nb_frames", "-of", "default=noprint_wrappers=1:nokey=1", str(path),
    ], text=True).strip()
    return int(output) / 15


def assemble(directory, output):
    episodes = [(27, 6), (10149, 8), (11012, 10), (17891, 12)]
    inputs = []
    filters = []
    longest = max(duration(directory / f"1x-{seed}.mp4") for seed, _ in episodes)
    for i, (seed, total) in enumerate(episodes):
        clip = directory / f"1x-{seed}.mp4"
        report = json.loads((directory / f"1x-{seed}.json").read_text())
        events = json.loads((directory / f"1x-{seed}.events.json").read_text())
        if report["total"] != total or report["basket"] != events[-1]["collected"]:
            raise ValueError(f"Basket audit disagrees with video progress: {seed}")
        if not clip.is_file() or clip.stat().st_size == 0:
            raise FileNotFoundError(clip)
        inputs += ["-i", str(clip)]
        # A short freeze after the last operation makes the final count readable.
        chain = (f"[{i}:v]tpad=stop_mode=clone:stop_duration={longest-duration(clip)+2:.3f},"
                 f"drawtext=text='Seed {seed}  |  {total} fruit':fontsize=19:fontcolor=white:"
                 "box=1:boxcolor=black@0.72:boxborderw=6:x=12:y=12")
        for j, event in enumerate(events):
            start = event["frame"] / 15
            end = events[j + 1]["frame"] / 15 if j + 1 < len(events) else longest + 2.1
            if end <= start:
                continue
            count = event["collected"]
            chain += (f",drawtext=text='{count} / {total} collected':fontsize=21:"
                      f"fontcolor=white:box=1:boxcolor=black@0.72:boxborderw=6:"
                      f"x=12:y=h-40:enable='between(t,{start:.3f},{end:.3f})'")
            if count == total:
                chain += (f",drawtext=text='Done!':fontsize=32:fontcolor=green:"
                          f"box=1:boxcolor=black@0.72:boxborderw=6:"
                          f"x=w-text_w-14:y=h-54:"
                          f"enable='between(t,{start:.3f},{end:.3f})'")
        filters.append(chain + f"[panel{i}]")
    filters.append("[panel0][panel1][panel2][panel3]"
                   "xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0:fill=black[out]")
    subprocess.run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y", *inputs,
        "-filter_complex", ";".join(filters), "-map", "[out]", "-an",
        "-c:v", "libx264", "-threads", "4", "-crf", "23", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(output),
    ], check=True)


if __name__ == "__main__":
    assemble(Path(sys.argv[1]), Path(sys.argv[2]))
