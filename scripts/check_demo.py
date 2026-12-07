"""Verify the 1x observer episodes and the 4x demonstration before publishing."""
import json
from pathlib import Path
import subprocess
import sys

TOTALS = {27: 6, 10149: 8, 11012: 10, 17891: 12}


def video(path):
    data = subprocess.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames,avg_frame_rate", "-of", "json", str(path)],
        text=True,
    )
    return json.loads(data)["streams"][0]


def main(source, montage_4x):
    for seed, total in TOTALS.items():
        prefix = source / f"1x-{seed}"
        report = json.loads(prefix.with_suffix(".json").read_text())
        events = json.loads(prefix.with_suffix(".events.json").read_text())
        clip = video(prefix.with_suffix(".mp4"))
        assert report["total"] == total
        assert events[0] == {"frame": 0, "collected": 0}
        assert events[-1]["collected"] == report["basket"]
        assert all(0 <= entry["collected"] <= total for entry in events)
        assert clip["avg_frame_rate"] == "15/1"
        assert int(clip["nb_frames"]) >= events[-1]["frame"]
        print(f"Seed {seed}: {report['basket']}/{total}, {clip['nb_frames']} frames at 1x")
    demo = video(montage_4x)
    assert (demo["width"], demo["height"]) == (1200, 800)
    assert demo["avg_frame_rate"] == "60/1"
    print(f"4x demonstration: {demo['nb_frames']} frames")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
