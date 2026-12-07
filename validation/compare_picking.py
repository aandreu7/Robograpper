"""Run one whole plant with the harvest policy and audit it after termination.

Every mode runs the same policy (simulation/visual_harvest.py). Modes and flags only
change where fruit positions come from or switch off one component:
  --mode visual       RGB-D perception from the fixed cameras (non-privileged)
  --mode privileged   exact fruit centres from the simulator (perception oracle)
  --views right|left  visual mode with a single camera
  --no-refine         no re-observation of the target during insertion

Ground truth is read by the oracle (privileged mode), by the video counters and by
the post-episode audit. In visual mode the policy never receives it.
"""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np
from isaacsim import SimulationApp

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"simulation"), str(ROOT/"training")]


def score():
    from ground_truth import fruit_states
    return {name: state[3] for name, state in fruit_states().items()}


class OracleCameras:
    """Drop-in replacement for visual_harvest.Cameras that skips perception.

    Returns the exact centre of every fruit not yet in the basket, in the same
    format as the RGB-D detector, so the policy itself is unchanged.
    """

    def observe(self):
        from ground_truth import fruit_states
        return [dict(world_m=point.tolist(), score=1., views=["simulator"])
                for point, _, _, inside in fruit_states().values() if not inside]

    def close(self):
        pass


def diagnose(initial, final, attempts):
    """Classify every fruit after the episode, for failure analysis only."""
    targets = np.array([a["target"] for a in attempts]).reshape(-1, 3)
    out = {}
    for name, (start, radius, _, _) in initial.items():
        point, _, _, inside = final[name]
        distance = np.linalg.norm(targets-start, axis=1) if len(targets) else np.zeros(0)
        tried = [attempts[i]["outcome"] for i in np.flatnonzero(distance < .035)]
        moved = float(np.linalg.norm(point-start))
        if inside:
            status = "in_basket"
        elif not tried:
            # Either knocked off while another fruit was handled, or left on the plant.
            status = "knocked_off_by_other_attempt" if moved >= .02 else "never_attempted"
        elif moved < .02:
            status = "attempted_still_on_plant"
        else:
            status = "detached_not_in_basket"
        out[name] = dict(status=status, initial_m=start.tolist(), final_m=point.tolist(),
                         height_m=float(start[2]), radius_m=radius, attempts=tried,
                         nearest_attempt_mm=float(distance.min()*1000) if len(distance) else None)
    return out


def snapshot(cams, states, folder):
    """Save the policy's initial RGB-D views in the examples/scenes format.

    Ground truth lists every fruit, including fruit hidden from both cameras.
    """
    import omni.replicator.core as rep
    from PIL import Image
    for _ in range(5):
        rep.orchestrator.step(rt_subframes=4, delta_time=0., pause_timeline=False)
    for side, _, rgb, depth, k, pose in cams.sensors:
        view = folder/side
        view.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.asarray(rgb.get_data())[..., :3]).save(view/"rgb.png")
        np.savez_compressed(view/"geometry.npz", depth_m=np.asarray(depth.get_data()).squeeze().astype(np.float32))
        (view/"labels.json").write_text(json.dumps(dict(camera_intrinsics=k.tolist(), world_from_camera=pose.tolist())))
    (folder/"sample.json").write_text(json.dumps(dict(tomatoes=[
        dict(id=name, center_world_m=point.tolist(), visible_in=[s[0] for s in cams.sensors])
        for name, (point, _, _, _) in states.items()]), indent=2))


def run(args):
    import omni.timeline
    import cumotion_harvest as robot
    from ground_truth import fruit_states
    from harvest_env import TomatoHarvestEnv
    from visual_harvest import Cameras, harvest
    random.seed(args.seed)
    np.random.seed(args.seed)
    slot = tuple(args.field_slot) if args.field_slot else None
    origin = np.array([1.24*slot[0], .58*slot[1], 0.]) if slot else np.zeros(3)
    env = TomatoHarvestEnv(env_origin=origin, field_slot=slot, field_seed=args.seed,
                           plant_sample=(args.seed, args.fruits) if args.fruits else None)
    drop = origin + [-.25, .40, .35]
    env.reset()
    omni.timeline.get_timeline_interface().set_auto_update(False)
    initial = fruit_states()  # audit only: compared with the final state after the episode
    if args.mode == "visual":
        cams = Cameras(ROOT/"models/harvest_centers", views=args.views)
        if args.snapshot:
            snapshot(cams, initial, args.snapshot)
            cams.close()
            print("SNAPSHOT", args.snapshot, flush=True)
            return
    else:
        cams = OracleCameras()
    if args.video:
        from episode_video import EpisodeVideo
        video = EpisodeVideo(args.video, origin, args.azimuth, camera_views=args.camera_video,
                             observer=not args.camera_only)
        robot._S["record_step"] = video.step
    started = time.perf_counter()
    try:
        # Video counters read ground truth for display only; the policy never sees them.
        on_attempt = (lambda _: video.checkpoint(sum(score().values()))) if args.video else None
        history = harvest(robot, cams, drop, on_attempt=on_attempt, refine=not args.no_refine)
    finally:
        if args.video:
            del robot._S["record_step"]
            video.close()
        cams.close()
    robot._updates(180)
    report = dict(mode=args.mode, views=list(args.views), refine=not args.no_refine, seed=args.seed,
                  field_slot=slot, requested_fruits=args.fruits, attempts=history,
                  wall_time_s=round(time.perf_counter()-started, 1))
    if not args.no_score:
        final = fruit_states()
        fruits = {name: state[3] for name, state in final.items()}
        report.update(basket=sum(fruits.values()), total=len(fruits), scored_after_episode=fruits,
                      fruit_diagnosis=diagnose(initial, final, history))
        print("SCORE", args.mode, args.seed, report["basket"], "/", report["total"], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["visual", "privileged"], required=True)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--fruits", type=int, help="Randomized plant (6-15); default: original ten-fruit plant")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--field-slot", type=int, nargs=2, metavar=("ROW", "COLUMN"))
    parser.add_argument("--views", choices=["both", "right", "left"], default="both",
                        help="Cameras used by the visual policy")
    parser.add_argument("--no-refine", action="store_true",
                        help="Ablation: do not re-observe the target during insertion")
    parser.add_argument("--video", type=Path, help="Record a real-time observer-camera MP4")
    parser.add_argument("--camera-video", action="store_true", help="Also record both policy-camera RGB views at 15 fps")
    parser.add_argument("--camera-only", action="store_true", help="Record policy cameras without an observer-camera video")
    parser.add_argument("--azimuth", type=float, default=-110., help="Observer camera azimuth in degrees")
    parser.add_argument("--no-score", action="store_true", help="Skip even the post-episode fruit-state audit")
    parser.add_argument("--snapshot", type=Path, help="Save the initial camera views with labels to this folder and exit")
    args = parser.parse_args()
    if args.snapshot and args.mode != "visual":
        parser.error("--snapshot requires --mode visual")
    args.views = ("right", "left") if args.views == "both" else (args.views,)
    if (args.camera_video or args.camera_only) and not args.video:
        parser.error("--camera-video requires --video")
    if args.camera_only:
        args.camera_video = True
    if args.no_score and args.video:
        parser.error("--no-score cannot be combined with --video (video counters require an audit)")
    if args.mode == "privileged" and len(args.views) == 1:
        parser.error("--views applies to visual mode only")
    if args.fruits is not None and not 6 <= args.fruits <= 15:
        parser.error("--fruits must be between 6 and 15")
    if args.field_slot and not (0 <= args.field_slot[0] <= 2 and 1 <= args.field_slot[1] <= 8):
        parser.error("--field-slot expects a row in 0..2 and a column in 1..8")
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "extra_args": [
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx", "--/rtx/post/aa/op=0"]})
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        sys.stderr.flush()
        os._exit(1)
    app.close()
