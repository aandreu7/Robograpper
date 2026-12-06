"""Run one whole plant. Fruit state is scored only after policy termination."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import traceback

import numpy as np
from isaacsim import SimulationApp

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"simulation"), str(ROOT/"training")]


def score(robot):
    from isaacsim.core.experimental.prims import RigidPrim
    from pxr import UsdGeom
    stage = robot._stage()
    scope = "/World/Env_0"
    bp, bd = robot._prim_bbox_center_dims(stage.GetPrimAtPath(scope+"/HarvestBasket"))
    fruits = {}
    for group in stage.GetPrimAtPath(scope+"/Pot/Plant/Tomatoes").GetChildren():
        mesh = stage.GetPrimAtPath(str(group.GetPath())+"/Fruit")
        local = UsdGeom.Xformable(mesh).GetLocalTransformation().ExtractTranslation()
        body = RigidPrim(str(group.GetPath()))
        p, q = body.get_world_poses()
        point = p.numpy()[0]+robot._quat_rotate(q.numpy()[0], np.array(local))
        vertices = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
        radius = np.max(np.ptp(vertices, axis=0))/2
        v, _ = body.get_velocities()
        fruits[group.GetName()] = bool(np.all(np.abs(point[:2]-bp[:2])+radius < bd[:2]/2)
            and abs(point[2]-bp[2]) < bd[2]/2 and np.linalg.norm(v.numpy()[0]) < .05)
    return fruits


def run(args):
    import omni.timeline
    from harvest_env import TomatoHarvestEnv, cumotion_harvest as robot
    from visual_harvest import Cameras, harvest
    random.seed(args.seed)
    np.random.seed(args.seed)
    slot = tuple(args.field_slot) if args.field_slot else None
    origin = np.array([1.24*slot[0], .58*slot[1], 0.]) if slot else np.zeros(3)
    env = TomatoHarvestEnv(env_origin=origin, field_slot=slot, field_seed=args.seed,
                           plant_sample=(args.seed, args.fruits) if args.fruits else None)
    drop = origin + [-.25, .40, .35]
    autonomous = args.mode == "visual"
    if autonomous:
        # Fail fast if the visual policy accidentally calls the original oracle.
        def forbidden(*args, **kwargs):
            raise AssertionError("Privileged scene query in visual policy")
        for name in ("_list_targets", "_fruit_live", "_fruit_authored", "_build_binding", "in_basket"):
            setattr(robot, name, forbidden)
    setup = env.reset(basket_drop=drop if autonomous else None)
    omni.timeline.get_timeline_interface().set_auto_update(False)
    if autonomous:
        assert not robot._S["fruits"] and not setup["targets"]
        cams = Cameras(ROOT/"models/harvest_centers")
        if args.video:
            from episode_video import EpisodeVideo
            video = EpisodeVideo(args.video, origin, args.azimuth)
            robot._S["record_step"] = video.step
        try:
            history = harvest(robot, cams, drop)
        finally:
            if args.video:
                del robot._S["record_step"]
                video.close()
            cams.close()
    else:
        history = []
        for item in setup["targets"]:
            try:
                result = env._harvest_one(item["name"])
            except RuntimeError as exc:
                result = {"outcome": str(exc)}
                robot.abort_home()
            history.append(result)
            print("PRIVILEGED", result, flush=True)
    robot._updates(180)
    report = dict(mode=args.mode, seed=args.seed, field_slot=slot, requested_fruits=args.fruits,
                  attempts=history)
    if not args.no_score:
        fruits = score(robot)
        report.update(basket=sum(fruits.values()), total=len(fruits), scored_after_episode=fruits)
        print("SCORE", args.mode, args.seed, report["basket"], "/", report["total"], flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["visual", "privileged"], required=True)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--fruits", type=int, help="Randomized plant (6-15); default: original ten-fruit plant")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--field-slot", type=int, nargs=2, metavar=("ROW", "COLUMN"))
    parser.add_argument("--video", type=Path, help="Record a fast observer-camera MP4 in visual mode")
    parser.add_argument("--azimuth", type=float, default=-110., help="Observer camera azimuth in degrees")
    parser.add_argument("--no-score", action="store_true", help="Skip even the post-episode fruit-state audit")
    args = parser.parse_args()
    if args.video and args.mode != "visual":
        parser.error("--video is supported in visual mode only")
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
