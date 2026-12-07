"""Render wide showcase images of the complete simulated tomato field.

The robot, basket and harvest plant are placed inside the field and captured from
several external cameras. Candidate names are the output file stems.
"""
import argparse
from pathlib import Path
import sys
import traceback

from isaacsim import SimulationApp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulation"))

# (name, eye offset from the harvest plant, target offset, focal length mm)
VIEWS = {
    "side_low": ((-6.2, 4.4, 2.3), (1.6, 3.0, .45), 20.),
    "side_high": ((-7.0, 3.2, 4.6), (1.8, 3.6, .3), 22.),
    "side_row": ((-3.0, -4.5, 1.9), (.6, 5.0, .5), 22.),
    "robot_close": ((-2.2, -1.0, 1.35), (-.1, .7, .55), 26.),
}


def capture(args):
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Gf, UsdGeom

    from harvest_env import TomatoHarvestEnv

    slot = (1, 4)
    origin = np.array([1.24*slot[0], .58*slot[1], 0.])
    env = TomatoHarvestEnv(env_origin=origin, field_slot=slot, field_seed=args.seed,
                           plant_sample=(args.seed, args.fruits))
    env.reset()
    omni.timeline.get_timeline_interface().set_auto_update(False)
    stage = omni.usd.get_context().get_stage()
    rep.orchestrator.set_capture_on_play(False)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, (eye, target, focal) in VIEWS.items():
        path = f"/World/Showcase_{name}"
        camera = UsdGeom.Camera.Define(stage, path)
        camera.CreateFocalLengthAttr().Set(focal)
        camera.CreateHorizontalApertureAttr().Set(24.)
        camera.CreateVerticalApertureAttr().Set(24.*args.height/args.width)
        camera.CreateClippingRangeAttr().Set(Gf.Vec2f(.03, 200.))
        pose = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(origin + eye)), Gf.Vec3d(*(origin + target)),
                                       Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(pose.GetInverse())
        product = rep.create.render_product(path, (args.width, args.height), force_new=True)
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach(product)
        try:
            for _ in range(8):
                rep.orchestrator.step(rt_subframes=16, delta_time=0., pause_timeline=False)
                pixels = np.asarray(annotator.get_data())
                if pixels.ndim == 3 and pixels.shape[:2] == (args.height, args.width) and pixels.std() > 2:
                    break
            else:
                raise RuntimeError(f"Invalid RGB capture for {name}")
            Image.fromarray(pixels[..., :3]).save(args.output / f"{name}.png")
            print("CAPTURE", args.output / f"{name}.png", flush=True)
        finally:
            annotator.detach()
            product.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=27)
    parser.add_argument("--fruits", type=int, default=10)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "extra_args": [
        "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
        "--/exts/isaacsim.core.simulation_manager/default_engine=physx", "--/rtx/post/aa/op=0"]})
    try:
        capture(args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
