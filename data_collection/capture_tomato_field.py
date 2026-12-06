"""Capture the outdoor harvest scene from the RGB-D camera and two external views."""

from pathlib import Path
import sys
import traceback

from isaacsim import SimulationApp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "simulation"))


def capture():
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Gf, UsdGeom

    from harvest_env import TomatoHarvestEnv

    env = TomatoHarvestEnv(field_seed=27)
    env.reset()
    omni.timeline.get_timeline_interface().set_auto_update(False)
    stage = omni.usd.get_context().get_stage()
    fixed = "/World/Env_0/FixedOverviewRGBD"
    stage.GetPrimAtPath(fixed).GetAttribute("omni:sensor:tickRate").Set(0.0)
    rep.orchestrator.set_capture_on_play(False)

    def camera(path, eye, target, focal, aspect):
        cam = UsdGeom.Camera.Define(stage, path)
        cam.CreateFocalLengthAttr().Set(focal)
        cam.CreateHorizontalApertureAttr().Set(24.0)
        cam.CreateVerticalApertureAttr().Set(24.0/aspect)
        cam.CreateClippingRangeAttr().Set(Gf.Vec2f(.03, 130.0))
        pose = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        cam.AddTransformOp().Set(pose.GetInverse())
        return path

    output = PROJECT_ROOT / "data" / "datasets" / "harvest_row_captures"
    output.mkdir(parents=True, exist_ok=True)
    for name, path, resolution in (
        ("01_fixed_camera", fixed, (480, 360)),
        ("02_field", camera("/World/FieldWide", (-3.7, -3.6, 4.6), (2.2, 4.7, .5), 30., 16/9), (1280, 720)),
        ("03_row", camera("/World/FieldRow", (-1.95, -2.3, 1.75), (.22, 1.2, .57), 25., 16/9), (1280, 720)),
    ):
        product = rep.create.render_product(path, resolution, force_new=True, name="TomatoFieldPreview")
        annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        annotator.attach(product)
        try:
            for _ in range(6):
                rep.orchestrator.step(rt_subframes=12, delta_time=0., pause_timeline=False)
                pixels = np.asarray(annotator.get_data())
                if pixels.ndim == 3 and pixels.shape[:2] == resolution[::-1] and pixels.std() > 2:
                    break
            else:
                raise RuntimeError(f"Invalid RGB capture for {name}")
            file = output / f"{name}.png"
            Image.fromarray(pixels[..., :3]).save(file)
            print(f"CAPTURE {file}", flush=True)
        finally:
            annotator.detach()
            product.destroy()


if __name__ == "__main__":
    app = SimulationApp({
        "headless": True,
        "renderer": "RayTracedLighting",
        "extra_args": [
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
            "--/rtx/post/aa/op=0",
        ],
    })
    try:
        capture()
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
