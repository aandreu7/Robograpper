"""Render comparable RGB examples from the fixed harvest camera in Isaac Sim."""

from pathlib import Path
import sys
import argparse
import traceback

from isaacsim import SimulationApp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "simulation"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vulkan", action="store_true", help="Use Vulkan instead of the default renderer backend.")
    parser.add_argument("--gui", action="store_true", help="Open an Isaac Sim window during capture.")
    options = parser.parse_args()
    app = SimulationApp({
        "headless": not options.gui,
        "renderer": "RayTracedLighting",
        "extra_args": [
            *(["--vulkan"] if options.vulkan else []),
            "--/exts/isaacsim.physics.newton/auto_switch_on_startup=false",
            "--/exts/isaacsim.core.simulation_manager/default_engine=physx",
            "--/rtx/post/aa/op=0",
        ],
    })
    try:
        capture()
    except Exception:
        traceback.print_exc()
        app.close()
        raise
    else:
        app.close()


def capture():
    import numpy as np
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from PIL import Image
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    from harvest_env import TomatoHarvestEnv

    output = PROJECT_ROOT / "data" / "datasets" / "background_captures"
    output.mkdir(exist_ok=True)
    env = TomatoHarvestEnv()
    env.reset()
    omni.timeline.get_timeline_interface().set_auto_update(False)
    stage = omni.usd.get_context().get_stage()
    root = "/World/BackgroundPreview"
    UsdGeom.Xform.Define(stage, root)

    def box(group, name, center, size, color):
        prim = UsdGeom.Cube.Define(stage, f"{root}/{group}/{name}")
        prim.CreateSizeAttr(1)
        prim.AddTranslateOp().Set(Gf.Vec3d(*center))
        prim.AddScaleOp().Set(Gf.Vec3f(*size))
        material_path = f"{root}/{group}/{name}Material"
        material = UsdShade.Material.Define(stage, material_path)
        shader = UsdShade.Shader.Define(stage, material_path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.82)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(prim.GetPrim()).Bind(material)

    def greenhouse(group):
        box(group, "Floor", (0, 0, 0.002), (8, 8, .004), (.28, .20, .12))
        box(group, "Walkway", (-.25, 0, .009), (1.08, 8, .012), (.37, .34, .27))
        for index, y in enumerate((.75, 1.5, 2.25, 3.0)):
            box(group, f"Bed{index}", (1.2, y, .13), (2.5, .42, .26), (.18, .085, .043))
        for index, x in enumerate((.65, 1.3, 1.95, 2.6)):
            box(group, f"Post{index}", (x, 2.7, 1.15), (.055, .055, 2.3), (.19, .27, .22))
        box(group, "Rail", (1.7, 2.7, .74), (3.2, .05, .06), (.19, .27, .22))
        box(group, "Wall", (1.6, 2.76, 1.2), (4.0, .045, 2.4), (.59, .73, .62))

    def field(group):
        box(group, "Soil", (0, 0, .002), (9, 9, .004), (.24, .116, .053))
        for index, x in enumerate((.58, 1.18, 1.78, 2.38, 2.98)):
            box(group, f"Ridge{index}", (x, .65, .05), (.32, 5.0, .1), (.12, .063, .028))
            for plot, y in enumerate((.56, .93, 1.3, 1.67, 2.04, 2.41)):
                tuft = UsdGeom.Sphere.Define(stage, f"{root}/{group}/Foliage{index}_{plot}")
                tuft.AddTranslateOp().Set(Gf.Vec3d(x, y, .16))
                tuft.AddScaleOp().Set(Gf.Vec3f(.14, .12, .12 + .025 * (plot % 3)))
                tuft.CreateDisplayColorAttr([(0.08, .23 + .035 * (plot % 3), .035)])

    def workshop(group):
        box(group, "Floor", (0, 0, .002), (8, 8, .004), (.23, .28, .34))
        box(group, "Wall", (1.5, 1.65, 1.1), (3.8, .08, 2.2), (.42, .50, .57))
        for index, z in enumerate((.2, .55, .90)):
            box(group, f"Shelf{index}", (1.07, 1.2, z), (1.45, .44, .06), (.12, .15, .18))
            box(group, f"Crate{index}", (.76 + .24 * index, 1.2, z + .15),
                (.32, .30, .24), ((.35, .11, .045), (.13, .24, .31), (.39, .29, .12))[index])

    previous = None
    stage.GetPrimAtPath("/World/Env_0/FixedOverviewRGBD").GetAttribute("omni:sensor:tickRate").Set(0.0)
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product(
        "/World/Env_0/FixedOverviewRGBD", (480, 360), force_new=True, name="BackgroundPreview"
    )
    annotator = rep.AnnotatorRegistry.get_annotator("rgb")
    annotator.attach(product)
    for name, build in (
        ("00_blanco", None), ("01_invernadero", greenhouse),
        ("02_cultivo", field), ("03_taller", workshop),
    ):
        group = "Variant"
        if build is not None:
            build(group)
        print(f"RENDER {name}", flush=True)
        for _ in range(8):
            rep.orchestrator.step(rt_subframes=8, delta_time=0.0, pause_timeline=False)
            rgb = np.asarray(annotator.get_data())[..., :3]
            if rgb.shape != (360, 480, 3) or rgb.std() < 2:
                continue
            if previous is None or np.abs(rgb.astype(float) - previous).mean() > 3:
                break
        else:
            raise RuntimeError(f"No se recibió una captura nueva para {name}")
        path = output / f"{name}.png"
        Image.fromarray(rgb).save(path)
        previous = rgb.copy()
        print(f"CAPTURE {path}", flush=True)
        if build is not None:
            stage.RemovePrim(f"{root}/{group}")
    annotator.detach()
    product.destroy()


if __name__ == "__main__":
    main()
