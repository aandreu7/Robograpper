"""Capture one verification image after validation, via python_server."""
import omni.kit.app
import omni.usd
import omni.replicator.core as rep
import carb
from pxr import UsdLux, UsdGeom, Gf
from PIL import Image

try:
    output_path
except NameError:
    output_path = r"C:\Users\andre\Documents\ChatGPT\RoboGrapper\harvest_final.png"
stage = omni.usd.get_context().get_stage()
settings = carb.settings.get_settings()
settings.set("/rtx/rendermode", "RayTracedLighting")
settings.set("/rtx/post/tonemap/op", 4)
settings.set("/rtx/post/tonemap/filmIso", 200.0)
settings.set("/rtx/post/tonemap/enabled", True)
dome = UsdLux.DomeLight.Define(stage, "/World/ValidationDome")
dome.CreateIntensityAttr().Set(300.)
sun = UsdLux.DistantLight.Define(stage, "/World/ValidationSun")
sun.CreateIntensityAttr().Set(1200.)
xform = UsdGeom.Xformable(sun.GetPrim())
xform.ClearXformOpOrder()
xform.AddRotateXYZOp().Set(Gf.Vec3f(-50.,20.,0.))
rep.orchestrator.set_capture_on_play(False)
camera = rep.functional.create.camera(position=(-1.6,1.5,1.8), look_at=(-0.25,0.12,0.42))
product = rep.create.render_product(camera.GetPath(), (1280,720))
annotator = rep.AnnotatorRegistry.get_annotator("rgb")
annotator.attach(product)
for _ in range(200):
    await omni.kit.app.get_app().next_update_async()
await rep.orchestrator.step_async(rt_subframes=8, pause_timeline=False)
rgb = annotator.get_data()[:,:,:3]
if rgb.size == 0 or rgb.max() == 0 or not 10 < rgb.mean() < 220:
    raise RuntimeError(f"Invalid verification render: shape={rgb.shape}, mean={rgb.mean()}")
Image.fromarray(rgb).save(output_path)
annotator.detach()
product.destroy()
print(f"Image saved: {output_path}; mean={rgb.mean():.1f}")
