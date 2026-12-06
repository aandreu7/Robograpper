"""Record an observer camera without sending its images to the controller."""
import subprocess
import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, UsdGeom


class EpisodeVideo:
    def __init__(self, path, origin, azimuth):
        stage = omni.usd.get_context().get_stage()
        camera = UsdGeom.Camera.Define(stage, "/World/VideoCamera")
        target = origin + [-.24, .12, .48]
        angle = np.deg2rad(azimuth)
        eye = target + [1.95*np.cos(angle), 1.95*np.sin(angle), .64]
        pose = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(pose.GetInverse())
        camera.CreateFocalLengthAttr().Set(27.)
        camera.CreateHorizontalApertureAttr().Set(24.)
        camera.CreateVerticalApertureAttr().Set(16.)
        self.product = rep.create.render_product(str(camera.GetPath()), (600, 400), force_new=True)
        self.rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb.attach(self.product)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.encoder = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-s", "600x400", "-r", "15", "-i", "pipe:0",
             "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        self.steps = 0

    def step(self):
        if self.steps % 48 == 0:
            rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False)
            rgb = np.asarray(self.rgb.get_data())
            if rgb.shape[:2] == (400, 600):
                self.encoder.stdin.write(rgb[..., :3].tobytes())
        self.steps += 1

    def close(self):
        self.encoder.stdin.close()
        if self.encoder.wait():
            raise RuntimeError("FFmpeg failed to encode the observer camera")
        self.rgb.detach()
        self.product.destroy()
