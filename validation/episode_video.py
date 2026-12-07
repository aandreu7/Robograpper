"""Record observer and policy-camera views without changing policy inputs."""
import json
import subprocess
import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, UsdGeom


class EpisodeVideo:
    def __init__(self, path, origin, azimuth, *, camera_views=False, observer=True):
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
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tracks = []
        # 60 Hz physics and 15 fps video: 4 steps per frame is real-time (1x).
        self.observer_interval = 4
        if observer:
            self.add_track("observer", str(camera.GetPath()), path, (600, 400), self.observer_interval)
        if camera_views:
            for name, camera_path in (
                ("right", "/World/Env_0/FixedOverviewRGBD"),
                ("left", "/World/Env_0/FixedOppositeRGBD"),
            ):
                self.add_track(name, camera_path, path.with_name(path.stem + f"-{name}.mp4"),
                               (480, 360), 4)
        self.steps = 0
        self.events = [{"frame": 0, "collected": 0}]
        self.events_path = path.with_suffix(".events.json")

    def add_track(self, name, camera_path, path, resolution, interval):
        product = rep.create.render_product(camera_path, resolution, force_new=True)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(product)
        width, height = resolution
        encoder = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo",
             "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "15", "-i", "pipe:0",
             "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        self.tracks.append((name, product, rgb, resolution, interval, encoder))

    def checkpoint(self, collected):
        self.events.append({"frame": self.steps // self.observer_interval, "collected": collected})
        print(f"VIDEO progress: {collected} fruit at step {self.steps}", flush=True)

    def step(self):
        if self.steps % 4 == 0:
            rep.orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False)
            for name, _, rgb, (width, height), interval, encoder in self.tracks:
                if self.steps % interval:
                    continue
                image = np.asarray(rgb.get_data())
                if image.shape[:2] == (height, width):
                    encoder.stdin.write(image[..., :3].tobytes())
        self.steps += 1

    def close(self):
        self.events_path.write_text(json.dumps(self.events, indent=2))
        for _, product, rgb, _, _, encoder in self.tracks:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg failed to encode a camera track")
            rgb.detach()
            product.destroy()
