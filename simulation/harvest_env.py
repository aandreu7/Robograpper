"""Build the harvest scene: procedural plant, field, Franka Panda, basket, lights and cameras.

Used inside a headless SimulationApp (see validation/compare_picking.py and
data_collection/capture_tomato_dataset.py).
"""

import numpy as np
import omni.usd
import omni.timeline
from pxr import Gf, UsdGeom, UsdLux
from isaacsim.storage.native import get_assets_root_path

import cumotion_harvest
import generate_tomato_plant

FRANKA_USD = "/Isaac/Robots_Multiphysics/FrankaRobotics/FrankaPanda/franka/franka.usda"


class TomatoHarvestEnv:
    """One plant with a Panda and a basket, optionally inside a procedural field."""

    def __init__(self, env_origin=(0.0, 0.0, 0.0), env_idx=0, robot_distance_x=0.55,
                 field_seed=None, plant_sample=None, field_slot=None):
        self.env_origin = np.array(env_origin, dtype=float)
        self.env_idx = env_idx
        self.robot_distance_x = robot_distance_x
        self.field_seed = field_seed
        self.plant_sample = plant_sample
        self.field_slot = field_slot

    def reset(self):
        print(f"[TomatoHarvestEnv {self.env_idx}] Creating the scene...")
        self._ensure_physx()
        from isaacsim.core.experimental.utils import stage as stage_utils
        try:
            stage_utils.create_new_stage()
        except Exception:
            pass
        generate_tomato_plant.robot_distance_x = self.robot_distance_x
        generate_tomato_plant.output_usd_path = None
        generate_tomato_plant.create_procedural_tomato_plant(
            env_origin=Gf.Vec3d(*self.env_origin.tolist()), env_idx=self.env_idx, num_robots=1,
            plant_sample=self.plant_sample, robot_usd_url=get_assets_root_path() + FRANKA_USD)
        self._anchor_field_plant()
        info = cumotion_harvest.setup(env_idx=self.env_idx)
        self._add_lights()
        self._add_overview_camera()
        if self.field_seed is not None:
            self._add_overview_camera(opposite=True)
        self._add_field()
        return info

    @staticmethod
    def _add_lights():
        stage = omni.usd.get_context().get_stage()
        dome = UsdLux.DomeLight.Define(stage, "/World/HarvestDomeLight")
        dome.CreateIntensityAttr().Set(500.0)
        key = UsdLux.DistantLight.Define(stage, "/World/HarvestKeyLight")
        key.CreateIntensityAttr().Set(1200.0)
        UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-45, 25, 0))

    def _add_overview_camera(self, opposite=False):
        """Fixed elevated oblique RGB-D view of the whole plant (the policy's sensors)."""
        from isaacsim.sensors.experimental.rtx import RtxCamera, CameraSensor
        stage = omni.usd.get_context().get_stage()
        name = "FixedOppositeRGBD" if opposite else "FixedOverviewRGBD"
        cam_path = f"/World/Env_{self.env_idx}/{name}"
        cam = RtxCamera(cam_path, tick_rate=5.0)
        prim = stage.GetPrimAtPath(cam_path)
        optics = UsdGeom.Camera(prim)
        optics.CreateFocalLengthAttr().Set(36.0)
        optics.CreateHorizontalApertureAttr().Set(24.0)
        optics.CreateVerticalApertureAttr().Set(18.0)
        cam.camera.set_clipping_ranges(0.05, 25.0 if self.field_seed is not None else 4.0)
        # Three-quarter views from opposite sides reduce branch and robot self-occlusion.
        eye_xy = (0.95, 1.25) if opposite else (-0.95, -1.25)
        eye = Gf.Vec3d(*eye_xy, 1.55) + Gf.Vec3d(*self.env_origin.tolist())
        target = Gf.Vec3d(0.0, 0.0, 0.58) + Gf.Vec3d(*self.env_origin.tolist())
        view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1))
        xf = UsdGeom.Xformable(prim)
        xf.ClearXformOpOrder()
        xf.AddTransformOp().Set(view.GetInverse())
        sensor = CameraSensor(cam, resolution=(360, 480), annotators=["rgb", "distance_to_image_plane"])
        if opposite:
            self.opposite_camera, self.opposite_sensor = cam, sensor
        else:
            self.overview_camera, self.overview_sensor = cam, sensor

    def _anchor_field_plant(self):
        """In the field, plant the stem in the soil instead of the pot."""
        if self.field_seed is None:
            return
        from pxr import UsdPhysics
        stage = omni.usd.get_context().get_stage()
        root = f"/World/Env_{self.env_idx}/Pot"
        joint = UsdPhysics.FixedJoint.Get(stage, root + "/Plant/Joints/PotPlantJoint")
        joint.GetBody0Rel().SetTargets([])
        base = self.env_origin + np.array([0., 0., generate_tomato_plant.pot_height])
        joint.GetLocalPos0Attr().Set(Gf.Vec3f(*base.tolist()))
        for name in ("PotMesh", "PotRim", "Soil"):
            stage.RemovePrim(f"{root}/{name}")

    def _add_field(self):
        if self.field_seed is None:
            return
        from tomato_field import add_tomato_field
        stage = omni.usd.get_context().get_stage()
        add_tomato_field(stage, seed=self.field_seed, origin=self.env_origin, target_slot=self.field_slot)
        if self.plant_sample is not None:
            rng = np.random.default_rng(self.plant_sample[0])
            sun = UsdLux.DistantLight.Get(stage, "/World/HarvestKeyLight")
            sun.CreateIntensityAttr().Set(float(rng.uniform(1100., 2000.)))
            sun.CreateAngleAttr().Set(float(rng.uniform(1., 5.)))
            UsdGeom.Xformable(sun.GetPrim()).GetOrderedXformOps()[0].Set(
                Gf.Vec3f(float(rng.uniform(-60., -32.)), float(rng.uniform(8., 40.)), 0.))

    @staticmethod
    def _ensure_physx():
        from isaacsim.core.simulation_manager import SimulationManager
        if SimulationManager.get_active_physics_engine() != "physx":
            omni.timeline.get_timeline_interface().stop()
            if not SimulationManager.switch_physics_engine("physx"):
                raise RuntimeError("Harvesting requires PhysX breakable joints")
